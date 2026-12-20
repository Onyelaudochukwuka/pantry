"""The eight stages of a question. Each returns its result and an Inspector event.

The data of a stage event has the same shape as the `query_runs` column it is saved in, so
the Inspector shows a live run and a saved run the same way.
"""

import logging
import time
from collections.abc import Generator, Iterator
from typing import Any, Literal

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from config import settings
from ingest.normalize import known_names
from llm.client import MAX_OUTPUT_TOKENS, LLMError, Reply
from models import Ingredient, QueryRun, Recipe, Source
from rag.generate import GeneratedRecipe, repair_messages, write_recipe
from rag.intent import PantryEntry, ResolvedIntent, read_pantry, understand
from rag.prompt import (
    Prompt,
    PromptSource,
    build_prompt,
    chunk_sources,
    every_source,
    guide_source,
    recipe_source,
)
from rag.validate import Check, validate
from retrieval.coverage import ingredient_coverage
from retrieval.fusion import collapse_to_recipes, fuse, to_relevance
from retrieval.guides import search_guides
from retrieval.lexical import search_by_keyword
from retrieval.query import QueryResult
from retrieval.rank import RankedRecipe, rank_recipes
from retrieval.semantic import search_by_meaning

log = logging.getLogger("uvicorn.error")

Mode = Literal["no_context", "full_context", "vanilla_rag", "advanced_rag"]
RECIPES_IN_PROMPT = 3
VANILLA_CHUNKS = 6


class PipelineError(Exception):
    """A stage cannot go on. The message is safe to show to the user."""


class Event(BaseModel):
    event: Literal["stage", "token", "done", "error"]
    data: dict[str, Any]


class Candidates(BaseModel):
    """Only the searches that the mode runs are filled in."""

    semantic: QueryResult | None = None
    lexical: QueryResult | None = None
    coverage: QueryResult | None = None
    guides: list[dict[str, Any]] = []


class SearchResult(BaseModel):
    intent: ResolvedIntent
    semantic: QueryResult
    lexical: QueryResult
    coverage: QueryResult
    ranks: list[RankedRecipe]


class Attempt(BaseModel):
    raw: str
    recipe: GeneratedRecipe | None
    checks: list[Check]


# --- The stages ---------------------------------------------------------------------------


def take_pantry(session: Session) -> tuple[list[PantryEntry], Event]:
    """Stage 1: the saved pantry, as it is now."""
    started = time.perf_counter()
    pantry = read_pantry(session)
    return pantry, _stage("pantry", [entry.model_dump() for entry in pantry], started)


def read_message(
    session: Session, message: str, pantry: list[PantryEntry], previous: QueryRun | None
) -> tuple[tuple[ResolvedIntent, list[Reply]], Event]:
    """Stage 2: the wants and the rules."""
    started = time.perf_counter()
    earlier = (
        ResolvedIntent.model_validate(previous.filters)
        if previous and previous.filters
        else None
    )
    intent, replies = understand(session, message, pantry, earlier)
    return (intent, replies), _stage("intent", intent.model_dump(), started)


def search_three_ways(
    session: Session, intent: ResolvedIntent, keep_recipe: int | None = None
) -> tuple[Candidates, Event]:
    """Stage 3. A follow-up keeps its recipe, so only coverage is worked out again."""
    started = time.perf_counter()
    found = Candidates()
    if keep_recipe is None:
        found.semantic = search_by_meaning(session, intent.desired)
        found.lexical = search_by_keyword(session, intent.available, intent.desired)
        recipe_ids = list(_relevance(found))
    else:
        recipe_ids = [keep_recipe]
    have = session.scalars(
        select(Ingredient.id).where(Ingredient.canonical_name.in_(intent.available))
    ).all()
    found.coverage = ingredient_coverage(session, list(have), recipe_ids)
    return found, _stage("search", found.model_dump(mode="json"), started)


def search_meaning_only(session: Session, intent: ResolvedIntent) -> tuple[Candidates, Event]:
    """Stage 3 in vanilla_rag."""
    started = time.perf_counter()
    found = Candidates(semantic=search_by_meaning(session, intent.desired, k=VANILLA_CHUNKS))
    return found, _stage("search", found.model_dump(mode="json"), started)


def combine_and_rank(
    session: Session, intent: ResolvedIntent, found: Candidates
) -> tuple[list[RankedRecipe], Event]:
    """Stage 4. No dietary gate yet: the data has no allergen fields to check."""
    started = time.perf_counter()
    rows = found.coverage.rows if found.coverage else []
    relevance = _relevance(found) or {row["id"]: 1.0 for row in rows}
    recipes = session.scalars(select(Recipe).where(Recipe.id.in_(relevance)))
    ranks = rank_recipes(recipes, relevance, rows, intent.time_limit_minutes)
    return ranks, _stage("rank", [recipe.model_dump() for recipe in ranks], started)


def cite_sources(
    session: Session,
    message: str,
    mode: Mode,
    intent: ResolvedIntent,
    found: Candidates,
    ranks: list[RankedRecipe],
    previous: QueryRun | None,
) -> tuple[Prompt, Event]:
    """Stage 5: the prompt with numbered sources."""
    started = time.perf_counter()
    earlier = _recipe_of(previous)
    if mode == "advanced_rag":
        sources, missing = _best_sources(session, intent, ranks, earlier)
        found.guides = search_guides(session, missing) if missing else []
        # Guides are always S4 and up, so an id means the same thing in every run.
        for number, row in enumerate(found.guides, start=RECIPES_IN_PROMPT + 1):
            title = session.get_one(Source, row["source_id"]).title
            sources.append(guide_source(row, title, number))
        prompt = build_prompt(message, sources, intent, earlier)
    elif mode == "vanilla_rag":
        rows = found.semantic.rows if found.semantic else []
        prompt = build_prompt(message, chunk_sources(session, rows), None, earlier)
    elif mode == "full_context":
        prompt = build_prompt(message, every_source(session), None, earlier)
    else:
        prompt = build_prompt(message, [], None, earlier)

    if prompt.estimated_tokens + MAX_OUTPUT_TOKENS > settings.llm_context_tokens:
        raise PipelineError(
            f"The prompt needs about {prompt.estimated_tokens:,} tokens, which does not fit "
            f"in the model's context of {settings.llm_context_tokens:,}."
        )
    return prompt, _stage("prompt", prompt.model_dump(), started)


def check_recipe(
    raw: str, intent: ResolvedIntent, sources: list[PromptSource], names: dict[str, str]
) -> tuple[Attempt, Event]:
    """Stage 7: every rule, as pass or fail."""
    started = time.perf_counter()
    recipe, checks = validate(raw, intent, sources, names)
    attempt = Attempt(raw=raw, recipe=recipe, checks=checks)
    return attempt, _stage("validate", {}, started)


def save_run(session: Session, run: QueryRun, started: float) -> int:
    """Stage 8."""
    run.latency_ms = _ms_since(started)
    session.add(run)
    session.commit()
    return run.id


# --- Running them -------------------------------------------------------------------------


def ask(
    session: Session, message: str, mode: Mode, previous: QueryRun | None = None
) -> Iterator[Event]:
    """Run one question and yield its events. The run is saved even when it fails."""
    started = time.perf_counter()
    run = QueryRun(mode=mode, request=message)
    stage = "pantry"
    times: dict[str, int] = {}
    usage = _Usage()
    try:
        for event in _stages(session, run, usage, previous):
            if event.event == "stage":
                stage = event.data["stage"]
                times[stage] = times.get(stage, 0) + event.data["ms"]
            yield event
            stage = _next_stage(stage, mode) if event.event == "stage" else "generate"
    except (PipelineError, LLMError) as error:
        failure = str(error)
    except Exception:
        log.exception("The %s stage failed", stage)
        session.rollback()
        failure = "Something went wrong. The server log has the details."
    else:
        failure = None

    run.usage = usage.summary(times) | ({"error": failure, "stage": stage} if failure else {})
    run_id = save_run(session, run, started)
    if failure:
        yield Event(event="error", data={"stage": stage, "message": failure, "run_id": run_id})
        return
    yield Event(
        event="done",
        data={
            "run_id": run_id,
            "answer": run.answer,
            "validation": run.validation,
            "usage": run.usage,
            "latency_ms": run.latency_ms,
        },
    )


def _stages(
    session: Session, run: QueryRun, usage: "_Usage", previous: QueryRun | None
) -> Iterator[Event]:
    pantry, event = take_pantry(session)
    run.pantry_snapshot = event.data["data"]
    yield event

    (intent, replies), event = read_message(session, run.request, pantry, previous)
    usage.add("intent", replies)
    run.filters = event.data["data"]
    yield event

    found, ranks = Candidates(), []
    if run.mode == "advanced_rag":
        found, event = search_three_ways(session, intent, _kept_recipe(session, previous))
        run.candidates = event.data["data"]
        yield event
        ranks, event = combine_and_rank(session, intent, found)
        run.ranks = event.data["data"]
        yield event
    elif run.mode == "vanilla_rag":
        found, event = search_meaning_only(session, intent)
        run.candidates = event.data["data"]
        yield event

    prompt, event = cite_sources(
        session, run.request, run.mode, intent, found, ranks, previous
    )
    run.prompt = event.data["data"]
    if found.guides:
        run.candidates = found.model_dump(mode="json")
        event.data["guides"] = found.guides
    yield event

    names = known_names(session)
    notices = _notices(intent)
    attempts: list[Attempt] = []
    messages = prompt.messages
    for _ in range(2):  # The first reply, then one repair.
        reply = yield from _tokens(write_recipe(messages))
        usage.add("generate", [reply])
        attempt, event = check_recipe(reply.text, intent, prompt.sources, names)
        attempts.append(attempt)
        run.answer, run.validation = _result(attempts, prompt.sources, intent, notices)
        yield _event("generate", run.answer, reply.ms)
        event.data["data"] = run.validation
        yield event
        errors = [check.message for check in attempt.checks if not check.passed]
        if not errors:
            break
        messages = repair_messages(prompt.messages, reply.text, errors)


def search(session: Session, message: str) -> SearchResult:
    """Stages 1 to 4, without writing a recipe."""
    (intent, _), _ = read_message(session, message, read_pantry(session), None)
    found, _ = search_three_ways(session, intent)
    ranks, _ = combine_and_rank(session, intent, found)
    return SearchResult(
        intent=intent,
        semantic=found.semantic,
        lexical=found.lexical,
        coverage=found.coverage,
        ranks=ranks,
    )


# --- Helpers ------------------------------------------------------------------------------


class _Usage:
    """Tokens and time of every model call in a run."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def add(self, stage: str, replies: list[Reply]) -> None:
        self.calls += [{"stage": stage, **reply.model_dump(exclude={"text"})} for reply in replies]

    def summary(self, times: dict[str, int]) -> dict[str, Any]:
        tokens_in, tokens_out = self._total("input_tokens"), self._total("output_tokens")
        prices = settings.llm_price_input, settings.llm_price_output
        cost = None
        if None not in (tokens_in, tokens_out, *prices):
            cost = (tokens_in * prices[0] + tokens_out * prices[1]) / 1_000_000
        first = next((call for call in self.calls if call["stage"] == "generate"), {})
        return {
            "model": settings.llm_model,
            "calls": self.calls,
            "input_tokens": tokens_in,
            "output_tokens": tokens_out,
            "estimated_cost_usd": cost,
            "time_to_first_token_ms": first.get("time_to_first_token_ms"),
            "stages_ms": times,
        }

    def _total(self, field: str) -> int | None:
        """Unknown when any call did not report it."""
        counts = [call[field] for call in self.calls]
        return None if not counts or None in counts else sum(counts)


def _result(
    attempts: list[Attempt],
    sources: list[PromptSource],
    intent: ResolvedIntent,
    notices: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The `answer` and `validation` columns."""
    last = attempts[-1]
    recipe = last.recipe
    base = next((item for item in sources if recipe and item.id == recipe.based_on), None)
    lacking = set(base.required) - set(intent.available) if base else set()
    adapted = bool(recipe and (lacking or recipe.substitutions))
    if adapted:
        notices = [*notices, "This recipe is adapted and untested."]
    answer = {
        "raw": last.raw,
        "recipe": recipe.model_dump(mode="json") if recipe else None,
        "label": ("adapted" if adapted else "exact") if base else None,
        "attempts": [attempt.raw for attempt in attempts],
    }
    validation = {
        "passed": all(check.passed for check in last.checks),
        "checks": [check.model_dump() for check in last.checks],
        "attempts": [[check.model_dump() for check in item.checks] for item in attempts],
        "notices": notices,
    }
    return answer, validation


def _notices(intent: ResolvedIntent) -> list[str]:
    if not intent.dietary:
        return []
    rules = ", ".join(intent.dietary)
    return [
        f"Pantry cannot check this dietary rule yet: {rules}. It has no allergen data, so "
        "check every ingredient yourself."
    ]


def _best_sources(
    session: Session,
    intent: ResolvedIntent,
    ranks: list[RankedRecipe],
    earlier: dict[str, Any] | None,
) -> tuple[list[PromptSource], list[str]]:
    """The recipes for the prompt, and what the best one is missing."""
    if earlier and not ranks:
        # The earlier recipe came from no stored recipe, so it is its own source.
        names = known_names(session)
        required = [
            names.get(line["name"].lower(), line["name"].lower())
            for line in earlier["ingredients"]
            if not line["optional"]
        ]
        source = PromptSource(
            id="S1",
            kind="previous_answer",
            title=earlier["title"],
            text="The recipe you gave before.",
            required=required,
        )
        return [source], [name for name in required if name in intent.excluded]
    sources = [
        recipe_source(session, recipe.recipe_id, number)
        for number, recipe in enumerate(ranks[:RECIPES_IN_PROMPT], start=1)
    ]
    return sources, ranks[0].missing if ranks else []


def _recipe_of(run: QueryRun | None) -> dict[str, Any] | None:
    return run.answer["recipe"] if run and run.answer else None


def _kept_recipe(session: Session, previous: QueryRun | None) -> int | None:
    """The stored recipe behind the previous answer. 0 matches nothing, so none is searched."""
    recipe = _recipe_of(previous)
    if recipe is None:
        return None
    sources = previous.prompt["sources"]
    recipe_id = next(
        (item["recipe_id"] for item in sources if item["id"] == recipe["based_on"]), None
    )
    return recipe_id if recipe_id and session.get(Recipe, recipe_id) else 0


def _relevance(found: Candidates) -> dict[int, float]:
    lists = [item.rows for item in (found.semantic, found.lexical) if item]
    return to_relevance(fuse(*(collapse_to_recipes(rows) for rows in lists)))


def _tokens(stream: Generator[str, None, Reply]) -> Generator[Event, None, Reply]:
    while True:
        try:
            yield Event(event="token", data={"text": next(stream)})
        except StopIteration as done:
            return done.value


def _next_stage(stage: str, mode: str) -> str:
    """The stage at work after this one reported, so an error can name it."""
    if stage == "validate":
        return "generate"  # A repair.
    skipped = {"advanced_rag": (), "vanilla_rag": ("rank",)}.get(mode, ("search", "rank"))
    order = ["pantry", "intent", "search", "rank", "prompt", "generate", "validate"]
    order = [name for name in order if name not in skipped]
    return order[order.index(stage) + 1]


def _event(stage: str, data: Any, ms: int) -> Event:
    return Event(event="stage", data={"stage": stage, "data": data, "ms": ms})


def _stage(stage: str, data: Any, started: float) -> Event:
    return _event(stage, data, _ms_since(started))


def _ms_since(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)
