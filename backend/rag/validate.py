"""Code checks on the model's recipe. They test consistency, not food safety."""

from pydantic import BaseModel, ValidationError

from ingest.normalize import names_in, normalize_name, singular, split_words
from llm.client import json_part
from rag.generate import GeneratedRecipe
from rag.intent import ResolvedIntent
from rag.prompt import PromptSource

# Tap water is never worth listing or missing.
ALWAYS_THERE = {"water"}


class Check(BaseModel):
    name: str
    passed: bool
    message: str


def parse_recipe(raw: str) -> tuple[GeneratedRecipe | None, str]:
    """The recipe, or None and what was wrong with the reply."""
    try:
        return GeneratedRecipe.model_validate_json(json_part(raw)), ""
    except ValidationError as error:
        problems = [
            f"{'.'.join(str(part) for part in item['loc']) or 'reply'}: {item['msg']}"
            for item in error.errors()[:5]
        ]
        return None, "; ".join(problems)


def validate(
    raw: str, intent: ResolvedIntent, sources: list[PromptSource], names: dict[str, str]
) -> tuple[GeneratedRecipe | None, list[Check]]:
    recipe, problem = parse_recipe(raw)
    if recipe is None:
        skipped = "Not checked, because the reply could not be read."
        return None, [
            _check("schema", [problem], ""),
            *(_check(name, [skipped], "") for name in list(RULES)),
        ]
    # An excluded name we do not know must still be spotted in the recipe.
    facts = _Facts(recipe, intent, sources, {name: name for name in intent.excluded} | names)
    return recipe, [
        _check("schema", [], "The reply matches the recipe format."),
        *(_check(name, rule(facts), good) for name, (rule, good) in RULES.items()),
    ]


class _Facts:
    def __init__(
        self,
        recipe: GeneratedRecipe,
        intent: ResolvedIntent,
        sources: list[PromptSource],
        names: dict[str, str],
    ) -> None:
        self.recipe = recipe
        self.intent = intent
        self.sources = {source.id: source for source in sources}
        self.names = names
        self.listed = {line.name: self.foods(line.name) for line in recipe.ingredients}
        self.all_listed = set().union(*self.listed.values())
        self.in_steps = {food for step in recipe.steps for food in self.foods_in_step(step)}

    def foods(self, name: str) -> set[str]:
        """Canonical names in an ingredient name, or the name itself when we know none."""
        return {self.names[found] for found in names_in(name, self.names)} or {
            normalize_name(name)
        }

    def foods_in_step(self, step: str) -> set[str]:
        foods = set()
        for found in names_in(step, self.names):
            # "the oil" in a step means the olive oil in the list.
            listed = next(
                (
                    food
                    for name in self.listed
                    for food in self.listed[name]
                    if normalize_name(name).endswith(f" {found}")
                    or food.endswith(f" {found}")
                ),
                None,
            )
            exact = self.names[found]
            foods.add(exact if exact in self.all_listed or listed is None else listed)
        return foods


def _no_excluded(facts: _Facts) -> list[str]:
    return [
        f"{name} is excluded, but the {place} use it."
        for name in facts.intent.excluded
        for place, foods in (("ingredients", facts.all_listed), ("steps", facts.in_steps))
        if name in foods
    ]


def _steps_listed(facts: _Facts) -> list[str]:
    # Excluded names have a check of their own.
    extra = facts.in_steps - facts.all_listed - ALWAYS_THERE - set(facts.intent.excluded)
    return [f"A step uses {name}, which is not in ingredients." for name in sorted(extra)]


def _required_used(facts: _Facts) -> list[str]:
    words = {singular(word) for step in facts.recipe.steps for word in split_words(step)}
    return [
        f"{line.name} is required, but no step uses it."
        for line in facts.recipe.ingredients
        if not line.optional
        and not facts.listed[line.name] & facts.in_steps
        and normalize_name(line.name).split()[-1] not in words
    ]


def _sources_resolve(facts: _Facts) -> list[str]:
    recipe = facts.recipe
    used = [*recipe.source_ids, *(item.source for item in recipe.substitutions)]
    if recipe.based_on:
        used.append(recipe.based_on)
    problems = [
        f"Source {source} was not in the prompt."
        for source in dict.fromkeys(used)
        if source is not None and source not in facts.sources
    ]
    if facts.sources:
        if not recipe.based_on:
            problems.append("based_on does not name a source.")
        problems += [
            f"The swap for {item.replace} has no source."
            for item in recipe.substitutions
            if item.source is None
        ]
    return problems


def _missing_covered(facts: _Facts) -> list[str]:
    recipe = facts.recipe
    needed = {
        food
        for line in recipe.ingredients
        if not line.optional
        for food in facts.listed[line.name]
    }
    base = facts.sources.get(recipe.based_on or "")
    needed |= set(base.required if base else [])
    lacking = needed - set(facts.intent.available) - ALWAYS_THERE
    covered = [
        *recipe.missing_ingredients,
        *(name for item in recipe.substitutions for name in (item.replace, item.with_)),
    ]
    lacking -= {food for name in covered for food in facts.foods(name)}
    return [
        f"The user does not have {name}, which the recipe or its source needs. List it in "
        "missing_ingredients or replace it in substitutions."
        for name in sorted(lacking)
    ]


RULES = {
    "no_excluded": (_no_excluded, "No excluded ingredient is used."),
    "steps_listed": (_steps_listed, "Every ingredient in the steps is listed."),
    "required_used": (_required_used, "Every required ingredient is used in a step."),
    "sources_resolve": (_sources_resolve, "Every source was in the prompt."),
    "missing_covered": (_missing_covered, "Everything the user lacks is listed or swapped."),
}


def _check(name: str, problems: list[str], good: str) -> Check:
    return Check(name=name, passed=not problems, message=" ".join(problems) or good)
