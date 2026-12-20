import re
from typing import Annotated, Literal

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from ingest.normalize import known_names, name_at, normalize_name, split_words
from llm import client
from llm.client import LLMError, Message, Reply, json_part
from models import Ingredient, PantryItem

NEGATIVE = {"no", "not", "without", "cannot", "avoid", "allergic", "lack", "except"}

SYSTEM = """You read a message sent to a cooking assistant and reply with one JSON object.
Do not answer the message. Use exactly these fields:
{
  "available": ["chicken", "plantain"],
  "excluded": ["honey"],
  "dietary": [],
  "desired": "protein-heavy and appetising",
  "time_limit_minutes": null,
  "servings": null
}
- available: ingredients the person says they have.
- excluded: ingredients the person says they do not have or do not want.
- dietary: diets, allergies or religious food rules, such as "vegan" or "nut allergy".
- desired: what they want to eat, in their own words, without the ingredients they lack.
- time_limit_minutes and servings: whole numbers, or null when not stated.
Write each ingredient in lower case and singular, without amounts. Never guess. Leave a list
empty when the message does not mention it."""


class Intent(BaseModel):
    available: list[str] = []
    excluded: list[str] = []
    dietary: list[str] = []
    desired: str = ""
    time_limit_minutes: Annotated[int, Field(gt=0)] | None = None
    servings: Annotated[int, Field(gt=0)] | None = None


class Mentioned(BaseModel):
    available: list[str] = []
    excluded: list[str] = []


class ResolvedIntent(Intent):
    """The intent after names are matched and the saved pantry is merged in."""

    unknown: list[str] = []
    # What this message alone named, so the page can offer to save it.
    mentioned: Mentioned = Mentioned()
    read_by: Literal["model", "code"]
    problem: str | None = None


class PantryEntry(BaseModel):
    name: str
    status: Literal["have", "dont_have"]


def read_pantry(session: Session) -> list[PantryEntry]:
    rows = session.execute(
        select(Ingredient.canonical_name, PantryItem.status)
        .join(PantryItem, PantryItem.ingredient_id == Ingredient.id)
        .order_by(Ingredient.canonical_name)
    )
    return [PantryEntry(name=name, status=status) for name, status in rows]


def understand(
    session: Session,
    message: str,
    pantry: list[PantryEntry],
    previous: ResolvedIntent | None = None,
) -> tuple[ResolvedIntent, list[Reply]]:
    """Ask the model for the intent, and fall back to matching names in code."""
    replies: list[Reply] = []
    problem: str | None = None
    intent: Intent | None = None
    messages: list[Message] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": message},
    ]
    try:
        for _ in range(2):
            reply = client.complete(messages)
            replies.append(reply)
            try:
                intent = Intent.model_validate_json(json_part(reply.text))
                break
            except ValidationError:
                problem = "The model's reply could not be read, so code matched the names."
    except LLMError as error:
        problem = str(error)

    names = known_names(session)
    read_by: Literal["model", "code"] = "model"
    if intent is None:
        intent, read_by = match_intent(message, names), "code"
    else:
        problem = None
    resolved = resolve(intent, names, pantry, previous)
    resolved.desired = resolved.desired or ", ".join(resolved.available) or message
    resolved.read_by, resolved.problem = read_by, problem
    return resolved, replies


def resolve(
    intent: Intent,
    names: dict[str, str],
    pantry: list[PantryEntry],
    previous: ResolvedIntent | None = None,
) -> ResolvedIntent:
    """Map names to ingredients and merge. The newest statement wins over older ones."""

    def canonical(raw: list[str]) -> list[str]:
        cleaned = [normalize_name(name) for name in raw]
        return list(dict.fromkeys(names.get(name, name) for name in cleaned if name))

    excluded = canonical(intent.excluded)
    available = [name for name in canonical(intent.available) if name not in excluded]
    mentioned = Mentioned(available=available, excluded=excluded)

    if previous:
        older_have, older_lack = previous.available, previous.excluded
    else:
        older_have = [entry.name for entry in pantry if entry.status == "have"]
        older_lack = [entry.name for entry in pantry if entry.status == "dont_have"]
    available = available + [
        name for name in older_have if name not in available and name not in excluded
    ]
    excluded = excluded + [
        name for name in older_lack if name not in excluded and name not in available
    ]
    known = set(names.values())
    return ResolvedIntent(
        available=available,
        excluded=excluded,
        dietary=list(dict.fromkeys([*(previous.dietary if previous else []), *intent.dietary])),
        desired=previous.desired if previous else intent.desired,
        time_limit_minutes=intent.time_limit_minutes
        or (previous.time_limit_minutes if previous else None),
        servings=intent.servings or (previous.servings if previous else None),
        unknown=[name for name in [*available, *excluded] if name not in known],
        mentioned=mentioned,
        read_by="model",
    )


def match_intent(message: str, names: dict[str, str]) -> Intent:
    """Find known ingredient names in the message, without a model.

    shortcut: it reads simple wording only, and leaves dietary rules, time, servings and
    unknown names empty. It is the fallback for when the model cannot be used.
    """
    available: list[str] = []
    excluded: list[str] = []
    wishes: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", message.strip()):
        have, lack = _match_sentence(sentence, names)
        available += have
        excluded += lack
        if not have and not lack:
            wishes.append(sentence)
    available = [name for name in dict.fromkeys(available) if name not in excluded]
    return Intent(
        available=available,
        excluded=list(dict.fromkeys(excluded)),
        # With no sentence about the dish itself, search for what the user has.
        desired=" ".join(wishes) or ", ".join(available) or message,
    )


def _match_sentence(sentence: str, names: dict[str, str]) -> tuple[list[str], list[str]]:
    """Names after a negative word are lacking, until "but" or "I have" turns it back."""
    words = split_words(sentence)
    have: list[str] = []
    lack: list[str] = []
    negative = False
    at = 0
    while at < len(words):
        if match := name_at(words, at, names):
            name, size = match
            (lack if negative else have).append(names[name])
            at += size
            continue
        pair = words[at : at + 2]
        if words[at] in NEGATIVE or words[at].endswith("n't") or pair == ["out", "of"]:
            negative = True
        elif words[at] in ("but", "i've") or pair == ["i", "have"]:
            negative = False
        at += 1
    return have, lack
