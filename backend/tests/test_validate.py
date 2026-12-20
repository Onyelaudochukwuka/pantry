import json
from typing import Any

import pytest

from ingest.normalize import ALIASES, DIFFERENT_FOODS
from rag.intent import ResolvedIntent
from rag.prompt import PromptSource
from rag.validate import validate

NAMES = {
    name: canonical
    for canonical in [
        "chicken", "plantain", "sesame seed", "spring onion", "honey", "potato", "onion",
        "cooking oil", "olive oil", "salt", "water", *DIFFERENT_FOODS,
    ]
    for name in (canonical, *ALIASES.get(canonical, []))
}  # fmt: skip
INTENT = ResolvedIntent(
    available=["chicken", "plantain", "sesame seed", "spring onion"],
    excluded=["honey", "potato", "truffle"],
    read_by="model",
)
SOURCES = [
    PromptSource(
        id="S1",
        kind="recipe",
        title="Honey chicken",
        text="",
        required=["chicken", "plantain", "honey"],
    ),
    PromptSource(id="S4", kind="guide", title="Swaps", text=""),
]


def recipe(**changes: Any) -> dict[str, Any]:
    return {
        "title": "Chicken",
        "servings": 2,
        "based_on": "S1",
        "ingredients": [
            {"name": "boneless chicken thighs", "quantity": 400, "unit": "g"},
            {"name": "ripe plantain", "quantity": 2, "unit": None},
            {"name": "maple syrup", "quantity": 2, "unit": "tbsp"},
            {"name": "olive oil", "optional": True},
        ],
        "missing_ingredients": [],
        "substitutions": [{"replace": "honey", "with": "maple syrup", "source": "S4"}],
        "steps": ["Fry the chicken and plantains in the oil.", "Add the syrup and a splash of water."],
        "source_ids": ["S1", "S4"],
        "adaptation_notes": "Maple syrup stands in for honey.",
    } | changes


def line(name: str, optional: bool = False) -> dict[str, Any]:
    return {"name": name, "quantity": None, "unit": None, "optional": optional}


def failed(reply: dict[str, Any] | str, intent: ResolvedIntent = INTENT) -> set[str]:
    raw = reply if isinstance(reply, str) else json.dumps(reply)
    _, checks = validate(raw, intent, SOURCES, NAMES)
    assert len(checks) == 6
    return {check.name for check in checks if not check.passed}


def test_good_recipe_passes_every_check() -> None:
    assert failed(recipe()) == set()


def test_fenced_json_is_read() -> None:
    assert failed("```json\n" + json.dumps(recipe()) + "\n```") == set()


@pytest.mark.parametrize("raw", ["", "   ", "Here you go!", '{"title": "x"}', "[]"])
def test_unreadable_reply_fails_every_check(raw: str) -> None:
    assert len(failed(raw)) == 6


@pytest.mark.parametrize("quantity", [0, -1])
def test_zero_quantity_fails_the_schema(quantity: int) -> None:
    bad = [line("chicken") | {"quantity": quantity}]
    assert "schema" in failed(recipe(ingredients=bad))


@pytest.mark.parametrize(
    "changes",
    [
        {"ingredients": [*recipe()["ingredients"], line("raw honey", True)]},
        {"steps": [*recipe()["steps"], "Drizzle with honey."]},
        {"steps": [*recipe()["steps"], "Serve with potatoes."]},
        {"steps": [*recipe()["steps"], "Shave truffles on top."]},
    ],
)
def test_excluded_ingredient_fails(changes: dict[str, Any]) -> None:
    assert "no_excluded" in failed(recipe(**changes))


def test_sweet_potato_is_not_potato() -> None:
    swapped = recipe(
        ingredients=[*recipe()["ingredients"], line("sweet potato")],
        steps=[*recipe()["steps"], "Roast the sweet potatoes."],
        missing_ingredients=["sweet potato"],
    )
    assert failed(swapped) == set()


def test_unlisted_ingredient_in_a_step_fails() -> None:
    assert failed(recipe(steps=[*recipe()["steps"], "Add the salt."])) == {"steps_listed"}


def test_short_name_in_a_step_means_the_listed_one() -> None:
    short = recipe(
        ingredients=[*recipe()["ingredients"], line("spring onion")],
        steps=[*recipe()["steps"], "Scatter with the onions."],
    )
    assert failed(short) == set()


def test_unused_required_ingredient_fails() -> None:
    unused = recipe(ingredients=[*recipe()["ingredients"], line("sesame seed")])
    assert failed(unused) == {"required_used"}
    optional = recipe(ingredients=[*recipe()["ingredients"], line("sesame seed", True)])
    assert failed(optional) == set()


@pytest.mark.parametrize(
    "changes",
    [
        {"source_ids": ["S1", "S9"]},
        {"based_on": None},
        {"substitutions": [{"replace": "honey", "with": "maple syrup", "source": "S7"}]},
        {"substitutions": [{"replace": "honey", "with": "maple syrup", "source": None}]},
    ],
)
def test_unknown_source_fails(changes: dict[str, Any]) -> None:
    assert failed(recipe(**changes)) == {"sources_resolve"}


def test_lacking_ingredient_must_be_listed_or_swapped() -> None:
    silent = recipe(substitutions=[])
    assert failed(silent) == {"missing_covered"}
    listed = recipe(substitutions=[], missing_ingredients=["honey", "maple syrup"])
    assert failed(listed) == set()
