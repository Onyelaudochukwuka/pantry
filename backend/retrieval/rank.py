from collections.abc import Iterable, Mapping
from typing import Any, Literal

from pydantic import BaseModel

from config import settings
from models import Recipe


class RankedRecipe(BaseModel):
    recipe_id: int
    title: str
    relevance: float
    coverage: float
    preference_fit: float
    score: float
    label: Literal["exact", "adapted"]
    have: int
    required: int
    missing: list[str]


def final_score(relevance: float, coverage: float, preference_fit: float) -> float:
    return (
        settings.weight_relevance * relevance
        + settings.weight_coverage * coverage
        + settings.weight_preference * preference_fit
    )


def preference_fit(duration_minutes: int | None, time_limit_minutes: int | None) -> float:
    """The time limit is the only preference we can check. An unknown time fails it."""
    if time_limit_minutes is None:
        return 1.0
    return float(duration_minutes is not None and duration_minutes <= time_limit_minutes)


def rank_recipes(
    recipes: Iterable[Recipe],
    relevance: Mapping[int, float],
    coverage_rows: Iterable[Mapping[str, Any]],
    time_limit_minutes: int | None,
) -> list[RankedRecipe]:
    coverage_by_id = {row["id"]: row for row in coverage_rows}
    ranked = []
    for recipe in recipes:
        row = coverage_by_id[recipe.id]
        have, required, missing = row["have"], row["required"], row["missing"] or []
        coverage = have / required if required else 0.0
        fit = preference_fit(recipe.duration_minutes, time_limit_minutes)
        ranked.append(
            RankedRecipe(
                recipe_id=recipe.id,
                title=recipe.title,
                relevance=relevance[recipe.id],
                coverage=coverage,
                preference_fit=fit,
                score=final_score(relevance[recipe.id], coverage, fit),
                label="adapted" if missing else "exact",
                have=have,
                required=required,
                missing=sorted(missing),
            )
        )
    return sorted(ranked, key=lambda recipe: (-recipe.score, recipe.recipe_id))
