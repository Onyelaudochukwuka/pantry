from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

RRF_K = 60


def collapse_to_recipes(rows: Iterable[Mapping[str, Any]]) -> list[int]:
    """Recipe ids in the order of their best chunk."""
    return list(dict.fromkeys(row["recipe_id"] for row in rows))


def fuse(*rankings: list[int]) -> dict[int, float]:
    """Reciprocal rank fusion: the sum of 1 / (60 + position), counting from 1."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for position, recipe_id in enumerate(ranking, start=1):
            scores[recipe_id] += 1 / (RRF_K + position)
    return dict(scores)


def to_relevance(scores: Mapping[int, float]) -> dict[int, float]:
    """Scale so that the best recipe scores 1."""
    best = max(scores.values(), default=1)
    return {recipe_id: score / best for recipe_id, score in scores.items()}
