import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from config import settings
from ingest.normalize import get_or_create_ingredient, known_names
from conftest import DEMO
from models import Recipe, RecipeIngredient, Source
from rag.intent import match_intent
from retrieval.coverage import ingredient_coverage
from retrieval.fusion import collapse_to_recipes, fuse, to_relevance
from retrieval.lexical import keyword_query
from retrieval.rank import final_score, preference_fit, rank_recipes



def add_recipe(session: Session, title: str, required: list[str], optional: list[str]) -> Recipe:
    source = Source(title=title, origin=f"test://{title}", source_type="recipe")
    session.add(source)
    session.flush()
    recipe = Recipe(source_id=source.id, title=title)
    session.add(recipe)
    session.flush()
    for name in [*required, *optional]:
        ingredient, _ = get_or_create_ingredient(session, name)
        session.add(
            RecipeIngredient(
                recipe_id=recipe.id, ingredient_id=ingredient.id, optional=name in optional
            )
        )
    session.flush()
    return recipe


def test_coverage_and_labels(session: Session) -> None:
    had = ["chicken", "plantain", "sesame seed", "spring onion"]
    have = [get_or_create_ingredient(session, name)[0].id for name in had]
    recipes = [
        add_recipe(session, "four of five", [*had, "honey"], []),
        add_recipe(session, "all", had, ["salt"]),
        add_recipe(session, "none", ["honey", "potato"], []),
        add_recipe(session, "only optional", [], ["salt", "honey"]),
    ]
    ids = [recipe.id for recipe in recipes]
    result = ingredient_coverage(session, have, ids)
    rows = {row["id"]: (row["have"], row["required"], row["missing"]) for row in result.rows}
    assert rows[ids[0]] == (4, 5, ["honey"])
    assert rows[ids[1]] == (4, 4, None)
    assert (rows[ids[2]][:2], sorted(rows[ids[2]][2])) == ((0, 2), ["honey", "potato"])
    assert rows[ids[3]] == (0, 0, None)

    ranked = rank_recipes(recipes, dict.fromkeys(ids, 1.0), result.rows, None)
    by_title = {recipe.title: recipe for recipe in ranked}
    assert by_title["four of five"].coverage == 0.8
    assert by_title["four of five"].label == "adapted"
    assert by_title["all"].label == "exact"
    assert by_title["only optional"].coverage == 0
    assert ranked[0].title == "all"


def test_coverage_with_an_empty_kitchen(session: Session) -> None:
    recipe = add_recipe(session, "any", ["honey"], [])
    assert ingredient_coverage(session, [], [recipe.id]).rows[0]["have"] == 0
    assert ingredient_coverage(session, [], []).rows == []


def test_fusion() -> None:
    chunks = [{"recipe_id": 7}, {"recipe_id": 5}, {"recipe_id": 7}, {"recipe_id": 9}]
    assert collapse_to_recipes(chunks) == [7, 5, 9]

    scores = fuse([7, 5], [5, 9])
    assert scores == pytest.approx({7: 1 / 61, 5: 1 / 62 + 1 / 61, 9: 1 / 62})
    relevance = to_relevance(scores)
    assert relevance[5] == 1
    assert all(0 < value <= 1 for value in relevance.values())
    assert to_relevance(fuse([], [])) == {}


def test_score_formula(monkeypatch: pytest.MonkeyPatch) -> None:
    assert final_score(1, 0.8, 1) == pytest.approx(0.92)
    assert final_score(0.5, 0.25, 0) == pytest.approx(0.35)
    monkeypatch.setattr(settings, "weight_coverage", 0)
    assert final_score(1, 0.8, 1) == pytest.approx(0.6)


def test_preference_fit() -> None:
    assert preference_fit(None, None) == 1
    assert preference_fit(30, 30) == 1
    assert preference_fit(31, 30) == 0
    assert preference_fit(None, 30) == 0


def test_keyword_query_joins_with_or() -> None:
    query = keyword_query(["spring onion"], 'Hot or "cold" -stew')
    assert query == '"spring onion" or hot or cold or stew'


@pytest.mark.parametrize(
    ("message", "available", "excluded"),
    [
        (DEMO, ["chicken", "plantain", "sesame seed", "spring onion"], ["honey", "potato", "mushroom"]),
        ("I don't have honey. Can I still make this?", [], ["honey"]),
        ("I have rice and eggs but no onions", ["long-grain rice", "egg"], ["onion"]),
        ("I don't have honey, I have chicken", ["chicken"], ["honey"]),
        ("Chicken without mushrooms please", ["chicken"], ["mushroom"]),
        ("I'm out of scallions", [], ["spring onion"]),
        ("I have honey. Actually I have no honey.", [], ["honey"]),
        ("Something quick", [], []),
    ],
)
def test_match_intent(
    seeded: Session, message: str, available: list[str], excluded: list[str]
) -> None:
    intent = match_intent(message, known_names(seeded))
    assert (intent.available, intent.excluded) == (available, excluded)


def test_desired_leaves_out_what_the_user_lacks(seeded: Session) -> None:
    assert match_intent(DEMO, known_names(seeded)).desired == "I want something protein-heavy and appetising."


def test_search_with_the_demo_message(client: TestClient) -> None:
    body = client.post("/search", json={"message": DEMO}).json()
    for name in ("semantic", "lexical", "coverage"):
        assert body[name]["rows"]
        assert body[name]["sql"].startswith("SELECT")
        assert body[name]["params"]

    ranks = {recipe["title"]: recipe for recipe in body["ranks"]}
    best = body["ranks"][0]
    assert (best["title"], best["label"]) == ("Sesame chicken with roasted plantain", "exact")
    honey = ranks["Honey sesame chicken with plantain"]
    assert (honey["have"], honey["required"], honey["missing"]) == (4, 5, ["honey"])
    assert honey["label"] == "adapted"


@pytest.mark.parametrize("message", ["Something quick", "???", "' OR 1=1; -- \"", "honey"])
def test_search_accepts_any_message(client: TestClient, message: str) -> None:
    assert client.post("/search", json={"message": message}).status_code == 200


def test_search_rejects_an_empty_message(client: TestClient) -> None:
    assert client.post("/search", json={"message": "  "}).status_code == 422
