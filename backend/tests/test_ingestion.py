import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import app
from db import get_session
from ingest.chunk import MAX_TOKENS, MIN_TOKENS, recipe_chunks, split_guide
from ingest.normalize import ALIASES, find_ingredient, get_or_create_ingredient, normalize_name
from ingest.parse import RecipeFile, read_recipe
from llm.tokenizer import count_tokens
from models import Base, Chunk, Recipe, RecipeIngredient, Source
from scripts import seed_corpus

CORPUS = Path(__file__).resolve().parents[2] / "corpus"
RECIPES = [read_recipe(path) for path in sorted((CORPUS / "recipes").glob("*.json"))]


def recipe(**changes: object) -> dict:
    return {
        "title": "Test recipe",
        "origin": "test://recipe",
        "ingredients": [{"name": "Scallions"}, {"name": "test plantains", "quantity": 2}],
        "steps": ["Chop.", "Serve."],
    } | changes


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty corpus folder, with the embedding model replaced by a fixed vector."""
    monkeypatch.setattr(
        seed_corpus, "embed_documents", lambda texts: [[0.1] * 384 for _ in texts]
    )
    for folder in ("recipes/_review", "references"):
        (tmp_path / "corpus" / folder).mkdir(parents=True)
    return tmp_path / "corpus"


def write_recipe(corpus: Path, name: str = "recipes/one.json", **changes: object) -> None:
    (corpus / name).write_text(json.dumps(recipe(**changes)))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Spring   Onions ", "spring onion"),
        ("Tomatoes", "tomato"),
        ("berries", "berry"),
        ("radishes", "radish"),
        ("bay leaves", "bay leaf"),
        ("cloves", "clove"),
        ("eggs", "egg"),
        ("couscous", "couscous"),
        ("asparagus", "asparagus"),
        ("watercress", "watercress"),
        ("", ""),
    ],
)
def test_normalize_name(raw: str, expected: str) -> None:
    assert normalize_name(raw) == expected


def test_aliases_are_normalised_and_belong_to_one_ingredient() -> None:
    names = [*ALIASES, *(alias for aliases in ALIASES.values() for alias in aliases)]
    assert [normalize_name(name) for name in names] == names
    assert len(set(names)) == len(names)


def test_scallion_and_spring_onion_are_one_ingredient(session: Session) -> None:
    scallion, _ = get_or_create_ingredient(session, "Scallions")
    spring_onion, created = get_or_create_ingredient(session, "spring onion")
    assert scallion.id == spring_onion.id
    assert not created
    assert scallion.canonical_name == "spring onion"
    assert find_ingredient(session, "Green Onions") is scallion
    assert find_ingredient(session, "unobtainium") is None


@pytest.mark.parametrize(
    "text",
    [
        "# Guide\n\n" + "\n\n".join(f"## Part {i}\n\n" + "Stir the pot well. " * 25 for i in range(12)),
        "Stir the pot well. " * 400,
        "word " * 3000,
        "漢" * 1500,
        "Short one. " * 30 + "\n\n" + "word " * 390 + "\n\n" + "Short one. " * 30,
    ],
    ids=["headings", "one paragraph", "one sentence", "no spaces", "long sentence in middle"],
)
def test_guide_chunks_stay_within_the_limit(text: str) -> None:
    chunks = split_guide(text)
    assert len(chunks) > 1
    assert all(chunk.token_count <= MAX_TOKENS for chunk in chunks)
    assert all(chunk.token_count == count_tokens(chunk.text) for chunk in chunks)


def test_guide_chunks_are_full_overlap_and_keep_every_sentence() -> None:
    sentences = [f"Sentence number {i} says to stir the pot." for i in range(150)]
    chunks = split_guide("## Stirring\n\n" + " ".join(sentences))
    assert all(chunk.token_count >= MIN_TOKENS for chunk in chunks[:-1])
    assert all(chunk.section == "Stirring" for chunk in chunks)
    for before, after in zip(chunks, chunks[1:]):
        assert after.text[:60] in before.text[-300:]
    joined = " ".join(chunk.text for chunk in chunks)
    assert all(sentence in joined for sentence in sentences)


def test_long_recipe_becomes_ingredients_and_steps() -> None:
    short = recipe_chunks(RecipeFile.model_validate(recipe()))
    assert [chunk.section for chunk in short] == ["recipe"]

    steps = ["Stir the pot slowly until it thickens."] * 120
    long = recipe_chunks(RecipeFile.model_validate(recipe(steps=steps)))
    assert {chunk.section for chunk in long} == {"ingredients", "steps"}
    assert all(chunk.token_count <= 512 for chunk in long)


def test_seeding_twice_creates_no_duplicates(session: Session, corpus: Path) -> None:
    write_recipe(corpus)
    write_recipe(corpus, "recipes/_review/two.json", origin="test://two")
    (corpus / "references/guide.md").write_text("# Test guide\n\nStir well.")

    def totals() -> list[int | None]:
        return [
            session.scalar(select(func.count()).select_from(table))
            for table in Base.metadata.sorted_tables
        ]

    created, skipped = seed_corpus.seed(session, corpus)
    assert (created["sources"], created["recipes"], created["chunks"]) == (2, 1, 2)
    assert skipped == []
    before = totals()

    created, skipped = seed_corpus.seed(session, corpus)
    assert (created.total(), skipped) == (0, [])
    assert totals() == before


def test_edited_recipe_is_updated_in_place(session: Session, corpus: Path) -> None:
    write_recipe(corpus)
    seed_corpus.seed(session, corpus)
    row = session.scalars(select(Recipe).where(Recipe.title == "Test recipe")).one()

    write_recipe(corpus, title="Renamed", steps=["Chop.", "Fry.", "Serve."])
    created, _ = seed_corpus.seed(session, corpus)
    session.refresh(row)
    assert row.title == "Renamed"
    assert (created["recipes"], created["chunks"]) == (0, 1)
    chunk = session.scalars(select(Chunk).where(Chunk.recipe_id == row.id)).one()
    assert "Fry." in chunk.text


def test_bad_files_are_skipped_whole_with_a_reason(session: Session, corpus: Path) -> None:
    write_recipe(corpus)
    write_recipe(corpus, "recipes/no-steps.json", origin="test://2", steps=[])
    twice = [{"name": "scallion"}, {"name": "spring onion"}]
    write_recipe(corpus, "recipes/twice.json", origin="test://3", ingredients=twice)
    (corpus / "recipes/broken.json").write_text("{")
    (corpus / "references/broken.pdf").write_bytes(b"not a pdf")

    created, skipped = seed_corpus.seed(session, corpus)
    assert created["recipes"] == 1
    assert sorted(reason.split(":")[0] for reason in skipped) == [
        "broken.json",
        "broken.pdf",
        "no-steps.json",
        "twice.json",
    ]
    assert session.scalar(select(Source).where(Source.origin == "test://3")) is None


def test_missing_values_are_stored_as_unknown(session: Session, corpus: Path) -> None:
    write_recipe(corpus)
    seed_corpus.seed(session, corpus)
    source = session.scalars(select(Source).where(Source.origin == "test://recipe")).one()
    assert source.license == "unknown"
    quantities = session.scalars(
        select(RecipeIngredient.quantity)
        .join(Recipe, Recipe.id == RecipeIngredient.recipe_id)
        .where(Recipe.source_id == source.id)
    ).all()
    assert None in quantities


def test_source_chunks_endpoint(session: Session, corpus: Path) -> None:
    write_recipe(corpus)
    seed_corpus.seed(session, corpus)
    source_id = session.scalar(select(Source.id).where(Source.origin == "test://recipe"))
    app.dependency_overrides[get_session] = lambda: session
    try:
        client = TestClient(app)
        [chunk] = client.get(f"/sources/{source_id}/chunks").json()
        assert chunk["token_count"] == count_tokens(chunk["text"])
        assert chunk["embed_model"] == "BAAI/bge-small-en-v1.5"
        assert client.get("/sources/0/chunks").status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_starter_recipes_cover_the_demo() -> None:
    def using(*names: str) -> int:
        return sum(
            any(_canonical(line.name) in names for line in data.ingredients if not line.optional)
            for data in RECIPES
        )

    assert len(RECIPES) == 30
    assert {data.license for data in RECIPES} == {"original"}
    assert using("chicken", "plantain") >= 6
    assert using("honey") >= 2
    assert using("mushroom", "potato") >= 2


@pytest.mark.parametrize("data", RECIPES, ids=lambda data: data.title)
def test_starter_recipe_uses_every_required_ingredient(data: RecipeFile) -> None:
    steps = " ".join(data.steps).lower()
    for line in data.ingredients:
        if not line.optional:
            names = {normalize_name(line.name), _canonical(line.name)}
            assert any(name in steps for name in names), line.name


def _canonical(name: str) -> str:
    name = normalize_name(name)
    return next((key for key, aliases in ALIASES.items() if name in aliases), name)
