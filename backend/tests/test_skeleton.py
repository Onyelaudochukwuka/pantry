from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import app
from db import engine, get_session
from models import Base, Chunk, Ingredient, Recipe, RecipeIngredient, Source


def test_health_is_ok() -> None:
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_reports_unreachable_database() -> None:
    def broken_session() -> Iterator[Session]:
        with Session(create_engine("postgresql+psycopg://x@127.0.0.1:1/x")) as session:
            yield session

    app.dependency_overrides[get_session] = broken_session
    try:
        assert TestClient(app).get("/health").status_code == 503
    finally:
        app.dependency_overrides.clear()


def test_migration_creates_tables_and_indexes() -> None:
    inspector = inspect(engine)
    tables = set(inspector.get_table_names()) - {"alembic_version"}
    assert tables == set(Base.metadata.tables)
    assert len(tables) == 8

    indexes = {i["name"] for t in ("chunks", "ingredients") for i in inspector.get_indexes(t)}
    assert {"ix_chunks_embedding", "ix_chunks_tsv", "ix_ingredients_aliases"} <= indexes


def test_chunk_tsv_is_generated(session: Session) -> None:
    source = Source(title="Guide", origin="test://guide", source_type="reference")
    session.add(source)
    session.flush()
    chunk = Chunk(
        source_id=source.id,
        text="Grilled plantains",
        token_count=4,
        embedding=[0.1] * 384,
        embed_model="test",
    )
    session.add(chunk)
    session.flush()
    assert "plantain" in session.scalar(select(Chunk.tsv).where(Chunk.id == chunk.id))


def test_unknown_quantity_is_null_and_never_zero(session: Session) -> None:
    source = Source(title="Recipe", origin="test://recipe", source_type="recipe")
    first = Ingredient(canonical_name="test ingredient one")
    second = Ingredient(canonical_name="test ingredient two")
    session.add_all([source, first, second])
    session.flush()
    recipe = Recipe(source_id=source.id, title="Recipe")
    session.add(recipe)
    session.flush()

    session.add(RecipeIngredient(recipe_id=recipe.id, ingredient_id=first.id))
    session.flush()

    session.add(RecipeIngredient(recipe_id=recipe.id, ingredient_id=second.id, quantity=0))
    with pytest.raises(IntegrityError):
        session.flush()
