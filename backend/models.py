from datetime import datetime
from decimal import Decimal
from typing import Annotated, Any

from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Text,
    false,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

Id = Annotated[int, mapped_column(BigInteger, Identity(), primary_key=True)]
CreatedAt = Annotated[
    datetime, mapped_column(DateTime(timezone=True), server_default=func.now())
]


class Base(DeclarativeBase):
    type_annotation_map = {str: Text, dict[str, Any]: JSONB, list[Any]: JSONB}


class Source(Base):
    __tablename__ = "sources"
    __table_args__ = (
        CheckConstraint(
            "source_type IN ('recipe', 'reference')", name="ck_sources_source_type"
        ),
    )

    id: Mapped[Id]
    title: Mapped[str]
    origin: Mapped[str] = mapped_column(unique=True)
    license: Mapped[str] = mapped_column(server_default="unknown")
    version: Mapped[str | None]
    source_type: Mapped[str]
    created_at: Mapped[CreatedAt]


class Recipe(Base):
    __tablename__ = "recipes"

    id: Mapped[Id]
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"))
    title: Mapped[str]
    servings: Mapped[int | None]
    duration_minutes: Mapped[int | None]
    cuisine: Mapped[str | None]
    description: Mapped[str | None]


class Ingredient(Base):
    __tablename__ = "ingredients"
    __table_args__ = (
        CheckConstraint(
            "canonical_name = lower(btrim(canonical_name)) AND canonical_name <> ''",
            name="ck_ingredients_canonical_name",
        ),
        Index("ix_ingredients_aliases", "aliases", postgresql_using="gin"),
    )

    id: Mapped[Id]
    canonical_name: Mapped[str] = mapped_column(unique=True)
    aliases: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{}'"))


class RecipeIngredient(Base):
    __tablename__ = "recipe_ingredients"
    __table_args__ = (
        # Null means unknown, so a stored 0 is always a mistake.
        CheckConstraint("quantity > 0", name="ck_recipe_ingredients_quantity"),
    )

    recipe_id: Mapped[int] = mapped_column(ForeignKey("recipes.id"), primary_key=True)
    ingredient_id: Mapped[int] = mapped_column(
        ForeignKey("ingredients.id"), primary_key=True
    )
    quantity: Mapped[Decimal | None]
    unit: Mapped[str | None]
    optional: Mapped[bool] = mapped_column(server_default=false())
    raw_text: Mapped[str | None]


class RecipeStep(Base):
    __tablename__ = "recipe_steps"

    recipe_id: Mapped[int] = mapped_column(ForeignKey("recipes.id"), primary_key=True)
    position: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    instruction: Mapped[str]


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        Index(
            "ix_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("ix_chunks_tsv", "tsv", postgresql_using="gin"),
    )

    id: Mapped[Id]
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id"))
    recipe_id: Mapped[int | None] = mapped_column(ForeignKey("recipes.id"))
    section: Mapped[str | None]
    text: Mapped[str]
    token_count: Mapped[int]
    embedding: Mapped[list[float]] = mapped_column(VECTOR(384))
    embed_model: Mapped[str]
    tsv: Mapped[str] = mapped_column(
        TSVECTOR, Computed("to_tsvector('english', text)", persisted=True)
    )


class PantryItem(Base):
    __tablename__ = "pantry_items"
    __table_args__ = (
        CheckConstraint("status IN ('have', 'dont_have')", name="ck_pantry_items_status"),
    )

    id: Mapped[Id]
    ingredient_id: Mapped[int] = mapped_column(ForeignKey("ingredients.id"), unique=True)
    status: Mapped[str]
    added_at: Mapped[CreatedAt]


class QueryRun(Base):
    __tablename__ = "query_runs"
    __table_args__ = (
        CheckConstraint(
            "mode IN ('no_context', 'full_context', 'vanilla_rag', 'advanced_rag')",
            name="ck_query_runs_mode",
        ),
    )

    id: Mapped[Id]
    mode: Mapped[str]
    request: Mapped[str]
    pantry_snapshot: Mapped[list[Any] | None]
    filters: Mapped[dict[str, Any] | None]
    candidates: Mapped[dict[str, Any] | None]
    ranks: Mapped[list[Any] | None]
    prompt: Mapped[dict[str, Any] | None]
    answer: Mapped[dict[str, Any] | None]
    validation: Mapped[dict[str, Any] | None]
    usage: Mapped[dict[str, Any] | None]
    latency_ms: Mapped[int | None]
    created_at: Mapped[CreatedAt]
