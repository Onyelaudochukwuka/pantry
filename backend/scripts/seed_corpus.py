"""Load corpus/recipes and corpus/references into the database. Safe to run twice."""

from collections import Counter
from pathlib import Path

from pypdf.errors import PyPdfError
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from config import settings
from db import engine
from ingest.chunk import TextChunk, recipe_chunks, split_guide
from ingest.embed import embed_documents
from ingest.normalize import get_or_create_ingredient
from ingest.parse import RecipeFile, read_guide, read_recipe
from models import Chunk, Recipe, RecipeIngredient, RecipeStep, Source

ROOT = Path(__file__).resolve().parents[2]
COUNTED = ("sources", "recipes", "ingredients", "chunks")
# Guides have no licence field, so any other guide is stored as unknown.
ORIGINAL_GUIDES = {
    "corpus/references/ingredient-substitutions.md",
    "corpus/references/cooking-techniques.md",
}


def seed(session: Session, corpus: Path) -> tuple[Counter[str], list[str]]:
    """Load every file. Return what was created, and what was skipped with the reason."""
    created: Counter[str] = Counter()
    skipped: list[str] = []
    recipes = sorted((corpus / "recipes").glob("*.json"))
    guides = sorted(
        path for path in (corpus / "references").glob("*") if path.suffix in (".md", ".pdf")
    )
    for path in [*recipes, *guides]:
        counts: Counter[str] = Counter()
        try:
            # A savepoint per file, so a bad file leaves nothing half-loaded.
            with session.begin_nested():
                if path.suffix == ".json":
                    load_recipe(session, read_recipe(path), counts)
                else:
                    origin = path.relative_to(corpus.parent).as_posix()
                    load_guide(session, origin, read_guide(path), counts)
        except (ValueError, PyPdfError) as error:
            skipped.append(f"{path.name}: {error}")
        else:
            created += counts
    return created, skipped


def load_recipe(session: Session, data: RecipeFile, counts: Counter[str]) -> None:
    source = get_or_create_source(
        session, data.origin, data.title, data.license, "recipe", counts
    )
    recipe = session.scalar(select(Recipe).where(Recipe.source_id == source.id))
    if recipe is None:
        recipe = Recipe(source_id=source.id)
        session.add(recipe)
        counts["recipes"] += 1
    recipe.title = data.title
    recipe.servings = data.servings
    recipe.duration_minutes = data.duration_minutes
    recipe.cuisine = data.cuisine
    recipe.description = data.description
    session.flush()

    for table in (RecipeIngredient, RecipeStep):
        session.execute(delete(table).where(table.recipe_id == recipe.id))
    seen: set[int] = set()
    for line in data.ingredients:
        ingredient, is_new = get_or_create_ingredient(session, line.name)
        counts["ingredients"] += is_new
        if ingredient.id in seen:
            raise ValueError(f"{ingredient.canonical_name!r} is listed twice")
        seen.add(ingredient.id)
        session.add(
            RecipeIngredient(
                recipe_id=recipe.id,
                ingredient_id=ingredient.id,
                quantity=line.quantity,
                unit=line.unit,
                optional=line.optional,
                raw_text=line.raw_text,
            )
        )
    session.add_all(
        RecipeStep(recipe_id=recipe.id, position=position, instruction=step)
        for position, step in enumerate(data.steps, start=1)
    )
    save_chunks(session, source.id, recipe.id, recipe_chunks(data), counts)


def load_guide(session: Session, origin: str, text: str, counts: Counter[str]) -> None:
    first_line = text.strip().splitlines()[0]
    title = first_line.lstrip("# ") if first_line.startswith("#") else Path(origin).stem
    license = "original" if origin in ORIGINAL_GUIDES else "unknown"
    source = get_or_create_source(session, origin, title, license, "reference", counts)
    save_chunks(session, source.id, None, split_guide(text), counts)


def get_or_create_source(
    session: Session,
    origin: str,
    title: str,
    license: str,
    source_type: str,
    counts: Counter[str],
) -> Source:
    source = session.scalar(select(Source).where(Source.origin == origin))
    if source is None:
        source = Source(origin=origin)
        session.add(source)
        counts["sources"] += 1
    source.title = title
    source.license = license
    source.source_type = source_type
    session.flush()
    return source


def save_chunks(
    session: Session,
    source_id: int,
    recipe_id: int | None,
    chunks: list[TextChunk],
    counts: Counter[str],
) -> None:
    """Replace the source's chunks, unless the text and the model are unchanged."""
    saved = session.execute(
        select(Chunk.section, Chunk.text, Chunk.embed_model)
        .where(Chunk.source_id == source_id)
        .order_by(Chunk.id)
    ).all()
    if [tuple(row) for row in saved] == [
        (chunk.section, chunk.text, settings.embed_model) for chunk in chunks
    ]:
        return
    session.execute(delete(Chunk).where(Chunk.source_id == source_id))
    vectors = embed_documents([chunk.text for chunk in chunks])
    for chunk, vector in zip(chunks, vectors, strict=True):
        session.add(
            Chunk(
                source_id=source_id,
                recipe_id=recipe_id,
                section=chunk.section,
                text=chunk.text,
                token_count=chunk.token_count,
                embedding=vector,
                embed_model=settings.embed_model,
            )
        )
        session.flush()  # One at a time, so ids follow the order of the text.
    counts["chunks"] += len(chunks)


def main() -> None:
    with Session(engine) as session:
        created, skipped = seed(session, ROOT / "corpus")
        session.commit()
        sources = session.execute(select(Source.id, Source.title).order_by(Source.id)).all()
    print("Sources in the database:")
    for source_id, title in sources:
        print(f"  {source_id:>4}  {title}")
    print("Created: " + ", ".join(f"{created[name]} {name}" for name in COUNTED))
    print(f"Skipped: {len(skipped)}")
    for reason in skipped:
        print(f"  {reason}")


if __name__ == "__main__":
    main()
