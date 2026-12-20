import json
import logging
from collections import Counter
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Any, Literal, get_args

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, StringConstraints
from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

import teaching
from db import engine, get_session
from ingest.embed import get_model
from ingest.normalize import find_ingredient
from ingest.parse import RecipeFile
from models import Chunk, Ingredient, PantryItem, QueryRun, Source
from rag.pipeline import Mode, SearchResult, ask, search
from scripts.seed_corpus import load_guide, load_recipe

log = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    get_model()  # Load once at startup, so the first question is not slow.
    yield


app = FastAPI(title="Pantry", lifespan=lifespan)
app.include_router(teaching.router)

Db = Annotated[Session, Depends(get_session)]
Message = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class FromRow(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class ChunkOut(FromRow):
    id: int
    recipe_id: int | None
    section: str | None
    text: str
    token_count: int
    embed_model: str


class RunOut(FromRow):
    id: int
    mode: Mode
    request: str
    pantry_snapshot: list[Any] | None
    filters: dict[str, Any] | None
    candidates: dict[str, Any] | None
    ranks: list[Any] | None
    prompt: dict[str, Any] | None
    answer: dict[str, Any] | None
    validation: dict[str, Any] | None
    usage: dict[str, Any] | None
    latency_ms: int | None
    created_at: datetime


class MessageIn(BaseModel):
    message: Message


class AskIn(MessageIn):
    mode: Mode = "advanced_rag"
    previous_run_id: int | None = None


class PantryIn(BaseModel):
    name: Name
    status: Literal["have", "dont_have"]


class PantryOut(BaseModel):
    id: int
    name: str
    status: Literal["have", "dont_have"]


class GuideIn(BaseModel):
    origin: Name
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


@app.get("/health")
def health(session: Db) -> dict[str, str]:
    try:
        session.execute(text("SELECT 1"))
    except OperationalError as error:
        log.error("Health check could not reach the database: %s", error)
        raise HTTPException(503, "The database is not reachable") from error
    return {"status": "ok"}


@app.post("/ask")
def ask_question(body: AskIn, session: Db) -> StreamingResponse:
    previous = None
    if body.previous_run_id is not None:
        previous = _get_run(session, body.previous_run_id)

    def stream() -> Iterator[str]:
        for event in ask(session, body.message, body.mode, previous):
            yield f"event: {event.event}\ndata: {json.dumps(event.data)}\n\n"

    return StreamingResponse(
        stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
    )


@app.post("/search")
def search_recipes(body: MessageIn, session: Db) -> SearchResult:
    return search(session, body.message)


def get_session_factory() -> Callable[[], Session]:
    return lambda: Session(engine)


@app.post("/compare")
def compare_modes(
    body: MessageIn, new_session: Annotated[Callable[[], Session], Depends(get_session_factory)]
) -> list[RunOut]:
    """One message in all four modes at once. A mode that fails has `usage.error`."""

    def run(mode: Mode) -> RunOut:
        with new_session() as session:
            *_, last = ask(session, body.message, mode)
            return RunOut.model_validate(_get_run(session, last.data["run_id"]))

    with ThreadPoolExecutor() as pool:
        return list(pool.map(run, get_args(Mode)))


@app.get("/runs/{run_id}")
def read_run(run_id: int, session: Db) -> RunOut:
    return RunOut.model_validate(_get_run(session, run_id))


def _get_run(session: Session, run_id: int) -> QueryRun:
    run = session.get(QueryRun, run_id)
    if run is None:
        raise HTTPException(404, "No run has that id")
    return run


@app.get("/pantry")
def list_pantry(session: Db) -> list[PantryOut]:
    rows = session.execute(
        select(PantryItem.id, Ingredient.canonical_name, PantryItem.status)
        .join(Ingredient, Ingredient.id == PantryItem.ingredient_id)
        .order_by(Ingredient.canonical_name)
    )
    return [PantryOut(id=id, name=name, status=status) for id, name, status in rows]


@app.put("/pantry")
def save_pantry_item(body: PantryIn, session: Db) -> PantryOut:
    ingredient = find_ingredient(session, body.name)
    if ingredient is None:
        raise HTTPException(404, f"“{body.name}” is not an ingredient Pantry knows")
    item = session.scalar(select(PantryItem).where(PantryItem.ingredient_id == ingredient.id))
    if item is None:
        item = PantryItem(ingredient_id=ingredient.id)
        session.add(item)
    item.status = body.status
    session.commit()
    return PantryOut(id=item.id, name=ingredient.canonical_name, status=body.status)


@app.delete("/pantry/{item_id}", status_code=204)
def remove_pantry_item(item_id: int, session: Db) -> Response:
    item = session.get(PantryItem, item_id)
    if item is None:
        raise HTTPException(404, "No pantry item has that id")
    session.delete(item)
    session.commit()
    return Response(status_code=204)


@app.post("/sources")
def add_source(body: RecipeFile | GuideIn, session: Db) -> dict[str, int]:
    """Load one recipe or guide. An origin that exists already is updated in place."""
    counts: Counter[str] = Counter()
    try:
        if isinstance(body, RecipeFile):
            load_recipe(session, body, counts)
        else:
            load_guide(session, body.origin, body.text, counts)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    source_id = session.scalars(select(Source.id).where(Source.origin == body.origin)).one()
    session.commit()
    return {"source_id": source_id}


@app.get("/sources/{source_id}/chunks")
def source_chunks(source_id: int, session: Db) -> list[ChunkOut]:
    if session.get(Source, source_id) is None:
        raise HTTPException(404, "No source has that id")
    chunks = session.scalars(
        select(Chunk).where(Chunk.source_id == source_id).order_by(Chunk.id)
    )
    return [ChunkOut.model_validate(chunk) for chunk in chunks]
