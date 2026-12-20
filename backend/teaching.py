"""Small endpoints that show how tokens and embeddings behave."""

from typing import Annotated

import numpy as np
from fastapi import APIRouter, Depends
from pydantic import BaseModel, StringConstraints
from sqlalchemy import select
from sqlalchemy.orm import Session

from config import settings
from db import get_session
from ingest.embed import embed_documents
from llm.tokenizer import get_tokenizer
from models import Chunk, Source

router = APIRouter()

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=5000)]


class TokenizeIn(BaseModel):
    text: Text


class TokenizeOut(BaseModel):
    model: str
    count: int
    ids: list[int]
    tokens: list[str]


class SimilarityIn(BaseModel):
    a: Text
    b: Text


class Point(BaseModel):
    chunk_id: int
    title: str
    section: str | None
    kind: str
    x: float
    y: float


@router.post("/tokenize")
def tokenize(body: TokenizeIn) -> TokenizeOut:
    tokenizer = get_tokenizer()
    ids = tokenizer(body.text, verbose=False)["input_ids"]
    return TokenizeOut(
        model=settings.embed_model,
        count=len(ids),
        ids=ids,
        tokens=tokenizer.convert_ids_to_tokens(ids),
    )


@router.post("/similarity")
def similarity(body: SimilarityIn) -> dict[str, float]:
    a, b = np.array(embed_documents([body.a, body.b]))
    return {"similarity": float(a @ b)}


@router.get("/embeddings/projection")
def projection(session: Annotated[Session, Depends(get_session)]) -> list[Point]:
    """Every chunk on the two directions that spread them most (PCA)."""
    rows = session.execute(
        select(Chunk.id, Source.title, Chunk.section, Source.source_type, Chunk.embedding)
        .join(Source, Source.id == Chunk.source_id)
        .order_by(Chunk.id)
    ).all()
    if len(rows) < 2:
        return []
    vectors = np.array([np.asarray(row.embedding) for row in rows], dtype=float)
    centred = vectors - vectors.mean(axis=0)
    _, _, directions = np.linalg.svd(centred, full_matrices=False)
    return [
        Point(
            chunk_id=row.id,
            title=row.title,
            section=row.section,
            kind=row.source_type,
            x=float(x),
            y=float(y),
        )
        for row, (x, y) in zip(rows, centred @ directions[:2].T, strict=True)
    ]
