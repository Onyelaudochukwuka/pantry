from collections.abc import Iterable
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ingest.embed import embed_query
from models import Chunk


def search_guides(session: Session, missing: Iterable[str], k: int = 2) -> list[dict[str, Any]]:
    """The guide chunks closest to "substitute for X", best first, over all of `missing`."""
    best: dict[int, dict[str, Any]] = {}
    for name in missing:
        distance = Chunk.embedding.cosine_distance(embed_query(f"substitute for {name}"))
        rows = session.execute(
            select(Chunk.id, Chunk.source_id, Chunk.section, Chunk.text, distance)
            .where(Chunk.recipe_id.is_(None))
            .order_by(distance)
            .limit(k)
        )
        for chunk_id, source_id, section, text, gap in rows:
            similarity = 1 - gap
            if chunk_id not in best or similarity > best[chunk_id]["similarity"]:
                best[chunk_id] = {
                    "id": chunk_id,
                    "source_id": source_id,
                    "section": section,
                    "text": text,
                    "similarity": similarity,
                    "searched_for": name,
                }
    return sorted(best.values(), key=lambda row: -row["similarity"])[:k]
