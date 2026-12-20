from pgvector.sqlalchemy import VECTOR
from sqlalchemy import bindparam
from sqlalchemy.orm import Session

from ingest.embed import embed_query
from retrieval.query import QueryResult, run_query

SQL = """
SELECT id, recipe_id, text,
       1 - (embedding <=> :qvec) AS similarity
FROM chunks
WHERE recipe_id IS NOT NULL
ORDER BY embedding <=> :qvec
LIMIT :k;
"""


def search_by_meaning(session: Session, desired: str, k: int = 20) -> QueryResult:
    qvec = bindparam("qvec", embed_query(desired), type_=VECTOR(384))
    return run_query(session, SQL, [qvec, bindparam("k", k)])
