import re
from collections.abc import Iterable

from sqlalchemy import bindparam
from sqlalchemy.orm import Session

from retrieval.query import QueryResult, run_query

SQL = """
SELECT id, recipe_id, text,
       ts_rank(tsv, websearch_to_tsquery('english', :q)) AS rank
FROM chunks
WHERE recipe_id IS NOT NULL
  AND tsv @@ websearch_to_tsquery('english', :q)
ORDER BY rank DESC
LIMIT :k;
"""


def keyword_query(available: Iterable[str], desired: str) -> str:
    """Join the terms with OR, so one missing word does not empty the result."""
    names = [f'"{name}"' for name in available]
    words = [word for word in re.findall(r"\w+", desired.lower()) if word != "or"]
    return " or ".join(dict.fromkeys([*names, *words]))


def search_by_keyword(
    session: Session, available: Iterable[str], desired: str, k: int = 20
) -> QueryResult:
    q = keyword_query(available, desired)
    return run_query(session, SQL, [bindparam("q", q), bindparam("k", k)])
