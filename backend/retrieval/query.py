from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel
from sqlalchemy import BindParameter, text
from sqlalchemy.orm import Session


class QueryResult(BaseModel):
    """What one search query ran and returned, in the form the Inspector shows."""

    sql: str
    params: dict[str, Any]
    rows: list[dict[str, Any]]


def run_query(
    session: Session, sql: str, params: Sequence[BindParameter[Any]]
) -> QueryResult:
    rows = session.execute(text(sql).bindparams(*params)).mappings()
    return QueryResult(
        sql=sql.strip(),
        params={param.key: param.value for param in params},
        rows=[dict(row) for row in rows],
    )
