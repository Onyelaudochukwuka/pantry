from sqlalchemy import ARRAY, BigInteger, bindparam
from sqlalchemy.orm import Session

from retrieval.query import QueryResult, run_query

SQL = """
SELECT r.id,
       count(*) FILTER (WHERE NOT ri.optional) AS required,
       count(*) FILTER (WHERE NOT ri.optional
                        AND ri.ingredient_id = ANY(:have)) AS have,
       array_agg(i.canonical_name) FILTER (
         WHERE NOT ri.optional
           AND NOT (ri.ingredient_id = ANY(:have))) AS missing
FROM recipes r
JOIN recipe_ingredients ri ON ri.recipe_id = r.id
JOIN ingredients i ON i.id = ri.ingredient_id
WHERE r.id = ANY(:recipe_ids)
GROUP BY r.id;
"""


def ingredient_coverage(
    session: Session, have: list[int], recipe_ids: list[int]
) -> QueryResult:
    ids = ARRAY(BigInteger)
    return run_query(
        session,
        SQL,
        [bindparam("have", have, type_=ids), bindparam("recipe_ids", recipe_ids, type_=ids)],
    )
