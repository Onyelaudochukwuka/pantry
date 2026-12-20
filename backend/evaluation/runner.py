"""Run every case in every mode: uv run python -m evaluation.runner [case id ...]

Writes the raw results to evaluation/results/<time>.json. Every run is also in query_runs.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any, get_args

from sqlalchemy import inspect
from sqlalchemy.orm import Session

from config import settings
from db import engine
from evaluation.metrics import measure
from ingest.embed import get_model
from ingest.normalize import known_names
from models import QueryRun
from rag.pipeline import Mode, ask

HERE = Path(__file__).parent
AT_ONCE = 4


def run_case(case: dict[str, str], mode: Mode) -> dict[str, Any]:
    with Session(engine) as session:
        *_, last = ask(session, case["message"], mode)
        run = session.get_one(QueryRun, last.data["run_id"])
        values = {column.key: getattr(run, column.key) for column in inspect(QueryRun).columns}
        result = {"case": case["id"], "kind": case["kind"], "mode": mode, "run_id": run.id}
        return result | measure(values, known_names(session))


def summarise(results: list[dict[str, Any]]) -> str:
    rows = [f"{'mode':<14}{'runs':>5}{'errors':>8}{'excluded used':>15}{'passed first':>14}{'passed':>8}"]
    for mode in get_args(Mode):
        mine = [item for item in results if item["mode"] == mode]
        counts = [
            sum(bool(item[key]) for item in mine)
            for key in ("error", "excluded_used", "passed_before_repair", "passed")
        ]
        widths = (8, 15, 14, 8)
        rows.append(f"{mode:<14}{len(mine):>5}" + "".join(f"{n:>{w}}" for n, w in zip(counts, widths)))
    return "\n".join(rows)


def main() -> None:
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    if wanted := set(sys.argv[1:]):
        cases = [case for case in cases if case["id"] in wanted]
    if not cases:
        sys.exit("No case has that id.")
    if not settings.llm_api_key:
        sys.exit("LLM_API_KEY is not set. Add it to .env.")
    get_model()  # Load it once, before the threads need it.
    with ThreadPoolExecutor(AT_ONCE) as pool:
        jobs = [pool.submit(run_case, case, mode) for case, mode in product(cases, get_args(Mode))]
        results = [job.result() for job in jobs]
    path = HERE / "results" / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    path.parent.mkdir(exist_ok=True)
    report = {"model": settings.llm_model, "embed_model": settings.embed_model, "results": results}
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(summarise(results))
    print(f"Wrote {len(results)} results to {path}")


if __name__ == "__main__":
    main()
