"""Print a saved run, with no model call: uv run python -m scripts.replay 17"""

import sys

from sqlalchemy.orm import Session

from db import engine
from models import QueryRun


def describe(run: QueryRun) -> str:
    intent, usage = run.filters or {}, run.usage or {}
    recipe = (run.answer or {}).get("recipe")
    lines = [f"Run {run.id}, {run.mode}, {run.latency_ms} ms", f"Message: {run.request}"]
    lines += [f"{name}: {', '.join(intent.get(name) or ['none'])}" for name in ("available", "excluded")]
    lines += [
        f"  {item['score']:.3f}  {item['have']}/{item['required']}  {item['label']:<8} {item['title']}"
        for item in (run.ranks or [])[:5]
    ]
    if recipe:
        lines += [recipe["title"], *(f"  {n}. {step}" for n, step in enumerate(recipe["steps"], 1))]
    lines += [
        f"{'pass' if check['passed'] else 'FAIL'}  {check['message']}"
        for check in (run.validation or {}).get("checks", [])
    ]
    if usage.get("error"):
        lines.append(f"Stopped at {usage['stage']}: {usage['error']}")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1].isdigit():
        sys.exit(__doc__)
    with Session(engine) as session:
        saved = session.get(QueryRun, int(sys.argv[1]))
        sys.exit("No run has that id") if saved is None else print(describe(saved))
