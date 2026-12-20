from typing import Any

from ingest.normalize import names_in, normalize_name


def measure(run: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
    """Raw results for one saved run. None means there was nothing to measure."""
    usage = run["usage"] or {}
    intent = run["filters"] or {}
    recipe = (run["answer"] or {}).get("recipe")
    checks = {check["name"]: check["passed"] for check in (run["validation"] or {}).get("checks", [])}
    attempts = (run["validation"] or {}).get("attempts", [])
    return {
        "error": usage.get("error"),
        "title": recipe["title"] if recipe else None,
        "label": (run["answer"] or {}).get("label"),
        "excluded_used": not checks["no_excluded"] if recipe else None,
        "coverage": coverage(recipe, intent.get("available", []), names) if recipe else None,
        "sources_resolve": checks["sources_resolve"] if recipe else None,
        "passed_before_repair": all(c["passed"] for c in attempts[0]) if attempts else None,
        "passed": run["validation"]["passed"] if attempts else None,
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "time_to_first_token_ms": usage.get("time_to_first_token_ms"),
        "total_ms": run["latency_ms"],
        "estimated_cost_usd": usage.get("estimated_cost_usd"),
    }


def coverage(recipe: dict[str, Any], available: list[str], names: dict[str, str]) -> float | None:
    """The share of the answer's required ingredients that the person has.

    Measured on the answer, not on a stored recipe, so that no_context can be compared too.
    """
    required = [line["name"] for line in recipe["ingredients"] if not line["optional"]]
    if not required:
        return None
    have = sum(
        any(names.get(found, found) in available for found in names_in(name, names))
        or normalize_name(name) in available
        for name in required
    )
    return have / len(required)
