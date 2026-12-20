import json
from pathlib import Path

import pytest
from conftest import FakeModel

from evaluation.metrics import coverage, measure
from ingest.parse import read_recipe
from scripts import collect_recipes
from scripts.collect_recipes import Config, allowed_site, collect, page_text

CONFIG = Config(queries=[], allowed_sites={"example.com": "CC BY 4.0", "other.org": None})
FOUND = {
    "title": "Test stew",
    "servings": 2,
    "duration_minutes": None,
    "cuisine": None,
    "description": None,
    "ingredients": [
        {"name": "yam", "quantity": 1, "unit": "kg", "optional": False},
        {"name": "salt", "quantity": None, "unit": None, "optional": True},
    ],
    "steps": ["Boil.", "Serve."],
}


@pytest.fixture(autouse=True)
def no_web(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(collect_recipes, "fetch_text", lambda url, config: "page text")


def test_collected_recipe_waits_for_review(tmp_path: Path, model: FakeModel) -> None:
    model.will_say(FOUND, FOUND)
    urls = ["https://www.example.com/stew", "https://other.org/stew"]
    first, second = collect(urls, CONFIG, tmp_path)
    recipe = read_recipe(first)
    assert (recipe.origin, recipe.license) == (urls[0], "CC BY 4.0")
    assert read_recipe(second).license == "unknown"


@pytest.mark.parametrize(
    "reply",
    [
        {"title": None},
        "no json",
        [],
        FOUND | {"steps": ["Only one."]},
        FOUND | {"ingredients": FOUND["ingredients"][:1]},
        FOUND | {"ingredients": [{"name": "yam", "unit": "glug"}, {"name": "salt"}]},
    ],
)
def test_bad_extractions_are_skipped(tmp_path: Path, model: FakeModel, reply: object) -> None:
    model.will_say(reply)
    assert collect(["https://example.com/x"], CONFIG, tmp_path) == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("https://example.com/a", True),
        ("https://www.example.com/a", True),
        ("https://example.com.evil.net/a", False),
        ("https://notexample.com/a", False),
        ("file:///etc/passwd", False),
        ("ftp://example.com/a", False),
    ],
)
def test_only_allowed_sites_are_fetched(url: str, allowed: bool) -> None:
    assert (allowed_site(url, CONFIG) is not None) == allowed


def test_page_text_drops_scripts() -> None:
    html = "<style>p{}</style><p>Boil <b>yam</b></p><script>alert(1)</script><p>Serve</p>"
    assert page_text(html) == "Boil\nyam\nServe"


def test_cases_file() -> None:
    path = Path(__file__).resolve().parents[1] / "evaluation" / "cases.json"
    cases = json.loads(path.read_text())
    assert 15 <= len(cases) <= 20
    assert len({case["id"] for case in cases}) == len(cases)
    kinds = {"exact", "meaning", "exclusion", "substitution", "no_match"}
    assert {case["kind"] for case in cases} == kinds


def test_metrics() -> None:
    names = {"chicken": "chicken", "scallion": "spring onion"}
    lines = [
        {"name": "chicken thighs", "optional": False},
        {"name": "scallions", "optional": False},
        {"name": "turkey", "optional": False},
        {"name": "honey", "optional": False},
        {"name": "salt", "optional": True},
    ]
    recipe = {"title": "T", "ingredients": lines}
    assert coverage(recipe, ["chicken", "spring onion", "turkey"], names) == 0.75
    assert coverage({"ingredients": lines[-1:]}, [], names) is None

    ok = {"name": "no_excluded", "passed": True}
    bad = {"name": "sources_resolve", "passed": False}
    run = {
        "usage": {"input_tokens": 10},
        "filters": {"available": ["chicken"]},
        "answer": {"recipe": recipe, "label": "exact"},
        "validation": {"passed": False, "checks": [ok, bad], "attempts": [[ok, bad]]},
        "latency_ms": 5,
    }
    result = measure(run, names)
    assert (result["excluded_used"], result["sources_resolve"]) == (False, False)
    assert result["passed_before_repair"] is False

    empty = dict.fromkeys(run) | {"usage": {"error": "Down."}, "latency_ms": 1}
    assert measure(empty, names)["error"] == "Down."
    assert measure(empty, names)["excluded_used"] is None
