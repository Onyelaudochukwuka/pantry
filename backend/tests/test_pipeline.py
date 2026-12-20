import json
from typing import Any

import pytest
from conftest import DEMO, DEMO_INTENT, FakeModel
from fastapi.testclient import TestClient
from sqlalchemy import Connection
from sqlalchemy.orm import Session

from app import app, get_session_factory
from config import settings
from ingest.normalize import known_names
from llm.client import LLMError
from models import QueryRun
from rag.intent import Intent, PantryEntry, resolve
from scripts.replay import describe

STAGES = ["pantry", "intent", "search", "rank", "prompt", "generate", "validate"]


def line(name: str, quantity: float | None = None, optional: bool = False) -> dict[str, Any]:
    return {"name": name, "quantity": quantity, "unit": None, "optional": optional}


GOOD = {
    "title": "Sesame chicken with roasted plantain",
    "servings": 2,
    "based_on": "S1",
    "ingredients": [line(n) for n in ("chicken", "plantain", "sesame seed", "spring onion")],
    "missing_ingredients": [],
    "substitutions": [],
    "steps": ["Roast the chicken in sesame seed with the plantain.", "Add the spring onion."],
    "source_ids": ["S1"],
    "adaptation_notes": "",
}
BAD = GOOD | {"steps": [*GOOD["steps"], "Drizzle with honey."]}
# A stored recipe needs honey, and the person has it.
HONEY_INTENT = DEMO_INTENT | {
    "available": [*DEMO_INTENT["available"], "honey"],
    "excluded": [],
    "desired": "sticky honey glazed chicken",
}
HONEY = GOOD | {
    "title": "Honey sesame chicken with plantain",
    "ingredients": [*GOOD["ingredients"], line("honey", 2)],
    "steps": [*GOOD["steps"], "Glaze with the honey."],
}
NO_CONTEXT = GOOD | {"based_on": None, "source_ids": []}


def send(client: TestClient, **body: Any) -> list[tuple[str, dict[str, Any]]]:
    response = client.post("/ask", json=body)
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    events = []
    for block in response.text.strip().split("\n\n"):
        name, data = block.split("\n")
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def stages(events: list[tuple[str, dict[str, Any]]]) -> list[str]:
    return [data["stage"] for name, data in events if name == "stage"]


def test_demo_message_end_to_end(client: TestClient, model: FakeModel) -> None:
    model.will_say(DEMO_INTENT, GOOD)
    events = send(client, message=DEMO)
    assert stages(events) == STAGES
    tokens = "".join(data["text"] for name, data in events if name == "token")
    assert json.loads(tokens) == GOOD

    name, done = events[-1]
    assert name == "done"
    assert done["validation"]["passed"]
    assert len(done["validation"]["checks"]) == 6
    assert done["answer"]["recipe"]["title"] == GOOD["title"]
    assert done["answer"]["label"] == "exact"
    assert done["usage"]["input_tokens"] == 200

    prompt = model.prompts[1][1]["content"]
    assert [f'id="S{n}"' in prompt for n in (1, 2, 3)] == [True] * 3
    assert "Sesame chicken with roasted plantain" in prompt

    run = client.get(f"/runs/{done['run_id']}").json()
    assert (run["mode"], run["request"]) == ("advanced_rag", DEMO)
    assert run["answer"] == done["answer"]
    by_stage = {data["stage"]: data["data"] for kind, data in events if kind == "stage"}
    assert run["filters"] == by_stage["intent"]
    assert run["candidates"] == by_stage["search"]
    assert run["ranks"] == by_stage["rank"]
    assert run["prompt"] == by_stage["prompt"]
    assert GOOD["title"] in describe(QueryRun(**{k: v for k, v in run.items() if k != "created_at"}))


def test_failed_check_is_repaired_once(client: TestClient, model: FakeModel) -> None:
    model.will_say(DEMO_INTENT, BAD, GOOD)
    events = send(client, message=DEMO)
    assert stages(events)[-4:] == ["generate", "validate"] * 2
    done = events[-1][1]
    assert done["validation"]["passed"]
    assert len(done["validation"]["attempts"]) == len(done["answer"]["attempts"]) == 2
    assert "honey is excluded" in model.prompts[-1][-1]["content"]


def test_second_failure_is_returned_with_its_checks(client: TestClient, model: FakeModel) -> None:
    model.will_say(DEMO_INTENT, "not json", BAD)
    done = send(client, message=DEMO)[-1][1]
    assert not done["validation"]["passed"]
    assert done["answer"]["recipe"]["title"] == GOOD["title"]
    assert [c["name"] for c in done["validation"]["checks"] if not c["passed"]] == ["no_excluded"]


def test_unreadable_intent_falls_back_to_code(client: TestClient, model: FakeModel) -> None:
    model.will_say("??", "??", GOOD)
    events = send(client, message=DEMO)
    intent = next(data["data"] for _, data in events if data.get("stage") == "intent")
    assert intent["read_by"] == "code"
    assert intent["excluded"] == ["honey", "potato", "mushroom"]
    assert events[-1][0] == "done"


def test_model_failure_is_reported_and_saved(client: TestClient, model: FakeModel) -> None:
    model.will_say(DEMO_INTENT, LLMError("The model provider could not be reached."))
    name, data = send(client, message=DEMO)[-1]
    assert (name, data["stage"]) == ("error", "generate")
    assert "could not be reached" in data["message"]
    run = client.get(f"/runs/{data['run_id']}").json()
    assert run["ranks"] and run["answer"] is None


def test_missing_key_says_so(client: TestClient) -> None:
    name, data = send(client, message=DEMO)[-1]
    assert name == "error"
    assert "LLM_API_KEY is not set" in data["message"]


def test_unexpected_failure_hides_details(
    client: TestClient, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object) -> None:
        raise RuntimeError("secret detail")

    monkeypatch.setattr("rag.pipeline.search_three_ways", broken)
    model.will_say(DEMO_INTENT)
    name, data = send(client, message=DEMO)[-1]
    assert (name, data["stage"]) == ("error", "search")
    assert "secret" not in data["message"]


def test_dietary_rule_gets_a_plain_warning(client: TestClient, model: FakeModel) -> None:
    model.will_say(DEMO_INTENT | {"dietary": ["nut allergy"]}, GOOD)
    done = send(client, message=DEMO)[-1][1]
    assert "cannot check this dietary rule yet: nut allergy" in done["validation"]["notices"][0]


@pytest.mark.parametrize(
    ("mode", "expected", "count"),
    [
        ("no_context", ["pantry", "intent", "prompt", "generate", "validate"], 0),
        ("full_context", ["pantry", "intent", "prompt", "generate", "validate"], 36),
        ("vanilla_rag", ["pantry", "intent", "search", "prompt", "generate", "validate"], 6),
    ],
)
def test_simpler_modes_skip_stages(
    client: TestClient, model: FakeModel, mode: str, expected: list[str], count: int
) -> None:
    model.will_say(DEMO_INTENT, GOOD if count else NO_CONTEXT, GOOD)
    events = send(client, message=DEMO, mode=mode)
    assert stages(events)[: len(expected)] == expected
    assert events[-1][0] == "done"
    prompt = next(data["data"] for _, data in events if data.get("stage") == "prompt")
    assert len(prompt["sources"]) == count


def test_full_context_refuses_instead_of_cutting(
    client: TestClient, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "llm_context_tokens", 6000)
    model.will_say(DEMO_INTENT)
    name, data = send(client, message=DEMO, mode="full_context")[-1]
    assert (name, data["stage"]) == ("error", "prompt")
    assert "does not fit" in data["message"]


def test_compare_returns_four_runs(
    client: TestClient, seeded: Session, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    class OneAtATime:
        def __enter__(self) -> "OneAtATime":
            return self

        def __exit__(self, *_: object) -> None: ...

        map = staticmethod(map)

    connection = seeded.connection()
    assert isinstance(connection, Connection)
    monkeypatch.setattr("app.ThreadPoolExecutor", OneAtATime)
    app.dependency_overrides[get_session_factory] = lambda: lambda: Session(
        connection, join_transaction_mode="create_savepoint"
    )
    # S1 is another recipe in the middle two modes, so each of them also uses its repair.
    model.will_say(DEMO_INTENT, NO_CONTEXT, DEMO_INTENT, GOOD, GOOD, DEMO_INTENT, GOOD, GOOD)
    model.will_say(DEMO_INTENT, LLMError("Down."))
    runs = client.post("/compare", json={"message": DEMO}).json()
    assert [run["mode"] for run in runs] == [
        "no_context",
        "full_context",
        "vanilla_rag",
        "advanced_rag",
    ]
    assert all(run["usage"]["input_tokens"] for run in runs)
    assert runs[3]["usage"]["error"] == "Down."


def test_pantry_routes(client: TestClient) -> None:
    saved = client.put("/pantry", json={"name": "Scallions", "status": "have"}).json()
    assert saved["name"] == "spring onion"
    changed = client.put("/pantry", json={"name": "spring onion", "status": "dont_have"}).json()
    assert (changed["id"], changed["status"]) == (saved["id"], "dont_have")
    assert changed in client.get("/pantry").json()
    assert client.put("/pantry", json={"name": "unobtainium", "status": "have"}).status_code == 404
    assert client.put("/pantry", json={"name": "honey", "status": "maybe"}).status_code == 422
    assert client.delete(f"/pantry/{saved['id']}").status_code == 204
    assert client.delete(f"/pantry/{saved['id']}").status_code == 404


def test_question_without_ingredients_uses_the_pantry(
    client: TestClient, model: FakeModel
) -> None:
    for name in DEMO_INTENT["available"]:
        client.put("/pantry", json={"name": name, "status": "have"})
    client.put("/pantry", json={"name": "honey", "status": "dont_have"})
    model.will_say(Intent(desired="something filling").model_dump(), GOOD)
    events = send(client, message="Something filling please")
    intent = next(data["data"] for _, data in events if data.get("stage") == "intent")
    assert set(DEMO_INTENT["available"]) <= set(intent["available"])
    assert "honey" in intent["excluded"]
    assert intent["mentioned"] == {"available": [], "excluded": []}
    assert events[-1][1]["answer"]["label"] == "exact"


def test_message_wins_over_the_pantry(seeded: Session) -> None:
    pantry = [PantryEntry(name="honey", status="have"), PantryEntry(name="egg", status="dont_have")]
    intent = Intent(available=["Eggs", "Turkey"], excluded=["honey"])
    resolved = resolve(intent, known_names(seeded), pantry)
    assert (resolved.available, resolved.excluded) == (["egg", "turkey"], ["honey"])
    assert resolved.unknown == ["turkey"]


def test_follow_up_keeps_the_recipe_and_swaps_honey(
    client: TestClient, model: FakeModel
) -> None:
    model.will_say(HONEY_INTENT, HONEY)
    first = send(client, message="I have honey, chicken... something sticky")[-1][1]
    assert first["answer"]["label"] == "exact"
    title = "Honey sesame chicken with plantain"
    assert client.get(f"/runs/{first['run_id']}").json()["ranks"][0]["title"] == title

    swapped = GOOD | {
        "ingredients": [*GOOD["ingredients"], line("maple syrup", 2)],
        "steps": [*GOOD["steps"], "Glaze with the maple syrup."],
        "substitutions": [{"replace": "honey", "with": "maple syrup", "source": "S4"}],
        "source_ids": ["S1", "S4"],
    }
    model.will_say(Intent(excluded=["honey"], desired="make this").model_dump(), swapped)
    events = send(
        client,
        message="I don’t have honey. Can I still make this?",
        previous_run_id=first["run_id"],
    )
    done = events[-1][1]
    assert done["validation"]["passed"], done["validation"]
    assert done["answer"]["label"] == "adapted"
    assert "This recipe is adapted and untested." in done["validation"]["notices"]

    run = client.get(f"/runs/{done['run_id']}").json()
    assert [(r["title"], r["missing"]) for r in run["ranks"]] == [(title, ["honey"])]
    sources = {source["id"]: source for source in run["prompt"]["sources"]}
    assert (sources["S1"]["kind"], sources["S1"]["title"]) == ("recipe", title)
    assert sources["S4"]["kind"] == "guide"
    assert "maple syrup" in sources["S4"]["text"]
    assert run["filters"]["available"] == DEMO_INTENT["available"]
    assert "The recipe you gave before" in model.prompts[-1][1]["content"]


def test_follow_up_on_a_recipe_without_a_source(client: TestClient, model: FakeModel) -> None:
    model.will_say(HONEY_INTENT, HONEY | {"based_on": None, "source_ids": []})
    first = send(client, message="sticky", mode="no_context")[-1][1]
    model.will_say(Intent(excluded=["honey"]).model_dump(), GOOD | {"missing_ingredients": ["honey"]})
    done = send(client, message="No honey", previous_run_id=first["run_id"])[-1][1]
    assert done["validation"]["passed"], done["validation"]
    assert done["answer"]["label"] == "adapted"


def test_follow_up_to_an_unknown_run_is_404(client: TestClient) -> None:
    assert client.post("/ask", json={"message": "x", "previous_run_id": 0}).status_code == 404
    assert client.get("/runs/0").status_code == 404


def test_teaching_endpoints(client: TestClient) -> None:
    tokens = client.post("/tokenize", json={"text": "Ripe plantains"}).json()
    assert tokens["count"] == len(tokens["ids"]) == len(tokens["tokens"])
    assert (tokens["tokens"][0], tokens["tokens"][-1]) == ("[CLS]", "[SEP]")

    def similarity(a: str, b: str) -> float:
        return client.post("/similarity", json={"a": a, "b": b}).json()["similarity"]

    assert similarity("honey", "honey") == pytest.approx(1, abs=1e-4)
    assert similarity("honey", "maple syrup") > similarity("honey", "a bus timetable")

    points = client.get("/embeddings/projection").json()
    assert len(points) == 36
    assert {point["kind"] for point in points} == {"recipe", "reference"}


def test_add_source(client: TestClient) -> None:
    recipe = {
        "title": "New",
        "origin": "test://new",
        "ingredients": [{"name": "honey"}, {"name": "egg"}],
        "steps": ["Mix.", "Serve."],
    }
    first = client.post("/sources", json=recipe).json()
    assert client.post("/sources", json=recipe).json() == first
    guide = client.post("/sources", json={"origin": "test://g", "text": "# Guide\n\nStir."})
    [chunk] = client.get(f"/sources/{guide.json()['source_id']}/chunks").json()
    assert chunk["recipe_id"] is None
    twice = recipe | {"origin": "test://2", "ingredients": [{"name": "egg"}, {"name": "eggs"}]}
    assert client.post("/sources", json=twice).status_code == 422
