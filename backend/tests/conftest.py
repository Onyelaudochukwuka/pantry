import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app import app
from config import settings
from db import engine, get_session
from llm import client as llm_client
from llm.client import Reply
from scripts.seed_corpus import seed

CORPUS = Path(__file__).resolve().parents[2] / "corpus"
DEMO = (
    "I have chicken, ripe plantains, sesame seeds and spring onions. I want something "
    "protein-heavy and appetising. I don’t have honey, potatoes or mushrooms."
)
DEMO_INTENT = {
    "available": ["chicken", "plantain", "sesame seed", "spring onion"],
    "excluded": ["honey", "potato", "mushroom"],
    "dietary": [],
    "desired": "protein-heavy and appetising",
    "time_limit_minutes": None,
    "servings": None,
}


@pytest.fixture
def session() -> Iterator[Session]:
    """A session on the dev database. Even what it commits is rolled back."""
    with engine.connect() as connection:
        transaction = connection.begin()
        with Session(connection, join_transaction_mode="create_savepoint") as session:
            yield session
        transaction.rollback()


@pytest.fixture
def seeded(session: Session) -> Session:
    seed(session, CORPUS)
    return session


@pytest.fixture
def client(seeded: Session) -> Iterator[TestClient]:
    app.dependency_overrides[get_session] = lambda: seeded
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def no_real_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test may reach the provider, whatever is in .env."""
    monkeypatch.setattr(settings, "llm_api_key", "")


class FakeModel:
    """Answers each call with the next reply, and remembers what it was sent."""

    def __init__(self) -> None:
        self.replies: list[Any] = []
        self.prompts: list[list[dict[str, str]]] = []

    def will_say(self, *replies: Any) -> None:
        self.replies += replies

    def __call__(self, messages: list[dict[str, str]]) -> Iterator[str]:
        self.prompts.append(messages)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        middle = len(text) // 2
        yield text[:middle]
        yield text[middle:]
        return Reply(
            text=text, input_tokens=100, output_tokens=50, time_to_first_token_ms=5, ms=9
        )


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    fake = FakeModel()
    monkeypatch.setattr(llm_client, "stream_reply", fake)
    return fake


