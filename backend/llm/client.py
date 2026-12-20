import logging
import time
from collections.abc import Generator
from functools import lru_cache

from openai import APIStatusError, OpenAI, OpenAIError
from pydantic import BaseModel

from config import settings

log = logging.getLogger("uvicorn.error")

MAX_OUTPUT_TOKENS = 4000

Message = dict[str, str]


class LLMError(Exception):
    """The model could not be called. The message is safe to show to the user."""


class Reply(BaseModel):
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    time_to_first_token_ms: int | None = None
    ms: int


@lru_cache
def get_client() -> OpenAI:
    return OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=90,
        max_retries=1,
    )


def stream_reply(messages: list[Message]) -> Generator[str, None, Reply]:
    """Yield the reply piece by piece, and return the whole of it with its usage."""
    for name in ("llm_base_url", "llm_model", "llm_api_key"):
        if not getattr(settings, name):
            raise LLMError(f"{name.upper()} is not set. Add it to .env and restart.")

    started = time.perf_counter()
    first: int | None = None
    pieces: list[str] = []
    usage = None
    try:
        stream = get_client().chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            response_format={"type": "json_object"},
            max_tokens=MAX_OUTPUT_TOKENS,
            stream=True,
            stream_options={"include_usage": True},
            extra_body=settings.llm_extra_body,
        )
        for chunk in stream:
            usage = chunk.usage or usage
            piece = chunk.choices[0].delta.content if chunk.choices else None
            if piece:
                first = first or _ms_since(started)
                pieces.append(piece)
                yield piece
    except APIStatusError as error:
        log.error("The model provider refused the request: %s", error)
        raise LLMError(f"The model provider returned error {error.status_code}.") from error
    except OpenAIError as error:
        log.error("The model call failed: %s", error)
        raise LLMError("The model provider could not be reached.") from error
    return Reply(
        text="".join(pieces),
        input_tokens=usage.prompt_tokens if usage else None,
        output_tokens=usage.completion_tokens if usage else None,
        time_to_first_token_ms=first,
        ms=_ms_since(started),
    )


def complete(messages: list[Message]) -> Reply:
    """The whole reply at once."""
    stream = stream_reply(messages)
    while True:
        try:
            next(stream)
        except StopIteration as done:
            return done.value


def _ms_since(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def json_part(text: str) -> str:
    """Drop the code fence that some providers put around JSON."""
    return text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
