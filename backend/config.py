from pathlib import Path
from typing import Any

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).parent.parent / ".env", extra="ignore"
    )

    database_url: str
    embed_model: str = "BAAI/bge-small-en-v1.5"
    # bge models expect this before a search query, and never before a stored chunk.
    embed_query_prefix: str = "Represent this sentence for searching relevant passages: "

    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: str = ""
    # Provider-specific request fields as JSON, such as a switch for thinking mode.
    llm_extra_body: dict[str, Any] = {}
    llm_context_tokens: int = 1_000_000
    # US dollars per million tokens, for the cost estimate. Unset means unknown.
    llm_price_input: float | None = None
    llm_price_output: float | None = None

    search_api_key: str = ""

    weight_relevance: float = 0.5
    weight_coverage: float = 0.4
    weight_preference: float = 0.1


settings = Settings()
