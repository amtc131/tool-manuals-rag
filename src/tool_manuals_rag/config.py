"""Application configuration, loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed, validated settings for the whole application.

    Values are read, in order of precedence, from: real environment
    variables, then the .env file, then the defaults declared here.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "tool-manuals-rag"
    app_version: str = "0.1.0"
    environment: str = "local"
    log_level: str = "INFO"

    # Secret. Stays empty in tests; the fake model needs no credential.
    openai_api_key: str | None = None

    # Chat model call budget. Named llm_* rather than model_* because
    # pydantic reserves the "model_" prefix for its own attributes.
    # Per attempt.
    llm_timeout_seconds: float = Field(default=20.0, gt=0)
    # For the whole exchange, retries and backoff included. This is the
    # number that bounds how long a client waits.
    llm_total_timeout_seconds: float = Field(default=45.0, gt=0)
    llm_max_attempts: int = Field(default=3, ge=1, le=5)
    llm_retry_backoff_seconds: float = Field(default=0.5, ge=0)

    # Where manuals are read from and where the index is written.
    manuals_dir: Path = Path("data/manuals")
    index_dir: Path = Path("data/index")

    # Chunking. Characters, not tokens: the splitter counts characters, and
    # a character budget is what keeps a chunk citable as one page or
    # section rather than a whole manual.
    chunk_size: int = Field(default=900, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)

    # Length of every embedding vector. Must match the embedding model;
    # the index manifest records both and refuses a mismatch.
    embedding_dimensions: int = Field(default=256, gt=0)

    # Which embedding model to use. The index lives in a subdirectory named
    # after it, so the fake and the real one never share a directory and
    # switching back does not mean re-ingesting.
    embedding_backend: Literal["fake", "openai"] = "fake"

    # Retrieval. min_score is a cosine floor and has to be tuned per
    # embedding model: the two backends do not put relevant matches in the
    # same range, which is another reason their indexes are kept apart.
    retrieval_limit: int = Field(default=4, gt=0, le=20)
    retrieval_min_score: float = Field(default=0.15, ge=-1.0, le=1.0)

    # Only used when embedding_backend is "openai".
    #
    # There is no default chat model on purpose. Model names change, the
    # pricing aggregators disagree about which ones currently exist, and a
    # wrong one is a 404 at the worst moment. Set it explicitly, after
    # checking which models the key can reach:
    #     python -m tool_manuals_rag.cli models
    openai_chat_model: str | None = None
    openai_embedding_model: str = "text-embedding-3-small"

    # Hard cap on the request body, enforced before FastAPI parses it.
    # A field's max_length only applies once the body is already in memory.
    max_request_body_bytes: int = Field(default=64 * 1024, gt=0)


@lru_cache
def get_settings() -> Settings:
    """Return the single Settings instance used by the application.

    Cached so the .env file is parsed once per process. Tests call
    get_settings.cache_clear() when they need a fresh read.
    """
    return Settings()
