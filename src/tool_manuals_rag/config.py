"""Application configuration, loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Final, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


#: How hard a reasoning model is asked to think. Spelled out here rather
#: than imported from the OpenAI SDK, which this module must not load: the
#: fake path has to work with no SDK installed at all. pydantic validates
#: the value, so a typo in the environment fails at startup instead of
#: being rejected by the API one call later.
ReasoningEffort = Literal[
    "none", "minimal", "low", "medium", "high", "xhigh", "max"
]

#: Relevance floor per embedding backend, each chosen by measurement on the
#: ten tuning questions and never on the six held-out ones.
#:
#: openai (text-embedding-3-small@256): the scores of answer-bearing chunks
#: and of unanswerable questions overlap by 0.0485, so no floor separates
#: them. The only gap that helps is (0.3512, 0.3704], between the highest
#: unanswerable question and the lowest chunk that holds an answer; 0.36 is
#: its midpoint. The margin either side is about 0.01, which is thin: a new
#: manual can move it.
#:
#: fake (hashing bag-of-words): no floor separates anything, because the
#: score measures word overlap rather than relevance. 0.15 is kept because
#: it costs nothing and drops the obviously unrelated.
DEFAULT_MIN_SCORE: Final[dict[str, float]] = {
    "fake": 0.15,
    "openai": 0.36,
}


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
    #: Hard cap on what one answer can cost. On a model that reasons, this
    #: budget covers the reasoning tokens too, so a cap set for two or
    #: three sentences can be spent entirely on reasoning and return
    #: nothing; that is reported as a truncated answer, not a wrong one.
    llm_max_output_tokens: int = Field(default=600, gt=0, le=4000)
    #: How hard the model is asked to think, when it is a model that can be
    #: told. None leaves the parameter out of the request, which is what a
    #: model without the setting needs. The answers wanted here are two or
    #: three sentences quoted from excerpts already selected by retrieval,
    #: which is not work that reasoning improves, and every reasoning token
    #: is billed as output.
    llm_reasoning_effort: ReasoningEffort | None = None
    #: Sampling temperature. 0 asks for the least random answer the model
    #: will give, which is what an evaluation needs: without it the same
    #: prompt scores differently from one run to the next, and a measured
    #: difference cannot be told apart from noise. None leaves the field out
    #: of the request, for a model that rejects it.
    llm_temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)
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

    # Retrieval. The floor is a cosine score and is tuned per embedding
    # model: the two backends do not put relevant matches in the same
    # range, which is the same reason their indexes are kept apart.
    # Left unset it resolves to DEFAULT_MIN_SCORE for the backend in use;
    # set RETRIEVAL_MIN_SCORE to override it for both.
    retrieval_limit: int = Field(default=4, gt=0, le=20)
    retrieval_min_score: float | None = Field(default=None, ge=-1.0, le=1.0)

    @property
    def min_score(self) -> float:
        """The relevance floor actually in force."""
        if self.retrieval_min_score is not None:
            return self.retrieval_min_score
        return DEFAULT_MIN_SCORE[self.embedding_backend]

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
