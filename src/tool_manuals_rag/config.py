"""Application configuration, loaded from environment variables and .env."""

from functools import lru_cache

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

    # Secret. Stays empty in tests; nothing in stage 1 uses it yet.
    openai_api_key: str | None = None


@lru_cache
def get_settings() -> Settings:
    """Return the single Settings instance used by the application.

    Cached so the .env file is parsed once per process. Tests call
    get_settings.cache_clear() when they need a fresh read.
    """
    return Settings()
