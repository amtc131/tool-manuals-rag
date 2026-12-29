"""A Settings variant that ignores the developer's .env file.

Passing `_env_file=None` to the constructor works at runtime but is not in
the signature pydantic generates, so a type checker rejects it. Declaring
env_file=None on a subclass says the same thing in a way mypy understands,
and puts the reason in one place instead of at every call site.
"""

from pydantic_settings import SettingsConfigDict

from tool_manuals_rag.config import Settings


class IsolatedSettings(Settings):
    """Reads real environment variables, never a .env file."""

    model_config = SettingsConfigDict(env_file=None, extra="ignore")
