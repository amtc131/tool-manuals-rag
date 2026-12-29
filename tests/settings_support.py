"""Settings variants that read a chosen file, or none at all.

Passing `_env_file=...` to the constructor works at runtime but is not in
the signature pydantic generates, so a type checker rejects it. Declaring
env_file on a subclass says the same thing in a way mypy understands, and
puts the reason in one place instead of at every call site.

`IsolatedSettings` reads no file, for tests about defaults.
`ExampleFileSettings` reads .env.example, for tests about what someone
actually gets after following the README.
"""

from pathlib import Path

from pydantic_settings import SettingsConfigDict

from tool_manuals_rag.config import Settings


class IsolatedSettings(Settings):
    """Reads real environment variables, never a .env file."""

    model_config = SettingsConfigDict(env_file=None, extra="ignore")


#: The file the README tells people to copy to .env. An absolute path, so
#: the test does not depend on the working directory pytest was started in.
ENV_EXAMPLE = Path(__file__).resolve().parent.parent / ".env.example"


class ExampleFileSettings(Settings):
    """Reads .env.example instead of .env.

    Lets a test assert on what someone actually gets after following the
    README, which is not what the class defaults say: a value spelled out
    in the example file overrides the default, and that is exactly how a
    per-backend default can be silently cancelled.
    """

    model_config = SettingsConfigDict(
        env_file=ENV_EXAMPLE, env_file_encoding="utf-8", extra="ignore"
    )
