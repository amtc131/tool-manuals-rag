"""Tests for configuration loading."""

from pathlib import Path

import pytest

from tool_manuals_rag.config import Settings, get_settings
from tests.settings_support import IsolatedSettings


def test_defaults_are_applied_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENVIRONMENT", raising=False)

    settings = IsolatedSettings()

    assert settings.app_name == "tool-manuals-rag"
    assert settings.environment == "local"
    assert settings.openai_api_key is None


def test_environment_variables_override_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENVIRONMENT", "staging")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    settings = IsolatedSettings()

    assert settings.environment == "staging"
    assert settings.log_level == "DEBUG"


def test_unknown_variables_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    """extra="ignore" keeps an unrelated env var from breaking startup."""
    monkeypatch.setenv("SOMETHING_UNRELATED", "value")

    assert IsolatedSettings().app_name == "tool-manuals-rag"


def test_get_settings_is_cached() -> None:
    get_settings.cache_clear()

    assert get_settings() is get_settings()

    get_settings.cache_clear()


def test_a_dotenv_file_is_read_but_isolated_settings_ignore_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Proves both halves of the test setup at once.

    The .env is written in a temporary directory, never in the project, so
    this never touches the developer's own file.
    """
    (tmp_path / ".env").write_text("ENVIRONMENT=from-dotenv\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ENVIRONMENT", raising=False)

    assert Settings().environment == "from-dotenv"
    assert IsolatedSettings().environment == "local"
