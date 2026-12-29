"""Tests for configuration loading."""

import pytest

from tool_manuals_rag.config import Settings, get_settings


def test_defaults_are_applied_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ENVIRONMENT", raising=False)

    settings = Settings(_env_file=None)

    assert settings.app_name == "tool-manuals-rag"
    assert settings.environment == "local"
    assert settings.openai_api_key is None


def test_environment_variables_override_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ENVIRONMENT", "staging")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    settings = Settings(_env_file=None)

    assert settings.environment == "staging"
    assert settings.log_level == "DEBUG"


def test_unknown_variables_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    """extra="ignore" keeps an unrelated env var from breaking startup."""
    monkeypatch.setenv("SOMETHING_UNRELATED", "value")

    assert Settings(_env_file=None).app_name == "tool-manuals-rag"


def test_get_settings_is_cached() -> None:
    get_settings.cache_clear()

    assert get_settings() is get_settings()

    get_settings.cache_clear()
