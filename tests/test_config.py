"""Tests for configuration loading."""

from pathlib import Path

import pytest

from tool_manuals_rag.config import Settings, get_settings
from tests.settings_support import ExampleFileSettings, IsolatedSettings


#: The variables conftest pins for the whole suite. A test about defaults
#: has to clear them, or it would be asserting on the fixture.
PINNED_BY_CONFTEST = ("EMBEDDING_BACKEND", "OPENAI_CHAT_MODEL", "OPENAI_API_KEY")


def _clear_environment(monkeypatch: pytest.MonkeyPatch, *extra: str) -> None:
    for name in PINNED_BY_CONFTEST + extra:
        monkeypatch.delenv(name, raising=False)


def test_defaults_are_applied_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_environment(monkeypatch, "ENVIRONMENT")

    settings = IsolatedSettings()

    assert settings.app_name == "tool-manuals-rag"
    assert settings.environment == "local"
    assert settings.openai_api_key is None


def test_the_defaults_keep_the_application_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two switches that would send a request start turned off.

    This is what lets the application boot, answer and be tested with no
    credential at all. If either default changed, a fresh clone would start
    trying to spend money.
    """
    _clear_environment(monkeypatch)

    settings = IsolatedSettings()

    assert settings.embedding_backend == "fake"
    assert settings.openai_chat_model is None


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


def test_each_backend_has_its_own_measured_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One shared number cannot be right for both.

    The two models put relevant matches in different score ranges, which is
    the same reason their indexes are kept in separate directories.
    """
    _clear_environment(monkeypatch)

    fake = IsolatedSettings(embedding_backend="fake")
    real = IsolatedSettings(embedding_backend="openai")

    assert fake.min_score == 0.15
    assert real.min_score == 0.36
    assert fake.min_score != real.min_score


def test_an_explicit_floor_overrides_the_backend_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Needed to sweep the threshold without editing the code."""
    _clear_environment(monkeypatch)
    monkeypatch.setenv("RETRIEVAL_MIN_SCORE", "0.5")

    assert IsolatedSettings(embedding_backend="openai").min_score == 0.5
    assert IsolatedSettings(embedding_backend="fake").min_score == 0.5


def test_a_floor_of_zero_is_honoured_and_not_treated_as_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """0.0 is falsy; resolving it with `or` would silently ignore it and
    quietly restore the default in the middle of a measurement."""
    _clear_environment(monkeypatch)
    monkeypatch.setenv("RETRIEVAL_MIN_SCORE", "0.0")

    assert IsolatedSettings(embedding_backend="openai").min_score == 0.0


# -- what .env.example actually gives you ---------------------------------


def test_the_example_env_file_leaves_the_floor_to_the_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A value in the example file wins over the per-backend default.

    The two switches a reader is told to flip are EMBEDDING_BACKEND and
    OPENAI_CHAT_MODEL. If .env.example also spells out RETRIEVAL_MIN_SCORE,
    flipping the backend to openai keeps the fake backend's floor, and the
    difference does not announce itself: retrieval simply returns chunks
    that should have been dropped.
    """
    _clear_environment(monkeypatch, "RETRIEVAL_MIN_SCORE")
    monkeypatch.setenv("EMBEDDING_BACKEND", "openai")

    settings = ExampleFileSettings()

    assert settings.embedding_backend == "openai"
    assert settings.retrieval_min_score is None
    assert settings.min_score == 0.36


def test_the_example_env_file_still_defaults_to_the_fake_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Copying it must not put anyone one command away from a bill."""
    _clear_environment(monkeypatch, "RETRIEVAL_MIN_SCORE")

    settings = ExampleFileSettings()

    assert settings.embedding_backend == "fake"
    assert settings.openai_chat_model in (None, "")
    assert settings.min_score == 0.15


def test_the_example_env_file_asks_for_no_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reasoning tokens are billed as output and come out of the same cap as
    the answer, so a cap set for three sentences can be spent entirely on
    thinking and return nothing. This is the setting every measurement in
    the documentation was taken with.
    """
    _clear_environment(monkeypatch, "LLM_REASONING_EFFORT")

    assert ExampleFileSettings().llm_reasoning_effort == "none"
