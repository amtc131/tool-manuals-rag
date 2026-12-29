"""Tests for the application factory."""

import os
import subprocess
import sys

import pytest

from tool_manuals_rag import main as main_module
from tool_manuals_rag.config import Settings, get_settings
from tool_manuals_rag.main import create_app

# A value that logging.basicConfig rejects, so the test is about a genuinely
# broken configuration and not just an unusual one.
BROKEN_LOG_LEVEL = "not-a-real-level"


def _run_in_fresh_interpreter(code: str) -> subprocess.CompletedProcess[str]:
    """Run code in a new interpreter whose LOG_LEVEL is invalid."""
    return subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "LOG_LEVEL": BROKEN_LOG_LEVEL},
        capture_output=True,
        text=True,
        check=False,
    )


def test_importing_main_has_no_side_effects() -> None:
    """Importing main.py must not read configuration or configure logging.

    There is no `app = create_app()` at module level, so a broken LOG_LEVEL
    cannot break the import. This is what lets tooling import the module.
    """
    result = _run_in_fresh_interpreter("import tool_manuals_rag.main")

    assert result.returncode == 0, result.stderr


def test_the_broken_log_level_really_is_broken() -> None:
    """Negative control: the variable above is rejected when it is used.

    Without this, the test above would also pass with a perfectly valid
    LOG_LEVEL and would prove nothing.
    """
    result = _run_in_fresh_interpreter(
        "from tool_manuals_rag.main import create_app; create_app()"
    )

    assert result.returncode != 0
    assert "Unknown level" in result.stderr


def test_main_exposes_no_module_level_app() -> None:
    """Uvicorn is pointed at the factory, not at a module-level instance."""
    assert not hasattr(main_module, "app")


def test_default_app_has_no_dependency_overrides(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    """The production path never touches dependency_overrides.

    get_settings is patched only to keep the test independent of the local
    .env; the branch under test is the real one, create_app(settings=None).
    """
    monkeypatch.setattr(main_module, "get_settings", lambda: settings)

    app = create_app()

    assert app.dependency_overrides == {}


def test_explicit_settings_override_only_get_settings(settings: Settings) -> None:
    app = create_app(settings)

    assert list(app.dependency_overrides) == [get_settings]
    assert app.dependency_overrides[get_settings]() is settings
