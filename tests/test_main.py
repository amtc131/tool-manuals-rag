"""Tests for the application factory."""

import pytest

from tool_manuals_rag import main as main_module
from tool_manuals_rag.config import Settings, get_settings
from tool_manuals_rag.main import create_app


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
