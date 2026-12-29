"""Shared fixtures. No test in this suite reaches the network."""

import pytest
from fastapi.testclient import TestClient

from tool_manuals_rag.config import Settings
from tool_manuals_rag.main import create_app


@pytest.fixture
def anyio_backend() -> str:
    """Run async tests on asyncio only, via the anyio plugin.

    anyio ships with starlette, so the suite needs no extra test plugin.
    """
    return "asyncio"


@pytest.fixture
def settings() -> Settings:
    """Deterministic settings, independent of the developer's local .env."""
    return Settings(
        app_name="tool-manuals-rag",
        app_version="0.1.0-test",
        environment="test",
        log_level="WARNING",
        openai_api_key=None,
        _env_file=None,
    )


@pytest.fixture
def client(settings: Settings) -> TestClient:
    """HTTP client bound to an app built with the test settings."""
    return TestClient(create_app(settings))
