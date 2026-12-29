"""Shared fixtures.

No test in this suite reaches the network, and two autouse fixtures make
that true rather than merely intended. See tests/network_guard.py.
"""

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tool_manuals_rag.composition import AppServices
from tool_manuals_rag.config import Settings
from tool_manuals_rag.dependencies import get_services
from tool_manuals_rag.main import create_app
from tool_manuals_rag.services.chat_service import ChatService
from tool_manuals_rag.config import get_settings
from tool_manuals_rag.services.fake_chat_model import FakeChatModel
from tests import network_guard
from tests.rag_support import MODEL, build_retriever
from tests.settings_support import IsolatedSettings


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any outbound connection fails, loudly, in every test."""
    network_guard.install(monkeypatch)


@pytest.fixture(autouse=True)
def safe_settings_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Pin the two switches that decide whether the app goes to the network.

    `cli.main` and `create_app()` call `get_settings()`, which reads the
    developer's real .env. The variables are *set* to empty rather than
    deleted: deleting one would let pydantic-settings fall back to the file,
    while an explicit environment variable wins over it. Both are falsy, so
    the fake model and fake embeddings are what get built.

    The cache is cleared on the way in and out, so no Settings instance
    built outside this fixture is ever reused inside it.
    """
    monkeypatch.setenv("EMBEDDING_BACKEND", "fake")
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def anyio_backend() -> str:
    """Run async tests on asyncio only, via the anyio plugin.

    anyio ships with starlette, so the suite needs no extra test plugin.
    """
    return "asyncio"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Deterministic settings, independent of the developer's local .env.

    index_dir points inside tmp_path, so an app built from these settings
    finds no index and starts degraded. Tests that need a working app
    install their own AppServices; that way none of them depends on an
    ingest having been run in the working directory.
    """
    return IsolatedSettings(
        app_name="tool-manuals-rag",
        app_version="0.1.0-test",
        environment="test",
        log_level="WARNING",
        openai_api_key=None,
        index_dir=tmp_path / "index",
    )


def app_with_services(settings: Settings, services: AppServices) -> FastAPI:
    """An app whose AppServices is the one given, not one built from disk.

    Overriding get_services, rather than reaching into a controller, is the
    same seam production uses: the lifespan builds an AppServices and
    everything downstream asks for it.
    """
    app = create_app(settings)
    app.dependency_overrides[get_services] = lambda: services
    return app


@pytest.fixture
def chat_service() -> ChatService:
    """A service over a small real index, with the project's fake model."""
    return ChatService(
        model=FakeChatModel(),
        retriever=asyncio.run(build_retriever()),
        timeout_seconds=5.0,
        total_timeout_seconds=30.0,
        max_attempts=2,
        retry_backoff_seconds=0.0,
    )


@pytest.fixture
def ready_services(chat_service: ChatService) -> AppServices:
    """AppServices as it looks once an index has loaded."""
    return AppServices(embedding_model=MODEL, chat=chat_service, chunk_count=4)


@pytest.fixture
def client(
    settings: Settings, ready_services: AppServices
) -> Iterator[TestClient]:
    """HTTP client over an app that can answer questions."""
    with TestClient(app_with_services(settings, ready_services)) as test_client:
        yield test_client
