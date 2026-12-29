"""Tests for the system endpoints."""

from fastapi.testclient import TestClient

from tool_manuals_rag.composition import AppServices
from tool_manuals_rag.config import Settings
from tool_manuals_rag.errors import IndexNotFoundError
from tests.conftest import app_with_services
from tests.rag_support import MODEL


def test_health_reports_ok_when_the_index_is_loaded(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "app_name": "tool-manuals-rag",
        "version": "0.1.0-test",
        "environment": "test",
        "index": {
            "loaded": True,
            "embedding_model": MODEL,
            "chunk_count": 4,
            "error": None,
        },
    }


def test_health_reports_degraded_without_an_index(settings: Settings) -> None:
    """A service answering "ok" while every question is refused would be
    reporting the wrong thing."""
    services = AppServices(
        embedding_model=MODEL,
        index_error=IndexNotFoundError("No index manifest at data/index/fake."),
    )

    with TestClient(app_with_services(settings, services)) as client:
        response = client.get("/health")

    assert response.status_code == 200  # the process is alive
    body = response.json()
    assert body["status"] == "degraded"
    assert body["index"]["loaded"] is False
    assert body["index"]["chunk_count"] is None
    assert "No index manifest" in body["index"]["error"]


def test_health_reflects_injected_settings(client: TestClient) -> None:
    """The endpoint reads Settings through Depends, not a module global."""
    body = client.get("/health").json()

    assert body["environment"] == "test"
    assert body["version"].endswith("-test")


def test_the_default_app_starts_degraded(settings: Settings) -> None:
    """With no index on disk the process must still boot and report why."""
    from tool_manuals_rag.main import create_app

    with TestClient(create_app(settings)) as client:
        body = client.get("/health").json()

    assert body["status"] == "degraded"
    assert body["index"]["loaded"] is False
