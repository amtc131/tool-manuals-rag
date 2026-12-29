"""Tests for the system endpoints."""

from fastapi.testclient import TestClient


def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "app_name": "tool-manuals-rag",
        "version": "0.1.0-test",
        "environment": "test",
    }


def test_health_reflects_injected_settings(client: TestClient) -> None:
    """The endpoint reads Settings through Depends, not a module global."""
    body = client.get("/health").json()

    assert body["environment"] == "test"
    assert body["version"].endswith("-test")
