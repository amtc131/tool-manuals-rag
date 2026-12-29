"""Tests for the services the lifespan builds at startup."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tool_manuals_rag import main as main_module
from tool_manuals_rag.config import Settings
from tool_manuals_rag.dependencies import ChatServiceDep, build_chat_service
from tool_manuals_rag.main import create_app
from tool_manuals_rag.services.chat_service import ChatService


def _app_recording_the_injected_service(
    settings: Settings, seen: list[ChatService]
) -> FastAPI:
    """An app with one extra route that records what it was injected."""
    app = create_app(settings)

    @app.get("/_injected-service")
    async def injected_service(service: ChatServiceDep) -> dict[str, bool]:
        seen.append(service)
        return {"ok": True}

    return app


def test_two_requests_share_the_same_chat_service(settings: Settings) -> None:
    """The dependency hands out one instance, not one per request."""
    seen: list[ChatService] = []
    app = _app_recording_the_injected_service(settings, seen)

    with TestClient(app) as client:
        assert client.get("/_injected-service").status_code == 200
        assert client.get("/_injected-service").status_code == 200

    assert len(seen) == 2
    assert seen[0] is seen[1]  # identity, not equality


def test_the_injected_service_is_the_one_from_the_lifespan(
    settings: Settings,
) -> None:
    seen: list[ChatService] = []
    app = _app_recording_the_injected_service(settings, seen)

    with TestClient(app) as client:
        client.get("/_injected-service")

    assert seen[0] is app.state.chat_service


def test_the_chat_service_is_built_once_per_app(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    """Counts constructions, which identity alone would not reveal."""
    builds: list[Settings] = []

    def counting_build(settings_argument: Settings) -> ChatService:
        builds.append(settings_argument)
        return build_chat_service(settings_argument)

    monkeypatch.setattr(main_module, "build_chat_service", counting_build)

    with TestClient(create_app(settings)) as client:
        for _ in range(3):
            client.post("/chat", json={"question": "Which wrench?"})

    assert len(builds) == 1


def test_missing_lifespan_fails_with_an_explanation(settings: Settings) -> None:
    """Forgetting `with TestClient(...)` must not look like a random 500."""
    seen: list[ChatService] = []
    app = _app_recording_the_injected_service(settings, seen)

    # No `with`: startup never runs, so app.state has no chat_service.
    with pytest.raises(RuntimeError, match="the lifespan did not run"):
        TestClient(app).get("/_injected-service")
