"""Tests for the services the lifespan builds at startup."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tool_manuals_rag import composition
from tool_manuals_rag.composition import AppServices, build_services
from tool_manuals_rag.config import Settings
from tool_manuals_rag.dependencies import ServicesDep
from tool_manuals_rag.main import create_app


def _app_recording_the_injected_services(
    settings: Settings, seen: list[AppServices]
) -> FastAPI:
    """An app with one extra route that records what it was injected."""
    app = create_app(settings)

    @app.get("/_injected-services")
    async def injected_services(services: ServicesDep) -> dict[str, bool]:
        seen.append(services)
        return {"ok": True}

    return app


def test_two_requests_share_the_same_services(settings: Settings) -> None:
    """The dependency hands out one instance, not one per request."""
    seen: list[AppServices] = []
    app = _app_recording_the_injected_services(settings, seen)

    with TestClient(app) as client:
        assert client.get("/_injected-services").status_code == 200
        assert client.get("/_injected-services").status_code == 200

    assert len(seen) == 2
    assert seen[0] is seen[1]  # identity, not equality


def test_the_injected_services_are_the_ones_from_the_lifespan(
    settings: Settings,
) -> None:
    seen: list[AppServices] = []
    app = _app_recording_the_injected_services(settings, seen)

    with TestClient(app) as client:
        client.get("/_injected-services")

    assert seen[0] is app.state.services


def test_the_services_are_built_once_per_app(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    """Counts constructions, which identity alone would not reveal."""
    builds: list[Settings] = []

    def counting_build(settings_argument: Settings) -> AppServices:
        builds.append(settings_argument)
        return build_services(settings_argument)

    monkeypatch.setattr(composition, "build_services", counting_build)
    monkeypatch.setattr(
        "tool_manuals_rag.main.build_services", counting_build
    )

    with TestClient(create_app(settings)) as client:
        for _ in range(3):
            client.get("/health")

    assert len(builds) == 1


def test_missing_lifespan_fails_with_an_explanation(settings: Settings) -> None:
    """Forgetting `with TestClient(...)` must not look like a random 500."""
    seen: list[AppServices] = []
    app = _app_recording_the_injected_services(settings, seen)

    # No `with`: startup never runs, so app.state has no services.
    with pytest.raises(RuntimeError, match="the lifespan did not run"):
        TestClient(app).get("/_injected-services")


def test_a_missing_index_does_not_stop_the_app_from_starting(
    settings: Settings,
) -> None:
    """settings.index_dir points at an empty tmp_path, so there is none."""
    with TestClient(create_app(settings)) as client:
        assert client.get("/health").status_code == 200

    services: AppServices = client.app.state.services  # type: ignore[attr-defined]
    assert services.chat is None
    assert services.index_error is not None
