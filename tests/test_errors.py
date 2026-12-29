"""Tests for the uniform error envelope."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tool_manuals_rag.config import Settings
from tool_manuals_rag.errors import InvalidRequestError, NotFoundError
from tool_manuals_rag.main import create_app


@pytest.fixture
def failing_app(settings: Settings) -> FastAPI:
    """An app with routes that fail on purpose, one per handler."""
    app = create_app(settings)

    @app.get("/boom/domain")
    async def _domain() -> None:
        raise NotFoundError("Manual 'drill' not found.")

    @app.get("/boom/invalid")
    async def _invalid() -> None:
        raise InvalidRequestError("Question must not be empty.")

    @app.get("/boom/unexpected")
    async def _unexpected() -> None:
        raise RuntimeError("secret internal detail")

    @app.get("/echo")
    async def _echo(times: int) -> dict[str, int]:
        return {"times": times}

    return app


@pytest.fixture
def failing_client(failing_app: FastAPI) -> TestClient:
    # raise_server_exceptions=False so the 500 response is returned to the
    # client instead of being re-raised into the test, like in production.
    return TestClient(failing_app, raise_server_exceptions=False)


def test_domain_error_maps_to_its_status_and_code(failing_client: TestClient) -> None:
    response = failing_client.get("/boom/domain")

    assert response.status_code == 404
    assert response.json() == {
        "code": "not_found",
        "message": "Manual 'drill' not found.",
        "details": [],
    }


def test_invalid_request_error_maps_to_400(failing_client: TestClient) -> None:
    response = failing_client.get("/boom/invalid")

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_request"


def test_unexpected_error_does_not_leak_internals(failing_client: TestClient) -> None:
    response = failing_client.get("/boom/unexpected")

    assert response.status_code == 500
    body = response.json()
    assert body == {
        "code": "internal_error",
        "message": "An unexpected error occurred.",
        "details": [],
    }
    assert "secret internal detail" not in response.text


def test_validation_error_lists_the_offending_field(
    failing_client: TestClient,
) -> None:
    response = failing_client.get("/echo", params={"times": "not-a-number"})

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "validation_error"
    assert body["details"] == [
        {
            "field": "query.times",
            "message": (
                "Input should be a valid integer, unable to parse string as an integer"
            ),
        }
    ]


def test_unknown_route_uses_the_same_envelope(client: TestClient) -> None:
    response = client.get("/does-not-exist")

    assert response.status_code == 404
    assert response.json() == {
        "code": "not_found",
        "message": "Not Found",
        "details": [],
    }
