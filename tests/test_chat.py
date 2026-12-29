"""Tests for POST /chat, through the HTTP layer."""

from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from tool_manuals_rag.config import Settings
from tool_manuals_rag.dependencies import get_chat_service
from tool_manuals_rag.main import create_app
from tool_manuals_rag.models import MAX_QUESTION_LENGTH
from tool_manuals_rag.services.chat_model import ChatModel
from tool_manuals_rag.services.chat_service import ChatService
from tests.fakes import FlakyChatModel, RecordingChatModel, SlowChatModel


@contextmanager
def client_for(
    settings: Settings, model: ChatModel, **overrides: float | int
) -> Iterator[TestClient]:
    """A client whose ChatService uses the given test double.

    Overriding get_chat_service, rather than reaching into the controller,
    is the same seam production uses to choose a model.
    """
    options: dict[str, float] = {
        "timeout_seconds": 5.0,
        "total_timeout_seconds": 30.0,
        "max_attempts": 2,
        "retry_backoff_seconds": 0.0,
    }
    options.update(overrides)
    app = create_app(settings)
    service = ChatService(
        model=model,
        timeout_seconds=options["timeout_seconds"],
        total_timeout_seconds=options["total_timeout_seconds"],
        max_attempts=int(options["max_attempts"]),
        retry_backoff_seconds=options["retry_backoff_seconds"],
    )
    app.dependency_overrides[get_chat_service] = lambda: service
    with TestClient(app) as test_client:
        yield test_client


def test_returns_the_answer(settings: Settings) -> None:
    model = RecordingChatModel(answer="Use a 10 mm wrench.")

    with client_for(settings, model) as client:
        response = client.post("/chat", json={"question": "Which wrench?"})

    assert response.status_code == 200
    assert response.json() == {"answer": "Use a 10 mm wrench."}


def test_runs_on_the_fake_model_by_default(client: TestClient) -> None:
    """No dependency override: this is the model the app actually ships."""
    response = client.post("/chat", json={"question": "Which wrench?"})

    assert response.status_code == 200
    assert response.json() == {"answer": "[fake model] You asked: Which wrench?"}


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {},
        {"question": "x" * (MAX_QUESTION_LENGTH + 1)},
    ],
)
def test_rejects_an_invalid_payload(
    client: TestClient, payload: dict[str, str]
) -> None:
    response = client.post("/chat", json=payload)

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "validation_error"
    assert [detail["field"] for detail in body["details"]] == ["body.question"]


def test_accepts_a_question_of_exactly_the_maximum_length(
    client: TestClient,
) -> None:
    """Pins the boundary, so max_length cannot drift unnoticed."""
    response = client.post(
        "/chat", json={"question": "x" * MAX_QUESTION_LENGTH}
    )

    assert response.status_code == 200


def test_rejects_an_oversized_body_before_parsing_it(client: TestClient) -> None:
    """max_length alone would require buffering the whole body first."""
    response = client.post("/chat", json={"question": "x" * 200_000})

    assert response.status_code == 413


def test_a_whitespace_only_question_is_rejected_by_the_service(
    client: TestClient,
) -> None:
    """Pydantic's min_length=1 accepts "   "; the service does not.

    Shows the two guards are not redundant: one checks the payload shape,
    the other the domain rule.
    """
    response = client.post("/chat", json={"question": "   "})

    assert response.status_code == 400
    assert response.json() == {
        "code": "invalid_request",
        "message": "The question must not be empty.",
        "details": [],
    }


def test_a_slow_model_returns_504(settings: Settings) -> None:
    model = SlowChatModel(delay_seconds=10.0)

    with client_for(
        settings, model, timeout_seconds=0.01, max_attempts=2
    ) as client:
        response = client.post("/chat", json={"question": "Which wrench?"})

    assert response.status_code == 504
    assert response.json() == {
        "code": "model_timeout",
        "message": "The model did not answer in time.",
        "details": [],
    }
    assert model.call_count == 2


def test_a_failing_model_returns_503(settings: Settings) -> None:
    model = FlakyChatModel(failures=99)

    with client_for(settings, model, max_attempts=2) as client:
        response = client.post("/chat", json={"question": "Which wrench?"})

    assert response.status_code == 503
    assert response.json()["code"] == "model_unavailable"
    assert model.call_count == 2


def test_a_model_failure_does_not_leak_its_detail(settings: Settings) -> None:
    model = FlakyChatModel(failures=99)

    with client_for(settings, model, max_attempts=2) as client:
        response = client.post("/chat", json={"question": "Which wrench?"})

    assert "temporary glitch" not in response.text
