"""Tests for POST /chat, through the HTTP layer."""

from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from tool_manuals_rag.composition import AppServices
from tool_manuals_rag.config import Settings
from tool_manuals_rag.errors import IndexNotFoundError
from tool_manuals_rag.models import MAX_QUESTION_LENGTH
from tool_manuals_rag.services.chat_model import ChatModel
from tool_manuals_rag.services.chat_service import ChatService
from tests.conftest import app_with_services
from tests.fakes import FlakyChatModel, ScriptedChatModel, SlowChatModel
from tests.rag_support import MODEL, build_retriever
from tests.test_chat_service import build_service


@contextmanager
def client_with_model(
    settings: Settings, model: ChatModel, **overrides: float
) -> Iterator[TestClient]:
    """A client whose ChatService uses the given test double."""
    import asyncio

    service: ChatService = build_service(
        model, asyncio.run(build_retriever()), **overrides
    )
    services = AppServices(embedding_model=MODEL, chat=service, chunk_count=4)
    with TestClient(app_with_services(settings, services)) as test_client:
        yield test_client


# -- answering -----------------------------------------------------------


def test_an_answer_carries_its_sources(settings: Settings) -> None:
    model = ScriptedChatModel("Clean the chuck jaws every 50 hours. [1]")

    with client_with_model(settings, model) as client:
        response = client.post(
            "/chat", json={"question": "how often do I clean the chuck"}
        )

    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is True
    assert body["answer"] == "Clean the chuck jaws every 50 hours. [1]"
    assert body["sources"] == [
        {"source": "drill.md", "location": "Drill > Maintenance"}
    ]


def test_runs_on_the_fake_model_by_default(client: TestClient) -> None:
    """No override: this is the model the app ships with."""
    response = client.post(
        "/chat", json={"question": "how often do I clean the chuck"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is True
    assert "50 hours" in body["answer"]
    assert body["sources"][0]["source"] == "drill.md"


def test_an_unanswerable_question_is_refused_not_invented(
    client: TestClient,
) -> None:
    """A question nothing in the manuals comes close to.

    The question is about baking rather than, say, the warranty, because
    FakeEmbeddings scores by word overlap: "how long is the warranty on the
    cordless drill" shares enough words with the manuals to clear the
    floor. That weakness is measured, not hidden; see the README. The
    mechanism under test here is the refusal, so the question is one the
    fake embeddings genuinely rank low.
    """
    response = client.post(
        "/chat", json={"question": "how do I bake sourdough bread at home"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is False
    assert body["sources"] == []
    assert "could not find" in body["answer"]


def test_a_refused_spanish_question_is_refused_in_spanish(
    client: TestClient,
) -> None:
    """The refusal is written by this application, so it picks the wording."""
    response = client.post(
        "/chat", json={"question": "¿Cuánto cuesta un repuesto y dónde lo compro?"}
    )

    body = response.json()
    assert body["grounded"] is False
    assert "No encontré" in body["answer"]


def test_an_answer_with_a_fabricated_citation_becomes_a_refusal(
    settings: Settings,
) -> None:
    """Validated in code, not left to the model."""
    model = ScriptedChatModel("Clean it every 50 hours. [9]")

    with client_with_model(settings, model) as client:
        response = client.post("/chat", json={"question": "clean the chuck"})

    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is False
    assert body["sources"] == []


# -- validation and limits -----------------------------------------------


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
    response = client.post("/chat", json={"question": "x" * MAX_QUESTION_LENGTH})

    assert response.status_code == 200


def test_rejects_an_oversized_body_before_parsing_it(client: TestClient) -> None:
    """max_length alone would require buffering the whole body first."""
    response = client.post("/chat", json={"question": "x" * 200_000})

    assert response.status_code == 413


def test_a_whitespace_only_question_is_rejected_by_the_service(
    client: TestClient,
) -> None:
    """Pydantic's min_length=1 accepts "   "; the service does not."""
    response = client.post("/chat", json={"question": "   "})

    assert response.status_code == 400
    assert response.json()["code"] == "invalid_request"


# -- failures -------------------------------------------------------------


def test_a_slow_model_returns_504(settings: Settings) -> None:
    model = SlowChatModel(delay_seconds=10.0)

    with client_with_model(
        settings, model, timeout_seconds=0.01, max_attempts=2
    ) as client:
        response = client.post("/chat", json={"question": "clean the chuck"})

    assert response.status_code == 504
    assert response.json()["code"] == "model_timeout"
    assert model.call_count == 2


def test_a_failing_model_returns_503(settings: Settings) -> None:
    model = FlakyChatModel(failures=99)

    with client_with_model(settings, model, max_attempts=2) as client:
        response = client.post("/chat", json={"question": "clean the chuck"})

    assert response.status_code == 503
    assert response.json()["code"] == "model_unavailable"
    assert model.call_count == 2


def test_a_model_failure_does_not_leak_its_detail(settings: Settings) -> None:
    model = FlakyChatModel(failures=99)

    with client_with_model(settings, model, max_attempts=2) as client:
        response = client.post("/chat", json={"question": "clean the chuck"})

    assert "temporary glitch" not in response.text


def test_without_an_index_chat_reports_why(settings: Settings) -> None:
    """A fresh deployment, before the first ingest."""
    services = AppServices(
        embedding_model=MODEL,
        index_error=IndexNotFoundError("No index manifest at data/index/fake."),
    )

    with TestClient(app_with_services(settings, services)) as client:
        response = client.post("/chat", json={"question": "clean the chuck"})

    assert response.status_code == 503
    body = response.json()
    assert body["code"] == "index_not_found"
    assert "data/index/fake" in body["message"]
