"""Tests for ChatService, driven directly, with no HTTP involved."""

import pytest

from tool_manuals_rag.errors import (
    InvalidRequestError,
    ModelTimeoutError,
    ModelUnavailableError,
)
from tool_manuals_rag.services.chat_service import ChatService
from tests.fakes import (
    BrokenChatModel,
    FlakyChatModel,
    RecordingChatModel,
    SlowChatModel,
)


def build_service(model: object, **overrides: float | int) -> ChatService:
    """A service with a zero backoff, so retry tests do not sleep."""
    options: dict[str, float | int] = {
        "timeout_seconds": 5.0,
        "max_attempts": 3,
        "retry_backoff_seconds": 0.0,
    }
    options.update(overrides)
    return ChatService(model=model, **options)  # type: ignore[arg-type]


@pytest.mark.anyio
async def test_returns_the_model_answer() -> None:
    model = RecordingChatModel(answer="Use a 10 mm wrench.")

    answer = await build_service(model).answer("Which wrench do I need?")

    assert answer == "Use a 10 mm wrench."


@pytest.mark.anyio
async def test_sends_the_question_as_a_user_message() -> None:
    model = RecordingChatModel()

    await build_service(model).answer("  Which wrench?  ")

    assert len(model.calls) == 1
    (message,) = model.calls[0]
    assert message.role == "user"
    assert message.content == "Which wrench?"  # trimmed


@pytest.mark.anyio
@pytest.mark.parametrize("question", ["", "   ", "\n\t "])
async def test_rejects_a_blank_question(question: str) -> None:
    """Guarded in the service too, not only by Pydantic at the edge."""
    model = RecordingChatModel()

    with pytest.raises(InvalidRequestError):
        await build_service(model).answer(question)

    assert model.calls == []  # the model is never called


@pytest.mark.anyio
async def test_retries_a_transient_failure_and_then_succeeds() -> None:
    model = FlakyChatModel(failures=2, answer="recovered")

    answer = await build_service(model, max_attempts=3).answer("Which wrench?")

    assert answer == "recovered"
    assert model.call_count == 3


@pytest.mark.anyio
async def test_gives_up_after_max_attempts() -> None:
    model = FlakyChatModel(failures=99)

    with pytest.raises(ModelUnavailableError) as raised:
        await build_service(model, max_attempts=3).answer("Which wrench?")

    assert model.call_count == 3  # bounded, not infinite
    assert raised.value.code == "model_unavailable"
    assert raised.value.status_code == 503


@pytest.mark.anyio
async def test_a_slow_model_times_out_on_every_attempt() -> None:
    model = SlowChatModel(delay_seconds=10.0)

    with pytest.raises(ModelTimeoutError) as raised:
        await build_service(model, timeout_seconds=0.01, max_attempts=2).answer(
            "Which wrench?"
        )

    assert model.call_count == 2
    assert raised.value.code == "model_timeout"
    assert raised.value.status_code == 504


@pytest.mark.anyio
async def test_a_non_retryable_error_is_not_retried() -> None:
    """A bug in the adapter must surface, not be masked by retries."""
    model = BrokenChatModel()

    with pytest.raises(ValueError, match="the adapter has a bug"):
        await build_service(model, max_attempts=3).answer("Which wrench?")

    assert model.call_count == 1
