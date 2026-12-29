"""Tests for ChatService, driven directly, with no HTTP involved."""

import pytest

from tool_manuals_rag.errors import (
    InvalidRequestError,
    ModelTimeoutError,
    ModelUnavailableError,
)
from tool_manuals_rag.services.chat_model import ChatModel
from tool_manuals_rag.services.chat_service import ChatService
from tests.fakes import (
    BrokenChatModel,
    FlakyChatModel,
    RecordingChatModel,
    SlowChatModel,
)


def build_service(model: ChatModel, **overrides: float) -> ChatService:
    """A service with a zero backoff, so retry tests do not sleep."""
    options: dict[str, float] = {
        "timeout_seconds": 5.0,
        "total_timeout_seconds": 30.0,
        "max_attempts": 3,
        "retry_backoff_seconds": 0.0,
    }
    options.update(overrides)
    return ChatService(
        model=model,
        timeout_seconds=options["timeout_seconds"],
        total_timeout_seconds=options["total_timeout_seconds"],
        max_attempts=int(options["max_attempts"]),
        retry_backoff_seconds=options["retry_backoff_seconds"],
    )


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


@pytest.mark.anyio
async def test_the_total_budget_caps_the_number_of_attempts() -> None:
    """A tight total budget stops retrying well before max_attempts.

    The budget (0.05s) is far below one attempt's own timeout (1.0s), so the
    first attempt consumes it entirely and there is no second call. No
    timing margin is involved: the model sleeps for 10s either way.
    """
    model = SlowChatModel(delay_seconds=10.0)

    with pytest.raises(ModelTimeoutError):
        await build_service(
            model,
            timeout_seconds=1.0,
            total_timeout_seconds=0.05,
            max_attempts=5,
        ).answer("Which wrench?")

    assert model.call_count == 1  # not 5


@pytest.mark.anyio
async def test_it_does_not_sleep_past_the_deadline() -> None:
    """A backoff longer than the remaining budget ends the exchange.

    The model fails instantly with a transient error, so the outcome is
    decided by the backoff: 10s of it does not fit in a 0.5s budget. The
    result is a timeout, because what ran out is time, not the model.
    """
    model = FlakyChatModel(failures=99)

    with pytest.raises(ModelTimeoutError):
        await build_service(
            model,
            total_timeout_seconds=0.5,
            retry_backoff_seconds=10.0,
            max_attempts=3,
        ).answer("Which wrench?")

    assert model.call_count == 1


@pytest.mark.anyio
async def test_a_generous_budget_does_not_interfere_with_retries() -> None:
    """The total cap must not shorten a normal, successful retry."""
    model = FlakyChatModel(failures=2, answer="recovered")

    answer = await build_service(
        model, total_timeout_seconds=30.0, max_attempts=3
    ).answer("Which wrench?")

    assert answer == "recovered"
    assert model.call_count == 3
