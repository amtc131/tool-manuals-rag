"""Tests for ChatService, driven directly, with no HTTP involved."""

import pytest

from tool_manuals_rag.errors import (
    InvalidRequestError,
    ModelTimeoutError,
    ModelUnavailableError,
)
from tool_manuals_rag.rag.retriever import Retriever
from tool_manuals_rag.services.chat_model import ChatModel
from tool_manuals_rag.services.chat_service import ChatService
from tests.fakes import FlakyChatModel, ScriptedChatModel, SlowChatModel
from tests.rag_support import build_retriever

#: An answer that cites the first excerpt, which is always valid.
WELL_CITED = "Clean the chuck jaws every 50 hours. [1]"


def build_service(
    model: ChatModel, retriever: Retriever, **overrides: float
) -> ChatService:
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
        retriever=retriever,
        timeout_seconds=options["timeout_seconds"],
        total_timeout_seconds=options["total_timeout_seconds"],
        max_attempts=int(options["max_attempts"]),
        retry_backoff_seconds=options["retry_backoff_seconds"],
    )


# -- the happy path ------------------------------------------------------


@pytest.mark.anyio
async def test_returns_the_model_answer_with_its_citation() -> None:
    model = ScriptedChatModel(WELL_CITED)

    answer = await build_service(model, await build_retriever()).answer(
        "how often do I clean the chuck"
    )

    assert answer.grounded is True
    assert answer.text == WELL_CITED
    assert [chunk.source for chunk in answer.citations] == ["drill.md"]
    assert "Maintenance" in answer.citations[0].location


@pytest.mark.anyio
async def test_the_prompt_carries_the_excerpts_and_the_question() -> None:
    model = ScriptedChatModel(WELL_CITED)

    await build_service(model, await build_retriever()).answer(
        "how often do I clean the chuck"
    )

    prompt = model.last_prompt
    assert "Clean the chuck jaws every 50 hours" in prompt
    assert "Question: how often do I clean the chuck" in prompt


@pytest.mark.anyio
async def test_only_the_cited_excerpts_are_returned_as_sources() -> None:
    """Retrieval returns several; the answer cites one. One is reported."""
    retriever = await build_retriever(limit=4)
    model = ScriptedChatModel("Only the first one matters. [1]")

    answer = await build_service(model, retriever).answer("clean the chuck")

    assert len(answer.citations) == 1


@pytest.mark.anyio
async def test_repeated_citations_are_reported_once_in_order() -> None:
    model = ScriptedChatModel("First [2]. Second [1]. Again [2].")

    answer = await build_service(model, await build_retriever()).answer(
        "chuck and battery"
    )

    assert len(answer.citations) == 2
    assert answer.grounded is True


@pytest.mark.anyio
async def test_a_blank_question_is_rejected_before_anything_else() -> None:
    model = ScriptedChatModel(WELL_CITED)

    with pytest.raises(InvalidRequestError):
        await build_service(model, await build_retriever()).answer("   ")

    assert model.call_count == 0


# -- the model call budget -----------------------------------------------


@pytest.mark.anyio
async def test_retries_a_transient_failure_and_then_succeeds() -> None:
    model = FlakyChatModel(failures=2, answer=WELL_CITED)

    answer = await build_service(
        model, await build_retriever(), max_attempts=3
    ).answer("clean the chuck")

    assert answer.text == WELL_CITED
    assert model.call_count == 3


@pytest.mark.anyio
async def test_gives_up_after_max_attempts() -> None:
    model = FlakyChatModel(failures=99)

    with pytest.raises(ModelUnavailableError) as raised:
        await build_service(model, await build_retriever(), max_attempts=3).answer(
            "clean the chuck"
        )

    assert model.call_count == 3
    assert raised.value.status_code == 503


@pytest.mark.anyio
async def test_a_slow_model_times_out_on_every_attempt() -> None:
    model = SlowChatModel(delay_seconds=10.0)

    with pytest.raises(ModelTimeoutError) as raised:
        await build_service(
            model, await build_retriever(), timeout_seconds=0.01, max_attempts=2
        ).answer("clean the chuck")

    assert model.call_count == 2
    assert raised.value.status_code == 504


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
            await build_retriever(),
            timeout_seconds=1.0,
            total_timeout_seconds=0.05,
            max_attempts=5,
        ).answer("clean the chuck")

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
            await build_retriever(),
            total_timeout_seconds=0.5,
            retry_backoff_seconds=10.0,
            max_attempts=3,
        ).answer("clean the chuck")

    assert model.call_count == 1


@pytest.mark.anyio
async def test_a_generous_budget_does_not_interfere_with_retries() -> None:
    model = FlakyChatModel(failures=2, answer=WELL_CITED)

    answer = await build_service(
        model, await build_retriever(), total_timeout_seconds=30.0, max_attempts=3
    ).answer("clean the chuck")

    assert answer.text == WELL_CITED
    assert model.call_count == 3
