"""Tests for how the OpenAI adapters translate failures.

No request is made: the SDK's own exception classes are raised from a stub
in place of the client's create method. What is under test is the mapping,
which is the part that decides whether the application retries, gives up,
or prints a traceback.

The permanent-failure branch exists because of a real run. A key whose
project could not reach `text-embedding-3-small` returned HTTP 403, and the
CLI printed a raw traceback: only the retryable failures had been mapped,
so the ones that can never succeed escaped the error contract entirely.
"""

from typing import Any

import httpx2 as httpx  # the openai SDK in this project is built against httpx2
import pytest
from openai import (
    APIConnectionError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    omit,
)

from openai.types.chat import ChatCompletion

from tool_manuals_rag.errors import (
    AppError,
    ModelUnavailableError,
    TransientModelError,
    TruncatedAnswerError,
)
from tool_manuals_rag.rag.openai_embeddings import OpenAIEmbeddings
from tool_manuals_rag.services.chat_model import Message
from tool_manuals_rag.services.openai_chat_model import OpenAIChatModel

API_KEY = "not-a-real-key"


def _status_error(cls: type, status: int, message: str) -> Any:
    """One of the SDK's status errors, built without a request."""
    request = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    response = httpx.Response(status, request=request, json={"error": {}})
    return cls(message, response=response, body=None)


def _connection_error() -> APIConnectionError:
    return APIConnectionError(
        request=httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    )


@pytest.fixture
def embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        api_key=API_KEY,
        model="text-embedding-3-small",
        dimensions=256,
        timeout_seconds=5.0,
    )


@pytest.fixture
def chat() -> OpenAIChatModel:
    return OpenAIChatModel(
        api_key=API_KEY, model="some-model", timeout_seconds=5.0
    )


def _raise_from_create(target: Any, path: str, exc: BaseException) -> None:
    """Make the client's create method raise, without any network."""
    parent = target._client
    for part in path.split(".")[:-1]:
        parent = getattr(parent, part)

    async def failing(**_kwargs: Any) -> Any:
        raise exc

    setattr(parent, path.split(".")[-1], failing)


# -- embeddings ----------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize(
    "exc",
    [
        _status_error(RateLimitError, 429, "slow down"),
        _status_error(InternalServerError, 500, "oops"),
        _connection_error(),
    ],
)
async def test_a_retryable_embedding_failure_is_marked_transient(
    embeddings: OpenAIEmbeddings, exc: BaseException
) -> None:
    _raise_from_create(embeddings, "embeddings.create", exc)

    with pytest.raises(TransientModelError):
        await embeddings.embed_query("anything")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("exc", "status"),
    [
        (
            _status_error(
                PermissionDeniedError,
                403,
                "Project does not have access to model text-embedding-3-small",
            ),
            403,
        ),
        (_status_error(AuthenticationError, 401, "bad key"), 401),
        (_status_error(NotFoundError, 404, "no such model"), 404),
    ],
)
async def test_a_permanent_embedding_failure_is_not_retried(
    embeddings: OpenAIEmbeddings, exc: BaseException, status: int
) -> None:
    """Retrying a locked door three times only hides the cause."""
    _raise_from_create(embeddings, "embeddings.create", exc)

    with pytest.raises(AppError) as raised:
        await embeddings.embed_query("anything")

    assert not isinstance(raised.value, TransientModelError)
    assert str(status) in raised.value.message


async def _permanent_message(embeddings: OpenAIEmbeddings) -> str:
    _raise_from_create(
        embeddings,
        "embeddings.create",
        _status_error(PermissionDeniedError, 403, "no access"),
    )
    with pytest.raises(AppError) as raised:
        await embeddings.embed_query("anything")
    return raised.value.message


@pytest.mark.anyio
async def test_the_message_names_the_model_and_what_to_run_next(
    embeddings: OpenAIEmbeddings,
) -> None:
    message = await _permanent_message(embeddings)

    assert "text-embedding-3-small" in message
    assert "cli models" in message


@pytest.mark.anyio
async def test_the_message_never_contains_the_api_key(
    embeddings: OpenAIEmbeddings,
) -> None:
    """The adapter has the key; nothing it prints may carry it."""
    message = await _permanent_message(embeddings)

    assert API_KEY not in message


@pytest.mark.anyio
async def test_another_4xx_is_reported_rather_than_raised_raw(
    embeddings: OpenAIEmbeddings,
) -> None:
    _raise_from_create(
        embeddings,
        "embeddings.create",
        _status_error(BadRequestError, 400, "dimensions too large"),
    )

    with pytest.raises(AppError) as raised:
        await embeddings.embed_query("anything")

    assert "400" in raised.value.message


# -- chat ----------------------------------------------------------------


@pytest.mark.anyio
async def test_a_retryable_chat_failure_is_marked_transient(
    chat: OpenAIChatModel,
) -> None:
    _raise_from_create(
        chat,
        "chat.completions.create",
        _status_error(RateLimitError, 429, "slow down"),
    )

    with pytest.raises(TransientModelError):
        await chat.complete([Message(role="user", content="hello")])


@pytest.mark.anyio
async def test_a_chat_model_the_key_cannot_reach_stops_the_exchange(
    chat: OpenAIChatModel,
) -> None:
    """ModelUnavailableError, not TransientModelError: ChatService retries
    the second one, and three attempts at a 403 is three times the wait for
    the same answer."""
    _raise_from_create(
        chat,
        "chat.completions.create",
        _status_error(PermissionDeniedError, 403, "no access to model"),
    )

    with pytest.raises(ModelUnavailableError) as raised:
        await chat.complete([Message(role="user", content="hello")])

    assert raised.value.status_code == 503
    assert "some-model" in raised.value.message
    assert API_KEY not in raised.value.message


@pytest.mark.anyio
async def test_the_chat_adapter_does_not_retry_on_its_own(
    chat: OpenAIChatModel,
) -> None:
    """ChatService owns the retry budget. Two layers of retries would turn
    3 attempts into 9 calls and three times the bill.

    Read off the SDK client the adapter built, because that is where the
    setting would actually take effect.
    """
    assert chat._client.max_retries == 0


# -- truncation ----------------------------------------------------------


def _completion(
    content: str | None, finish_reason: str, *, completion_tokens: int = 50
) -> Any:
    """A completion as the SDK would return it, built by hand.

    Parsed through the SDK's own model rather than faked with a stub, so the
    test breaks if the response shape this adapter reads ever changes.
    """
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "some-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish_reason,
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": {
                "prompt_tokens": 900,
                "completion_tokens": completion_tokens,
                "total_tokens": 900 + completion_tokens,
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
        }
    )


def _return_from_create(target: Any, path: str, value: Any) -> None:
    """Make the client's create method return this, without any network."""
    parent = target._client
    for part in path.split(".")[:-1]:
        parent = getattr(parent, part)

    async def returning(**_kwargs: Any) -> Any:
        return value

    setattr(parent, path.split(".")[-1], returning)


@pytest.mark.anyio
async def test_an_answer_cut_off_at_the_limit_is_reported_as_truncated(
    chat: OpenAIChatModel,
) -> None:
    """Not a TransientModelError: the same request is cut off in the same
    place, so retrying buys the same half-sentence twice."""
    _return_from_create(
        chat,
        "chat.completions.create",
        _completion("Clean the chuck jaws every 50 ho", "length"),
    )

    with pytest.raises(TruncatedAnswerError) as raised:
        await chat.complete([Message(role="user", content="hello")])

    assert "output limit" in raised.value.message
    assert "LLM_MAX_OUTPUT_TOKENS" in raised.value.message


@pytest.mark.anyio
async def test_an_empty_answer_is_truncation_not_a_missing_answer(
    chat: OpenAIChatModel,
) -> None:
    """What a reasoning model returns when the budget went on reasoning:
    finish_reason is not "length" but there is no visible text."""
    _return_from_create(
        chat,
        "chat.completions.create",
        _completion("", "stop", completion_tokens=600),
    )

    with pytest.raises(TruncatedAnswerError):
        await chat.complete([Message(role="user", content="hello")])


@pytest.mark.anyio
async def test_a_complete_answer_is_returned_untouched(
    chat: OpenAIChatModel,
) -> None:
    _return_from_create(
        chat,
        "chat.completions.create",
        _completion("Clean the chuck jaws every 50 hours. [1]", "stop"),
    )

    answer = await chat.complete([Message(role="user", content="hello")])
    assert answer == "Clean the chuck jaws every 50 hours. [1]"


@pytest.mark.anyio
async def test_reasoning_effort_is_left_out_of_the_request_by_default(
    chat: OpenAIChatModel,
) -> None:
    """Sending null is not the same as not sending the field: a model with
    no reasoning setting rejects the parameter."""
    sent: dict[str, Any] = {}

    async def capturing(**kwargs: Any) -> Any:
        sent.update(kwargs)
        return _completion("an answer [1]", "stop")

    chat._client.chat.completions.create = capturing  # type: ignore[method-assign]
    await chat.complete([Message(role="user", content="hello")])

    assert sent["reasoning_effort"] is omit
    assert sent["max_completion_tokens"] == 600


@pytest.mark.anyio
async def test_a_configured_reasoning_effort_is_sent() -> None:
    """Every reasoning token is billed as output and comes out of the same
    budget as the answer, so the level is a cost setting."""
    model = OpenAIChatModel(
        api_key=API_KEY,
        model="some-model",
        timeout_seconds=5.0,
        max_output_tokens=1200,
        reasoning_effort="none",
    )
    sent: dict[str, Any] = {}

    async def capturing(**kwargs: Any) -> Any:
        sent.update(kwargs)
        return _completion("an answer [1]", "stop")

    model._client.chat.completions.create = capturing  # type: ignore[method-assign]
    await model.complete([Message(role="user", content="hello")])

    assert sent["reasoning_effort"] == "none"
    assert sent["max_completion_tokens"] == 1200
