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
)

from tool_manuals_rag.errors import (
    AppError,
    ModelUnavailableError,
    TransientModelError,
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
