"""The real embedding model, behind the same port as the fake one.

Satisfies the Embeddings Protocol structurally: nothing here imports it.
Swapping this in is a change in build_embeddings and nowhere else.

Retries live in the SDK for this path, not above it. The chat path has
ChatService, which owns a retry budget and a deadline; ingestion has no
such wrapper, and a single rate-limit response part-way through a run
would otherwise throw away every embedding computed so far, since the
index is written only at the end. One layer retries, and here it is the
client.
"""

import logging
from typing import Sequence

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)

from tool_manuals_rag.errors import AppError, TransientModelError

logger = logging.getLogger(__name__)

#: Failures that may succeed if the call is made again.
RETRYABLE = (RateLimitError, InternalServerError, APITimeoutError, APIConnectionError)

#: Failures that will never succeed by trying again: the key, the project's
#: access, or the model id is wrong. Retrying these wastes time and hides
#: the cause, so they are reported as what they are.
PERMANENT = (AuthenticationError, PermissionDeniedError, NotFoundError)

#: How many texts go in one request. The API accepts far more, but a
#: smaller batch keeps a single failure from costing much and keeps each
#: request well inside the per-request token limit.
DEFAULT_BATCH_SIZE = 64


class OpenAIEmbeddings:
    """Embeddings from OpenAI, at a fixed size."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        dimensions: int,
        timeout_seconds: float,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_retries: int = 2,
    ) -> None:
        self._client = AsyncOpenAI(
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=max_retries,
        )
        self._model = model
        self._dimensions = dimensions
        self._batch_size = batch_size

    @property
    def model_id(self) -> str:
        """Identifies the model *and* the vector size.

        text-embedding-3-small can return 256 or 1536 dimensions, and those
        are not comparable with each other. Folding the size into the id is
        what makes the index manifest refuse to mix them.
        """
        return f"{self._model}@{self._dimensions}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed_documents(self, texts: Sequence[str], /) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            vectors.extend(await self._embed(batch))
        return vectors

    async def embed_query(self, text: str, /) -> list[float]:
        (vector,) = await self._embed([text])
        return vector

    def _permanent_failure_message(self, exc: APIStatusError) -> str:
        """What to tell someone whose key cannot reach this model.

        Names the model and the command that lists what the key can reach,
        because that is the next thing they need. Never includes the key.
        """
        return (
            f"OpenAI refused the request with HTTP {exc.status_code} for model "
            f"{self._model!r}: {exc.message} "
            f"Check which models this key can reach with: "
            f"python -m tool_manuals_rag.cli models"
        )

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        """One request, with OpenAI's failures mapped onto our vocabulary."""
        try:
            response = await self._client.embeddings.create(
                model=self._model,
                input=texts,
                dimensions=self._dimensions,
            )
        except RETRYABLE as exc:
            raise TransientModelError(f"embedding call failed: {exc}") from exc
        except PERMANENT as exc:
            raise AppError(self._permanent_failure_message(exc)) from exc
        except APIStatusError as exc:
            # Some other 4xx. Not retryable either, and the message from the
            # API is more useful than a traceback.
            raise AppError(
                f"The embeddings API refused the request with HTTP "
                f"{exc.status_code}: {exc.message}"
            ) from exc

        if len(response.data) != len(texts):
            raise TransientModelError(
                f"asked for {len(texts)} embeddings, got {len(response.data)}"
            )
        logger.info(
            "Embedded %d texts with %s (%d prompt tokens)",
            len(texts),
            self._model,
            response.usage.prompt_tokens,
        )
        # The API documents that data comes back in input order, but it also
        # carries an index; sorting by it costs nothing and removes the need
        # to trust that.
        return [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
