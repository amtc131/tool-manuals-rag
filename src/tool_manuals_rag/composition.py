"""Where the application decides which implementation goes behind each port.

Framework-free on purpose. The command line builds the same embeddings and
the same index as the web application, and it must do so without importing
a web server; dependencies.py adds the FastAPI wiring on top of this.

Every choice between a fake and a real implementation is made here and
nowhere else.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

from tool_manuals_rag.config import Settings
from tool_manuals_rag.errors import AppError, IndexUnavailableError
from tool_manuals_rag.rag.embeddings import Embeddings, FakeEmbeddings
from tool_manuals_rag.rag.index import VectorIndex
from tool_manuals_rag.rag.retriever import Retriever
from tool_manuals_rag.services.chat_model import ChatModel
from tool_manuals_rag.services.chat_service import ChatService
from tool_manuals_rag.services.fake_chat_model import FakeChatModel

logger = logging.getLogger(__name__)


def index_dir_for(settings: Settings) -> Path:
    """Where this backend's index lives.

    One directory per embedding backend. The two produce vectors that are
    not comparable, so sharing a directory would mean re-ingesting on every
    switch, and the cost of a mistake is searching one model's index with
    another model's query vector.
    """
    return settings.index_dir / settings.embedding_backend


def build_embeddings(settings: Settings) -> Embeddings:
    """The embedding model the application and the CLI both run on."""
    if settings.embedding_backend == "openai":
        # Imported here so the fake path never loads the OpenAI SDK.
        from tool_manuals_rag.rag.openai_embeddings import OpenAIEmbeddings

        return OpenAIEmbeddings(
            api_key=require_api_key(settings),
            model=settings.openai_embedding_model,
            dimensions=settings.embedding_dimensions,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    return FakeEmbeddings(dimensions=settings.embedding_dimensions)


def build_chat_model(settings: Settings) -> ChatModel:
    """The chat model the application runs on.

    Decided by OPENAI_CHAT_MODEL alone, independently of which embeddings
    are in use. The two are separate costs and separate questions: real
    embeddings with the fake chat model is exactly what the retrieval
    comparison needs, and it would be wrong to make one imply the other.

    No chat model id, no network call: the fake model is the default, so
    the application answers without a key.
    """
    if not settings.openai_chat_model:
        return FakeChatModel()

    # Imported here so the fake path never loads the OpenAI SDK.
    from tool_manuals_rag.services.openai_chat_model import OpenAIChatModel

    return OpenAIChatModel(
        api_key=require_api_key(settings),
        model=settings.openai_chat_model,
        timeout_seconds=settings.llm_timeout_seconds,
        max_output_tokens=settings.llm_max_output_tokens,
        reasoning_effort=settings.llm_reasoning_effort,
        temperature=settings.llm_temperature,
    )


def require_api_key(settings: Settings) -> str:
    """The API key, or a clear error about which setting is missing.

    The value is never logged, printed or included in an error message.
    """
    if not settings.openai_api_key:
        raise AppError(
            "OPENAI_API_KEY is not set, but the OpenAI backend was selected. "
            "Put it in .env, or set EMBEDDING_BACKEND=fake."
        )
    return settings.openai_api_key


def build_retriever(settings: Settings, index: VectorIndex) -> Retriever:
    return Retriever(
        index,
        build_embeddings(settings),
        limit=settings.retrieval_limit,
        min_score=settings.min_score,
    )


def load_index(settings: Settings, embeddings: Embeddings) -> VectorIndex:
    """Load this backend's index, refusing anything that does not match."""
    return VectorIndex.load(
        index_dir_for(settings),
        embedding_model=embeddings.model_id,
        dimensions=embeddings.dimensions,
    )


@dataclass(frozen=True, slots=True)
class AppServices:
    """What the application built at startup.

    `chat` is None when the index could not be loaded. That is the normal
    state of a fresh deployment, before the first ingest, so the process
    starts anyway: /health reports it as degraded and /chat returns the
    stored error, rather than the application refusing to boot.
    """

    embedding_model: str
    chat: ChatService | None = None
    chunk_count: int | None = None
    index_error: AppError | None = None


def build_services(settings: Settings) -> AppServices:
    """Build everything the web application needs, once, at startup."""
    embeddings = build_embeddings(settings)

    try:
        index = load_index(settings, embeddings)
    except IndexUnavailableError as exc:
        logger.error(
            "Starting without a usable index at %s: %s. Questions will be "
            "refused until `python -m tool_manuals_rag.cli ingest` has run.",
            index_dir_for(settings),
            exc.message,
        )
        return AppServices(embedding_model=embeddings.model_id, index_error=exc)

    chat = ChatService(
        model=build_chat_model(settings),
        retriever=Retriever(
            index,
            embeddings,
            limit=settings.retrieval_limit,
            min_score=settings.min_score,
        ),
        timeout_seconds=settings.llm_timeout_seconds,
        total_timeout_seconds=settings.llm_total_timeout_seconds,
        max_attempts=settings.llm_max_attempts,
        retry_backoff_seconds=settings.llm_retry_backoff_seconds,
    )
    logger.info(
        "Index ready: %d chunks from %s, embedded with %s",
        index.chunk_count,
        index_dir_for(settings),
        index.embedding_model,
    )
    return AppServices(
        embedding_model=embeddings.model_id,
        chat=chat,
        chunk_count=index.chunk_count,
    )
