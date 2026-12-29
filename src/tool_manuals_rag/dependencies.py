"""How services are built, and how controllers get hold of them.

Each alias is an Annotated type, so a controller declares what it needs
(`service: ChatServiceDep`) and FastAPI resolves it. Keeping the aliases
here means controllers never import the construction logic themselves.
"""

from typing import Annotated

from fastapi import Depends, Request

from tool_manuals_rag.config import Settings, get_settings
from tool_manuals_rag.services.chat_service import ChatService
from tool_manuals_rag.services.fake_chat_model import FakeChatModel

SettingsDep = Annotated[Settings, Depends(get_settings)]


def build_chat_service(settings: Settings) -> ChatService:
    """Composition root for ChatService; called once, from the lifespan.

    This is the single place that decides which ChatModel is used. Stage 4
    swaps FakeChatModel for the OpenAI adapter here and nowhere else.
    """
    return ChatService(
        model=FakeChatModel(),
        timeout_seconds=settings.llm_timeout_seconds,
        total_timeout_seconds=settings.llm_total_timeout_seconds,
        max_attempts=settings.llm_max_attempts,
        retry_backoff_seconds=settings.llm_retry_backoff_seconds,
    )


def get_chat_service(request: Request) -> ChatService:
    """Hand out the one instance the lifespan built at startup.

    Building it per request would mean a new model client, and in stage 4 a
    new HTTP connection pool, on every call.
    """
    try:
        service: ChatService = request.app.state.chat_service
    except AttributeError as exc:  # pragma: no cover - guards a setup mistake
        raise RuntimeError(
            "ChatService is missing from app.state, so the lifespan did not "
            "run. In tests, use `with TestClient(app) as client:`."
        ) from exc
    return service


ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
