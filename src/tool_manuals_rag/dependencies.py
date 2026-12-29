"""Injection points used by the controllers.

Each alias is an Annotated type, so a controller declares what it needs
(`settings: SettingsDep`) and FastAPI resolves it. Keeping the aliases here
means controllers never import the construction logic themselves.
"""

from typing import Annotated

from fastapi import Depends

from tool_manuals_rag.config import Settings, get_settings
from tool_manuals_rag.services.chat_service import ChatService
from tool_manuals_rag.services.fake_chat_model import FakeChatModel

SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_chat_service(settings: SettingsDep) -> ChatService:
    """Build the ChatService with the model the application runs on.

    This is the single place that decides which ChatModel is used. Stage 4
    swaps FakeChatModel for the OpenAI adapter here and nowhere else.
    """
    return ChatService(
        model=FakeChatModel(),
        timeout_seconds=settings.llm_timeout_seconds,
        max_attempts=settings.llm_max_attempts,
        retry_backoff_seconds=settings.llm_retry_backoff_seconds,
    )


ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
