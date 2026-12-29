"""Injection points used by the controllers.

Only the FastAPI half lives here. What gets built, and which implementation
goes behind each port, is composition.py, which has no web framework in it
so the command line can use the same builders.

Each alias is an Annotated type, so a controller declares what it needs
(`service: ChatServiceDep`) and FastAPI resolves it.
"""

from typing import Annotated

from fastapi import Depends, Request

from tool_manuals_rag.composition import AppServices
from tool_manuals_rag.config import Settings, get_settings
from tool_manuals_rag.errors import IndexUnavailableError
from tool_manuals_rag.services.chat_service import ChatService

SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_services(request: Request) -> AppServices:
    """Hand out the one AppServices the lifespan built at startup.

    Building these per request would mean reading the index from disk, and
    opening a new HTTP connection pool to OpenAI, on every call.
    """
    try:
        services: AppServices = request.app.state.services
    except AttributeError as exc:  # pragma: no cover - guards a setup mistake
        raise RuntimeError(
            "AppServices is missing from app.state, so the lifespan did not "
            "run. In tests, use `with TestClient(app) as client:`."
        ) from exc
    return services


ServicesDep = Annotated[AppServices, Depends(get_services)]


def get_chat_service(services: ServicesDep) -> ChatService:
    """The chat service, or the reason there is not one."""
    if services.chat is None:
        raise services.index_error or IndexUnavailableError(
            "The index is not available."
        )
    return services.chat


ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
