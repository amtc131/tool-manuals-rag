"""Application entry point: builds the app and wires the pieces together.

No endpoint is declared here; routers live under controllers/.

create_app is deliberately not called at module level: importing this file
must have no side effects, so it neither reads .env nor configures logging.
Uvicorn calls the factory itself:

    uv run uvicorn tool_manuals_rag.main:create_app --factory --reload
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from tool_manuals_rag.config import Settings, get_settings
from tool_manuals_rag.controllers import chat_controller, system_controller
from tool_manuals_rag.dependencies import build_chat_service
from tool_manuals_rag.error_handlers import register_error_handlers

logger = logging.getLogger(__name__)


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build a FastAPI application.

    Accepting settings lets tests build an app with a known configuration
    instead of whatever the local .env happens to contain.
    """
    explicit_settings = settings is not None
    resolved = settings if settings is not None else get_settings()
    _configure_logging(resolved.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Build the long-lived services once, at startup."""
        app.state.chat_service = build_chat_service(resolved)
        logger.info("Application started in environment %r", resolved.environment)
        yield
        logger.info("Application shutting down")

    app = FastAPI(
        title=resolved.app_name,
        version=resolved.app_version,
        summary="Answers questions about tool manuals.",
        lifespan=lifespan,
        # Reject an oversized body before it is read into memory. Without
        # this the default is no limit, and a field's max_length would only
        # be checked after the whole body had already been parsed.
        max_body_size=resolved.max_request_body_bytes,
    )

    if explicit_settings:
        # Make the injected Settings the one Depends(get_settings) returns.
        app.dependency_overrides[get_settings] = lambda: resolved

    register_error_handlers(app)
    app.include_router(system_controller.router)
    app.include_router(chat_controller.router)

    return app
