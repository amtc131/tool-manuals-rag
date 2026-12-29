"""Application entry point: builds the app and wires the pieces together.

No endpoint is declared here; routers live under controllers/.

create_app is deliberately not called at module level: importing this file
must have no side effects, so it neither reads .env nor configures logging.
Uvicorn calls the factory itself:

    uv run uvicorn tool_manuals_rag.main:create_app --factory --reload
"""

import logging

from fastapi import FastAPI

from tool_manuals_rag.config import Settings, get_settings
from tool_manuals_rag.controllers import chat_controller, system_controller
from tool_manuals_rag.error_handlers import register_error_handlers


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
    settings = settings or get_settings()
    _configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        summary="Answers questions about tool manuals.",
    )

    if explicit_settings:
        # Make the injected Settings the one Depends(get_settings) returns.
        app.dependency_overrides[get_settings] = lambda: settings

    register_error_handlers(app)
    app.include_router(system_controller.router)
    app.include_router(chat_controller.router)

    return app
