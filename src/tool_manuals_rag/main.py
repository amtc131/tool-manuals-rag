"""Application entry point: builds the app and wires the pieces together.

No endpoint is declared here; routers live under controllers/.
"""

import logging

from fastapi import FastAPI

from tool_manuals_rag.config import Settings, get_settings
from tool_manuals_rag.controllers import system_controller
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

    return app


app = create_app()
