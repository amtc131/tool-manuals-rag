"""Translation of errors into HTTP responses.

The only place that knows both the domain errors and the web framework.
Every failing request leaves through one of these handlers, so every error
reaches the client with the same ErrorResponse shape.
"""

import logging
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from tool_manuals_rag.errors import AppError
from tool_manuals_rag.models import ErrorDetail, ErrorResponse

logger = logging.getLogger(__name__)


def _json(status_code: int, body: ErrorResponse) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=body.model_dump())


def register_error_handlers(app: FastAPI) -> None:
    """Attach the handlers that give every error the same JSON shape."""

    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        logger.info("Domain error: %s - %s", exc.code, exc.message)
        return _json(
            exc.status_code,
            ErrorResponse(code=exc.code, message=exc.message),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details = [
            ErrorDetail(
                field=".".join(str(part) for part in error["loc"]),
                message=error["msg"],
            )
            for error in exc.errors()
        ]
        return _json(
            HTTPStatus.UNPROCESSABLE_ENTITY,
            ErrorResponse(
                code="validation_error",
                message="The request payload is invalid.",
                details=details,
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        _: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        try:
            code = HTTPStatus(exc.status_code).name.lower()
        except ValueError:  # non-standard status code
            code = "http_error"
        return _json(
            exc.status_code,
            ErrorResponse(code=code, message=str(exc.detail)),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        # Log the full traceback, return nothing internal to the caller.
        logger.exception("Unhandled error: %s", exc)
        return _json(
            HTTPStatus.INTERNAL_SERVER_ERROR,
            ErrorResponse(
                code="internal_error",
                message="An unexpected error occurred.",
            ),
        )
