"""Domain errors raised by this application.

This module imports no web framework on purpose: the services layer raises
these without knowing that HTTP exists. Translating them into status codes
and into the JSON envelope is the job of error_handlers.py.

`status_code` is kept here, as a plain stdlib HTTPStatus, so that adding an
error does not mean editing a mapping table in a second file. It is the one
HTTP-flavoured detail the domain carries; nothing else leaks in.
"""

from http import HTTPStatus


class AppError(Exception):
    """Base class for errors this application raises on purpose."""

    status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR
    code: str = "internal_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFoundError(AppError):
    """A requested resource does not exist."""

    status_code = HTTPStatus.NOT_FOUND
    code = "not_found"


class InvalidRequestError(AppError):
    """The request is well-formed but not acceptable for this domain."""

    status_code = HTTPStatus.BAD_REQUEST
    code = "invalid_request"


class TransientModelError(Exception):
    """A model call failed in a way that may succeed if retried.

    Raised by ChatModel implementations, never returned to the client: the
    service converts it into ModelUnavailableError once retries run out.
    It is not an AppError because it is an internal signal, not an outcome.
    """


class ModelTimeoutError(AppError):
    """The model did not answer within the configured timeout."""

    status_code = HTTPStatus.GATEWAY_TIMEOUT
    code = "model_timeout"


class TruncatedAnswerError(AppError):
    """The model hit the output limit before finishing its answer.

    Not a TransientModelError: the same request truncates again, so
    retrying it buys the same cut-off answer twice. It is a real outcome
    with its own cause - the output cap is too low for this model, or its
    reasoning tokens ate the budget before any visible text - and reporting
    it as a wrong answer would blame the model for an operator's setting.
    """

    status_code = HTTPStatus.BAD_GATEWAY
    code = "truncated_answer"


class WrongLanguageError(AppError):
    """The model answered in a language other than the one it was told to.

    Raised only after a retry that showed it the mistake. Returning the
    answer anyway would hand the reader something they may not be able to
    read; returning a refusal would say the manuals do not cover it, which
    is false. Neither is true, so this says what actually happened.
    """

    status_code = HTTPStatus.BAD_GATEWAY
    code = "wrong_language"


class ModelUnavailableError(AppError):
    """The model kept failing after every allowed attempt."""

    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    code = "model_unavailable"


class IndexUnavailableError(AppError):
    """The index on disk is missing, incomplete, or not ours to load."""

    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    code = "index_unavailable"


class IndexNotFoundError(IndexUnavailableError):
    """There is no index yet; it has to be built before it can be queried."""

    code = "index_not_found"
