"""Request and response schemas exposed by the HTTP API."""

from typing import Literal

from pydantic import BaseModel, Field

# Upper bound on a single question, in characters. A manual question is a
# sentence, not a document; anything longer is a mistake or an attempt to
# run up the token bill. The body as a whole is capped separately, in
# bytes, by Settings.max_request_body_bytes.
MAX_QUESTION_LENGTH = 2000


class HealthResponse(BaseModel):
    """Payload of GET /health."""

    status: Literal["ok"] = "ok"
    app_name: str
    version: str
    environment: str


class ChatRequest(BaseModel):
    """Payload of POST /chat."""

    question: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,
        description="The user's question about a tool manual.",
    )


class ChatResponse(BaseModel):
    """Answer returned by POST /chat."""

    answer: str


class ErrorDetail(BaseModel):
    """A single field-level problem inside a validation error."""

    field: str = Field(description="Dotted path of the offending field.")
    message: str


class ErrorResponse(BaseModel):
    """Uniform error envelope returned by every failing endpoint."""

    code: str = Field(description="Stable, machine-readable error code.")
    message: str = Field(description="Human-readable description.")
    details: list[ErrorDetail] = Field(default_factory=list)
