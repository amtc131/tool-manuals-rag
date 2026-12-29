"""Request and response schemas exposed by the HTTP API."""

from typing import Literal

from pydantic import BaseModel, Field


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
        max_length=2000,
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
