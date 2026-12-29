"""Request and response schemas exposed by the HTTP API."""

from typing import Literal

from pydantic import BaseModel, Field

# Upper bound on a single question, in characters. A manual question is a
# sentence, not a document; anything longer is a mistake or an attempt to
# run up the token bill. The body as a whole is capped separately, in
# bytes, by Settings.max_request_body_bytes.
MAX_QUESTION_LENGTH = 2000


class IndexHealth(BaseModel):
    """Whether the service can actually answer anything."""

    loaded: bool
    embedding_model: str
    chunk_count: int | None = None
    error: str | None = None


class HealthResponse(BaseModel):
    """Payload of GET /health.

    `status` is "degraded" when the process is up but the index is not
    usable, which is the state right after a deploy and before the first
    ingest. The response is still 200: the process is alive and a load
    balancer should not kill it, but a human reading /health can see that
    questions will be refused.
    """

    status: Literal["ok", "degraded"]
    app_name: str
    version: str
    environment: str
    index: IndexHealth


class ChatRequest(BaseModel):
    """Payload of POST /chat."""

    question: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,
        description="The user's question about a tool manual.",
    )


class SourceCitation(BaseModel):
    """One manual excerpt the answer is based on."""

    source: str = Field(description="File name of the manual.")
    location: str = Field(description="Page or heading path within it.")


class ChatResponse(BaseModel):
    """Answer returned by POST /chat.

    `grounded` is false when the answer is this application saying it has no
    information, rather than something derived from the manuals. In that
    case `sources` is empty.
    """

    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    grounded: bool


class ErrorDetail(BaseModel):
    """A single field-level problem inside a validation error."""

    field: str = Field(description="Dotted path of the offending field.")
    message: str


class ErrorResponse(BaseModel):
    """Uniform error envelope returned by every failing endpoint."""

    code: str = Field(description="Stable, machine-readable error code.")
    message: str = Field(description="Human-readable description.")
    details: list[ErrorDetail] = Field(default_factory=list)
