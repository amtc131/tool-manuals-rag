"""HTTP endpoints for asking questions."""

from fastapi import APIRouter

from tool_manuals_rag.dependencies import ChatServiceDep
from tool_manuals_rag.models import ChatRequest, ChatResponse, SourceCitation

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse, summary="Ask a question")
async def chat(request: ChatRequest, service: ChatServiceDep) -> ChatResponse:
    """Hand the question to the service and shape its answer for the wire.

    No business logic here: validation is Pydantic's job, failures are the
    error handlers' job, and deciding what may be returned as grounded is
    the service's job.
    """
    answer = await service.answer(request.question)
    return ChatResponse(
        answer=answer.text,
        sources=[
            SourceCitation(source=chunk.source, location=chunk.location)
            for chunk in answer.citations
        ],
        grounded=answer.grounded,
    )
