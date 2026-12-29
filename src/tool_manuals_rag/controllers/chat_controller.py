"""HTTP endpoints for asking questions."""

from fastapi import APIRouter

from tool_manuals_rag.dependencies import ChatServiceDep
from tool_manuals_rag.models import ChatRequest, ChatResponse

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse, summary="Ask a question")
async def chat(request: ChatRequest, service: ChatServiceDep) -> ChatResponse:
    """Hand the question to the service and wrap its answer.

    No business logic here: validation is Pydantic's job, failures are the
    error handlers' job, and the answer itself is the service's job.
    """
    answer = await service.answer(request.question)
    return ChatResponse(answer=answer)
