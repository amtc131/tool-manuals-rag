"""HTTP endpoints about the service itself."""

from fastapi import APIRouter

from tool_manuals_rag.dependencies import ServicesDep, SettingsDep
from tool_manuals_rag.models import HealthResponse, IndexHealth

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def health(settings: SettingsDep, services: ServicesDep) -> HealthResponse:
    """Report that the process is up, and whether it can answer anything.

    The index is included because a service that answers "ok" while every
    question gets refused is reporting the wrong thing. The status is
    "degraded", not a failure: the process is alive, it just has no index
    yet.
    """
    loaded = services.chat is not None
    return HealthResponse(
        status="ok" if loaded else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        index=IndexHealth(
            loaded=loaded,
            embedding_model=services.embedding_model,
            chunk_count=services.chunk_count,
            error=(
                services.index_error.message if services.index_error else None
            ),
        ),
    )
