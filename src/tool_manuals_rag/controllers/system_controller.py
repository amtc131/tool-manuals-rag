"""HTTP endpoints about the service itself."""

from fastapi import APIRouter

from tool_manuals_rag.dependencies import SettingsDep
from tool_manuals_rag.models import HealthResponse

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
async def health(settings: SettingsDep) -> HealthResponse:
    """Report that the process is up and which build is running."""
    return HealthResponse(
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
    )
