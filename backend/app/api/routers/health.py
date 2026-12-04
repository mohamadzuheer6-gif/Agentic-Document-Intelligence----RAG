"""Healthcheck routes."""

from fastapi import APIRouter
from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Health endpoint response contract."""

    status: str


router = APIRouter()


@router.get(
    "",
    response_model=HealthResponse,
    summary="Service health check",
    description="Returns basic liveness status for the API process.",
)
async def healthcheck() -> HealthResponse:
    """Return service liveness status."""
    return HealthResponse(status="ok")
