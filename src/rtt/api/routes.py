"""HTTP routes for the transcription API."""

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from ..config.logging_config import get_logger

logger = get_logger(__name__)

router = APIRouter()


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    service: str
    version: str


class MetricsResponse(BaseModel):
    """Metrics response."""

    active_sessions: int
    total_sessions_created: int


@router.get("/health", response_model=HealthResponse)
async def health_check() -> dict[str, Any]:
    """Health check endpoint.

    Returns:
        Health status
    """
    return {
        "status": "healthy",
        "service": "rtt",
        "version": "0.1.0",
    }


@router.get("/metrics", response_model=MetricsResponse)
async def get_metrics() -> dict[str, Any]:
    """Get service metrics.

    Returns:
        Service metrics
    """
    # TODO: Implement actual metrics collection
    return {
        "active_sessions": 0,
        "total_sessions_created": 0,
    }
