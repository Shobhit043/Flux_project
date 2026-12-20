"""Health and observability endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from genfillx.api.dependencies import AppContainer, get_container, verify_api_key
from genfillx.api.schemas import HealthResponse

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
def health_check(container: AppContainer = Depends(get_container)) -> HealthResponse:
    """Report service health, worker state, active model, and GPU availability."""
    gpu_stats = container.model_manager.get_gpu_memory_stats()
    return HealthResponse(
        status="ok",
        worker_running=container.gpu_queue.is_running,
        active_model=container.model_manager.active_model,
        device=container.model_manager.resolve_device(),
        queue_length=container.gpu_queue.queue_length,
        gpu=gpu_stats,
    )


@router.get("/metrics", dependencies=[Depends(verify_api_key)])
def get_metrics(container: AppContainer = Depends(get_container)) -> dict[str, Any]:
    """Return lightweight structured performance, queue, and GPU metrics."""
    gpu_stats = container.model_manager.get_gpu_memory_stats()
    snapshot = container.metrics.snapshot(gpu_stats=gpu_stats)
    snapshot["jobs_by_status"] = container.job_manager.count_by_status()
    snapshot["worker_running"] = container.gpu_queue.is_running
    return snapshot
