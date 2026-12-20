"""FastAPI dependency providers and API key authentication."""

from __future__ import annotations

import secrets
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from genfillx.config import Settings
from genfillx.inference.gpu_queue import GPUInferenceQueue
from genfillx.inference.job_manager import JobManager
from genfillx.models.model_manager import ModelManager
from genfillx.observability import MetricsRegistry

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass
class AppContainer:
    """Holds shared application state initialized during FastAPI lifespan."""

    settings: Settings
    metrics: MetricsRegistry
    model_manager: ModelManager
    job_manager: JobManager
    gpu_queue: GPUInferenceQueue


def get_container(request: Request) -> AppContainer:
    container: AppContainer | None = getattr(request.app.state, "container", None)
    if container is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Application container is not initialized.",
        )
    return container


def verify_api_key(
    container: AppContainer = Depends(get_container),
    x_api_key: str | None = Security(_api_key_header),
    bearer: HTTPAuthorizationCredentials | None = Security(_bearer_scheme),
) -> None:
    """Validate API key if GENFILLX_API_KEY is configured."""
    expected_raw = container.settings.api_key
    if not expected_raw:
        return

    allowed_keys = [k.strip() for k in expected_raw.split(",") if k.strip()]
    if not allowed_keys:
        return

    provided = x_api_key or (bearer.credentials if bearer else None)
    if not provided:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API credentials. Provide X-API-Key or Authorization Bearer token.",
        )

    if not any(secrets.compare_digest(provided, valid) for valid in allowed_keys):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API credentials.",
        )
