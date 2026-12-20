"""FastAPI application factory, lifespan management, and request logging middleware."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from genfillx import __version__
from genfillx.api.dependencies import AppContainer
from genfillx.api.routes.enhance import router as enhance_router
from genfillx.api.routes.inference import router as inference_router
from genfillx.api.routes.jobs import router as jobs_router
from genfillx.api.routes.system import router as system_router
from genfillx.config import Settings, get_settings
from genfillx.inference.gpu_queue import GPUInferenceQueue
from genfillx.inference.job_manager import JobManager
from genfillx.models.model_manager import ModelKey, ModelManager
from genfillx.observability import MetricsRegistry, configure_logging, get_logger

logger = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    loader_fn: Callable[[ModelKey, Settings], Any] | None = None,
) -> FastAPI:
    """Create and configure the GenFillX FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(level=cfg.log_level, log_format=cfg.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        metrics = MetricsRegistry()
        model_manager = ModelManager(settings=cfg, metrics=metrics, loader_fn=loader_fn)
        job_manager = JobManager(max_retained_jobs=cfg.max_retained_jobs)
        gpu_queue = GPUInferenceQueue(
            settings=cfg,
            model_manager=model_manager,
            job_manager=job_manager,
            metrics=metrics,
        )
        gpu_queue.start()
        app.state.container = AppContainer(
            settings=cfg,
            metrics=metrics,
            model_manager=model_manager,
            job_manager=job_manager,
            gpu_queue=gpu_queue,
        )
        logger.info("GenFillX API started", extra={"extra_fields": {"version": __version__}})
        try:
            yield
        finally:
            gpu_queue.stop(wait=True, timeout=5.0)
            model_manager.unload_model()
            logger.info("GenFillX API stopped")

    app = FastAPI(
        title="GenFillX Inference API",
        version=__version__,
        description="Job-based FLUX image generation and inpainting inference service.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            logger.exception(
                "Unhandled request exception",
                extra={
                    "extra_fields": {
                        "request_id": request_id,
                        "method": request.method,
                        "path": request.url.path,
                        "duration_ms": duration_ms,
                    }
                },
            )
            return JSONResponse(
                status_code=500,
                content={"detail": "Internal server error", "request_id": request_id},
            )

        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "HTTP request processed",
            extra={
                "extra_fields": {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": response.status_code,
                    "duration_ms": duration_ms,
                }
            },
        )
        return response

    app.include_router(system_router)
    app.include_router(inference_router)
    app.include_router(enhance_router)
    app.include_router(jobs_router)
    return app


app = create_app()


def run_server() -> None:
    """Console entrypoint to run the FastAPI server via Uvicorn."""
    import uvicorn

    cfg = get_settings()
    uvicorn.run(
        "genfillx.api.main:app",
        host=cfg.host,
        port=cfg.port,
        log_level=cfg.log_level.lower(),
    )
