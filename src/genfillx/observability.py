"""Structured logging and lightweight in-process metrics collection."""

from __future__ import annotations

import json
import logging
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", log_format: str = "json") -> None:
    """Configure root logger for GenFillX."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler()
    if log_format == "json":
        handler.setFormatter(JsonLogFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
        )
    root.handlers = [handler]


def get_logger(name: str) -> logging.Logger:
    """Return a module logger."""
    return logging.getLogger(name)


def _summarize_samples(samples: deque[float]) -> dict[str, float | int]:
    if not samples:
        return {"count": 0, "avg": 0.0, "p50": 0.0, "p95": 0.0, "last": 0.0}
    ordered = sorted(samples)
    n = len(ordered)
    p50_idx = int(0.50 * (n - 1))
    p95_idx = int(0.95 * (n - 1))
    return {
        "count": n,
        "avg": round(statistics.fmean(ordered), 4),
        "p50": round(ordered[p50_idx], 4),
        "p95": round(ordered[p95_idx], 4),
        "last": round(samples[-1], 4),
    }


@dataclass
class MetricsRegistry:
    """Thread-safe in-process registry for inference, queue, and GPU metrics."""

    window_size: int = 500
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _start_time: float = field(default_factory=time.monotonic, init=False)
    _total_requests: int = 0
    _successful_requests: int = 0
    _failed_requests: int = 0
    _queue_length: int = 0
    _active_model: str | None = None
    _job_processing_times: deque[float] = field(init=False)
    _inference_latencies: deque[float] = field(init=False)
    _model_load_times: dict[str, float] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self._job_processing_times = deque(maxlen=self.window_size)
        self._inference_latencies = deque(maxlen=self.window_size)

    def record_request_submitted(self) -> None:
        with self._lock:
            self._total_requests += 1

    def record_job_success(self, processing_seconds: float, inference_seconds: float) -> None:
        with self._lock:
            self._successful_requests += 1
            self._job_processing_times.append(max(0.0, processing_seconds))
            self._inference_latencies.append(max(0.0, inference_seconds))

    def record_job_failure(self, processing_seconds: float | None = None) -> None:
        with self._lock:
            self._failed_requests += 1
            if processing_seconds is not None:
                self._job_processing_times.append(max(0.0, processing_seconds))

    def set_queue_length(self, length: int) -> None:
        with self._lock:
            self._queue_length = max(0, length)

    def set_active_model(self, model_name: str | None) -> None:
        with self._lock:
            self._active_model = model_name

    def record_model_load(self, model_name: str, load_seconds: float) -> None:
        with self._lock:
            self._model_load_times[model_name] = round(max(0.0, load_seconds), 4)
            self._active_model = model_name

    def snapshot(self, gpu_stats: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return a serializable snapshot of all tracked metrics."""
        with self._lock:
            return {
                "uptime_seconds": round(time.monotonic() - self._start_time, 2),
                "requests": {
                    "total": self._total_requests,
                    "successful": self._successful_requests,
                    "failed": self._failed_requests,
                },
                "queue_length": self._queue_length,
                "active_model": self._active_model,
                "model_loading_seconds": dict(self._model_load_times),
                "job_processing_seconds": _summarize_samples(self._job_processing_times),
                "inference_latency_seconds": _summarize_samples(self._inference_latencies),
                "gpu": gpu_stats or {"available": False},
            }
