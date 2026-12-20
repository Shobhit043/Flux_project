"""In-memory job lifecycle tracking with bounded retention."""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class JobStatus(str, Enum):
    """Lifecycle states for asynchronous inference jobs."""

    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class JobType(str, Enum):
    """Supported inference operations."""

    GENERATE = "generate"
    INPAINT = "inpaint"


@dataclass
class InferenceJob:
    """Represents a single queued, active, or completed inference task."""

    job_id: str
    job_type: JobType
    payload: dict[str, Any]
    status: JobStatus = JobStatus.QUEUED
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error: str | None = None
    result_image_b64: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_status_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "job_type": self.job_type.value,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "error": self.error,
            "metadata": dict(self.metadata),
        }


class JobManager:
    """Thread-safe store for inference jobs with automatic eviction of oldest finished jobs."""

    def __init__(self, max_retained_jobs: int = 100) -> None:
        self._max_retained_jobs = max(10, max_retained_jobs)
        self._lock = threading.RLock()
        self._jobs: OrderedDict[str, InferenceJob] = OrderedDict()

    def create_job(self, job_type: JobType, payload: dict[str, Any]) -> InferenceJob:
        with self._lock:
            job = InferenceJob(
                job_id=uuid.uuid4().hex,
                job_type=job_type,
                payload=payload,
            )
            self._jobs[job.job_id] = job
            self._evict_if_needed()
            return job

    def get_job(self, job_id: str) -> InferenceJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def mark_processing(self, job_id: str) -> InferenceJob | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            job.status = JobStatus.PROCESSING
            job.started_at = datetime.now(timezone.utc)
            return job

    def mark_completed(
        self,
        job_id: str,
        result_image_b64: str,
        metadata: dict[str, Any] | None = None,
    ) -> InferenceJob | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            job.status = JobStatus.COMPLETED
            job.completed_at = datetime.now(timezone.utc)
            job.result_image_b64 = result_image_b64
            job.payload = {}  # Drop large base64 input payloads once completed
            if metadata:
                job.metadata.update(metadata)
            return job

    def mark_failed(self, job_id: str, error: str) -> InferenceJob | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            job.status = JobStatus.FAILED
            job.completed_at = datetime.now(timezone.utc)
            job.error = error
            job.payload = {}
            return job

    def count_by_status(self) -> dict[str, int]:
        with self._lock:
            counts = {status.value: 0 for status in JobStatus}
            for job in self._jobs.values():
                counts[job.status.value] += 1
            return counts

    def _evict_if_needed(self) -> None:
        while len(self._jobs) > self._max_retained_jobs:
            evicted_key = None
            for key, job in self._jobs.items():
                if job.status in (JobStatus.COMPLETED, JobStatus.FAILED):
                    evicted_key = key
                    break
            if evicted_key is None:
                break
            self._jobs.pop(evicted_key, None)
