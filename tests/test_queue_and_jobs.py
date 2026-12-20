"""Unit tests for JobManager and single-worker bounded GPUInferenceQueue."""

from __future__ import annotations

import time

import pytest
from tests.conftest import FakeFluxPipeline

from genfillx.config import Settings
from genfillx.inference.gpu_queue import GPUInferenceQueue, QueueFullError
from genfillx.inference.job_manager import JobManager, JobStatus, JobType
from genfillx.models.model_manager import ModelManager
from genfillx.observability import MetricsRegistry


def _wait_until_terminal(job_manager: JobManager, job_id: str, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = job_manager.get_job(job_id)
        if job and job.status in (JobStatus.COMPLETED, JobStatus.FAILED):
            return job
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def test_queue_serializes_gpu_execution_and_completes() -> None:
    settings = Settings(max_queue_size=4, job_timeout_seconds=5.0, allow_cpu_fallback=True)
    metrics = MetricsRegistry()
    pipe = FakeFluxPipeline(mode="generation", delay_seconds=0.05)
    mgr = ModelManager(settings=settings, metrics=metrics, loader_fn=lambda _k, _s: pipe)
    jobs = JobManager()
    q = GPUInferenceQueue(settings=settings, model_manager=mgr, job_manager=jobs, metrics=metrics)
    q.start()
    try:
        j1 = q.submit(
            JobType.GENERATE,
            {"prompt": "cat", "steps": 4, "height": 256, "width": 256},
        )
        j2 = q.submit(
            JobType.GENERATE,
            {"prompt": "dog", "steps": 4, "height": 256, "width": 256},
        )
        r1 = _wait_until_terminal(jobs, j1.job_id)
        r2 = _wait_until_terminal(jobs, j2.job_id)
        assert r1.status == JobStatus.COMPLETED
        assert r2.status == JobStatus.COMPLETED
        assert r1.result_image_b64 is not None
        assert pipe.max_concurrent_calls == 1
    finally:
        q.stop()


def test_queue_capacity_limit_and_timeout_and_failure() -> None:
    settings = Settings(max_queue_size=1, job_timeout_seconds=0.08, allow_cpu_fallback=True)
    metrics = MetricsRegistry()
    slow_pipe = FakeFluxPipeline(mode="generation", delay_seconds=0.3)
    mgr = ModelManager(settings=settings, metrics=metrics, loader_fn=lambda _k, _s: slow_pipe)
    jobs = JobManager()
    q = GPUInferenceQueue(settings=settings, model_manager=mgr, job_manager=jobs, metrics=metrics)
    q.start()
    try:
        j1 = q.submit(JobType.GENERATE, {"prompt": "a", "steps": 4, "height": 256, "width": 256})
        # Fill queue capacity while worker holds j1 or next item
        try:
            q.submit(JobType.GENERATE, {"prompt": "b", "steps": 4, "height": 256, "width": 256})
            q.submit(JobType.GENERATE, {"prompt": "c", "steps": 4, "height": 256, "width": 256})
            pytest.fail("Expected QueueFullError when exceeding max_queue_size=1")
        except QueueFullError:
            pass

        done = _wait_until_terminal(jobs, j1.job_id, timeout=3.0)
        assert done.status == JobStatus.FAILED
        assert "timeout" in (done.error or "").lower()
    finally:
        q.stop()


def test_job_manager_evicts_oldest_completed_jobs() -> None:
    jm = JobManager(max_retained_jobs=10)
    ids = []
    for i in range(15):
        j = jm.create_job(JobType.GENERATE, {"prompt": f"p{i}"})
        jm.mark_completed(j.job_id, "abc")
        ids.append(j.job_id)

    assert jm.get_job(ids[0]) is None
    assert jm.get_job(ids[-1]) is not None
