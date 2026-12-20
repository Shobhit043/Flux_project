"""Bounded single-worker GPU inference queue with timeout and lifecycle management."""

from __future__ import annotations

import concurrent.futures
import contextlib
import queue
import threading
import time
from typing import Any

from genfillx.config import Settings
from genfillx.inference.job_manager import InferenceJob, JobManager, JobType
from genfillx.models.flux_generation import run_text_to_image
from genfillx.models.flux_inpainting import run_inpainting
from genfillx.models.model_manager import ModelManager
from genfillx.observability import MetricsRegistry, get_logger
from genfillx.utils.images import (
    decode_image_base64,
    encode_image_base64,
    feather_mask,
    validate_image_and_mask,
)

logger = get_logger(__name__)


class QueueFullError(RuntimeError):
    """Raised when the inference queue has reached its configured capacity."""


class JobTimeoutError(TimeoutError):
    """Raised when a GPU inference job exceeds the configured timeout."""


class GPUInferenceQueue:
    """In-process bounded queue backed by a single GPU worker thread."""

    def __init__(
        self,
        *,
        settings: Settings,
        model_manager: ModelManager,
        job_manager: JobManager,
        metrics: MetricsRegistry,
    ) -> None:
        self._settings = settings
        self._model_manager = model_manager
        self._job_manager = job_manager
        self._metrics = metrics
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=settings.max_queue_size)
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._active_lock = threading.Lock()
        self._is_running = False

    @property
    def queue_length(self) -> int:
        return self._queue.qsize()

    @property
    def is_running(self) -> bool:
        return (
            self._is_running and self._worker_thread is not None and self._worker_thread.is_alive()
        )

    def start(self) -> None:
        """Start the background GPU worker thread if not already running."""
        with self._active_lock:
            if self.is_running:
                return
            self._stop_event.clear()
            self._is_running = True
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="genfillx-gpu-worker",
                daemon=True,
            )
            self._worker_thread.start()
            logger.info(
                "Started GPU inference worker",
                extra={"extra_fields": {"max_queue_size": self._settings.max_queue_size}},
            )

    def stop(self, wait: bool = True, timeout: float = 10.0) -> None:
        """Signal the worker thread to stop cleanly."""
        with self._active_lock:
            self._is_running = False
            self._stop_event.set()
            with contextlib.suppress(queue.Full):
                self._queue.put_nowait(None)
            thread = self._worker_thread
        if wait and thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def submit(self, job_type: JobType, payload: dict[str, Any]) -> InferenceJob:
        """Enqueue a new inference job or raise QueueFullError if bounded queue is full."""
        if not self.is_running:
            self.start()

        if self._queue.full():
            raise QueueFullError(
                f"Inference queue is full (capacity={self._settings.max_queue_size}). "
                "Try again later."
            )

        job = self._job_manager.create_job(job_type=job_type, payload=payload)
        try:
            self._queue.put_nowait(job.job_id)
        except queue.Full as exc:
            self._job_manager.mark_failed(job.job_id, "Queue reached capacity before enqueue.")
            raise QueueFullError(
                f"Inference queue is full (capacity={self._settings.max_queue_size})."
            ) from exc

        self._metrics.record_request_submitted()
        self._metrics.set_queue_length(self._queue.qsize())
        return job

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            self._metrics.set_queue_length(self._queue.qsize())
            if job_id is None:
                self._queue.task_done()
                break

            try:
                self._process_job_with_timeout(job_id)
            finally:
                self._queue.task_done()
                self._metrics.set_queue_length(self._queue.qsize())

    def _process_job_with_timeout(self, job_id: str) -> None:
        job = self._job_manager.get_job(job_id)
        if job is None:
            return

        self._job_manager.mark_processing(job_id)
        proc_start = time.perf_counter()

        # 1-thread executor enforces timeouts without allowing overlapping GPU calls.
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(self._execute_job, job)
            try:
                result_b64, metadata = future.result(timeout=self._settings.job_timeout_seconds)
                total_elapsed = time.perf_counter() - proc_start
                inference_elapsed = float(metadata.get("inference_seconds", total_elapsed))
                self._job_manager.mark_completed(job_id, result_b64, metadata)
                self._metrics.record_job_success(total_elapsed, inference_elapsed)
                logger.info(
                    "Job completed",
                    extra={
                        "extra_fields": {
                            "job_id": job_id,
                            "job_type": job.job_type.value,
                            "processing_seconds": round(total_elapsed, 3),
                        }
                    },
                )
            except concurrent.futures.TimeoutError:
                total_elapsed = time.perf_counter() - proc_start
                err = f"Job exceeded timeout of {self._settings.job_timeout_seconds}s."
                self._job_manager.mark_failed(job_id, err)
                self._metrics.record_job_failure(total_elapsed)
                logger.error("Job timed out", extra={"extra_fields": {"job_id": job_id}})
            except Exception as exc:
                total_elapsed = time.perf_counter() - proc_start
                self._job_manager.mark_failed(job_id, str(exc))
                self._metrics.record_job_failure(total_elapsed)
                logger.exception("Job failed", extra={"extra_fields": {"job_id": job_id}})

    def _execute_job(self, job: InferenceJob) -> tuple[str, dict[str, Any]]:
        payload = job.payload
        device = self._model_manager.resolve_device()

        if job.job_type == JobType.GENERATE:
            pipe = self._model_manager.ensure_loaded("generation")
            inf_start = time.perf_counter()
            image = run_text_to_image(
                pipe,
                prompt=payload["prompt"],
                negative_prompt=payload.get("negative_prompt"),
                steps=payload["steps"],
                height=payload["height"],
                width=payload["width"],
                guidance_scale=payload.get("guidance_scale", 0.0),
                seed=payload.get("seed"),
                device=device,
            )
            inf_elapsed = time.perf_counter() - inf_start
            return encode_image_base64(image), {
                "model_key": "generation",
                "inference_seconds": round(inf_elapsed, 4),
                "width": image.width,
                "height": image.height,
            }

        if job.job_type == JobType.INPAINT:
            image = decode_image_base64(
                payload["input_image"],
                max_bytes=self._settings.max_image_bytes,
                target_mode="RGB",
            )
            mask = decode_image_base64(
                payload["mask_image"],
                max_bytes=self._settings.max_image_bytes,
                target_mode="L",
            )
            image, mask = validate_image_and_mask(
                image,
                mask,
                min_dimension=self._settings.min_dimension,
                max_width=self._settings.max_width,
                max_height=self._settings.max_height,
            )
            mask_blur = int(payload.get("mask_blur") or 0)
            if mask_blur > 0:
                mask = feather_mask(mask, blur_radius=mask_blur)

            pipe = self._model_manager.ensure_loaded("inpainting")
            inf_start = time.perf_counter()
            result = run_inpainting(
                pipe,
                prompt=payload["prompt"],
                image=image,
                mask_image=mask,
                steps=payload["steps"],
                height=payload.get("height") or image.height,
                width=payload.get("width") or image.width,
                guidance_scale=payload.get("guidance_scale", 30.0),
                seed=payload.get("seed"),
                device=device,
            )
            inf_elapsed = time.perf_counter() - inf_start
            return encode_image_base64(result), {
                "model_key": "inpainting",
                "inference_seconds": round(inf_elapsed, 4),
                "width": result.width,
                "height": result.height,
            }

        raise ValueError(f"Unsupported job type: {job.job_type}")
