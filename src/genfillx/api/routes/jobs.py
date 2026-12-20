"""Routes for querying job status and retrieving generated images."""

from __future__ import annotations

import base64

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from genfillx.api.dependencies import AppContainer, get_container, verify_api_key
from genfillx.api.schemas import JobResultResponse, JobStatusResponse
from genfillx.inference.job_manager import JobStatus

router = APIRouter(prefix="/jobs", tags=["jobs"], dependencies=[Depends(verify_api_key)])


@router.get("/{job_id}", response_model=JobStatusResponse)
def get_job_status(
    job_id: str,
    container: AppContainer = Depends(get_container),
) -> JobStatusResponse:
    """Return current status and metadata for an inference job."""
    job = container.job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )
    return JobStatusResponse(**job.to_status_dict())


@router.get("/{job_id}/result", response_model=JobResultResponse)
def get_job_result(
    job_id: str,
    response_format: str = Query(default="json", pattern="^(json|png)$"),
    container: AppContainer = Depends(get_container),
):
    """Retrieve the generated image for a completed job."""
    job = container.job_manager.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found.",
        )

    if job.status in (JobStatus.QUEUED, JobStatus.PROCESSING):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Job '{job_id}' is currently {job.status.value} and has no result yet.",
        )

    if job.status == JobStatus.FAILED:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Job '{job_id}' failed: {job.error or 'Unknown error'}",
        )

    if not job.result_image_b64:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Job '{job_id}' completed without image payload.",
        )

    if response_format == "png":
        raw_png = base64.b64decode(job.result_image_b64)
        return Response(content=raw_png, media_type="image/png")

    return JobResultResponse(
        job_id=job.job_id,
        status=job.status.value,
        image=job.result_image_b64,
        metadata=dict(job.metadata),
    )
