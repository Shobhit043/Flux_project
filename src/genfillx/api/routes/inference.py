"""Routes for submitting FLUX generation and inpainting jobs."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from genfillx.api.dependencies import AppContainer, get_container, verify_api_key
from genfillx.api.schemas import GenerateRequest, InpaintRequest, JobSubmitResponse
from genfillx.inference.gpu_queue import QueueFullError
from genfillx.inference.job_manager import JobType
from genfillx.utils.images import (
    ImageValidationError,
    decode_image_base64,
    validate_image_and_mask,
)

router = APIRouter(tags=["inference"], dependencies=[Depends(verify_api_key)])


def _validate_dimensions_and_steps(
    *,
    width: int,
    height: int,
    steps: int,
    container: AppContainer,
) -> None:
    cfg = container.settings
    if steps > cfg.max_steps:
        raise HTTPException(
            status_code=422,
            detail=f"steps ({steps}) exceeds configured maximum ({cfg.max_steps}).",
        )
    if (
        width < cfg.min_dimension
        or height < cfg.min_dimension
        or width > cfg.max_width
        or height > cfg.max_height
    ):
        raise HTTPException(
            status_code=422,
            detail=(
                f"Resolution {width}x{height} out of bounds: must be within "
                f"{cfg.min_dimension}..{cfg.max_width} (width) and "
                f"{cfg.min_dimension}..{cfg.max_height} (height)."
            ),
        )
    if width % cfg.dimension_multiple != 0 or height % cfg.dimension_multiple != 0:
        raise HTTPException(
            status_code=422,
            detail=f"Width and height must be multiples of {cfg.dimension_multiple}.",
        )


@router.post(
    "/generate",
    response_model=JobSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def submit_generation_job(
    request: GenerateRequest,
    container: AppContainer = Depends(get_container),
) -> JobSubmitResponse:
    """Validate and queue a FLUX text-to-image generation job."""
    _validate_dimensions_and_steps(
        width=request.width,
        height=request.height,
        steps=request.steps,
        container=container,
    )
    try:
        job = container.gpu_queue.submit(JobType.GENERATE, request.model_dump())
    except QueueFullError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc

    return JobSubmitResponse(
        job_id=job.job_id,
        job_type=job.job_type.value,
        status=job.status.value,
        queue_position=container.gpu_queue.queue_length,
    )


@router.post(
    "/inpaint",
    response_model=JobSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def submit_inpaint_job(
    request: InpaintRequest,
    container: AppContainer = Depends(get_container),
) -> JobSubmitResponse:
    """Validate input image/mask and queue a FLUX inpainting/outpainting job."""
    cfg = container.settings
    if request.steps > cfg.max_steps:
        raise HTTPException(
            status_code=422,
            detail=f"steps ({request.steps}) exceeds configured maximum ({cfg.max_steps}).",
        )

    try:
        image = decode_image_base64(
            request.input_image,
            max_bytes=cfg.max_image_bytes,
            target_mode="RGB",
        )
        mask = decode_image_base64(
            request.mask_image,
            max_bytes=cfg.max_image_bytes,
            target_mode="L",
        )
        validated_img, _ = validate_image_and_mask(
            image,
            mask,
            min_dimension=cfg.min_dimension,
            max_width=cfg.max_width,
            max_height=cfg.max_height,
        )
    except ImageValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    target_width = request.width or validated_img.width
    target_height = request.height or validated_img.height
    _validate_dimensions_and_steps(
        width=target_width,
        height=target_height,
        steps=request.steps,
        container=container,
    )

    payload = request.model_dump()
    payload["width"] = target_width
    payload["height"] = target_height

    try:
        job = container.gpu_queue.submit(JobType.INPAINT, payload)
    except QueueFullError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc

    return JobSubmitResponse(
        job_id=job.job_id,
        job_type=job.job_type.value,
        status=job.status.value,
        queue_position=container.gpu_queue.queue_length,
    )
