"""Routes for CPU image enhancement, upscaling, filters, and format conversion."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from genfillx.api.dependencies import AppContainer, get_container, verify_api_key
from genfillx.api.schemas import EnhanceRequest, EnhanceResponse
from genfillx.utils.image_ops import EnhancementOptions, enhance_image
from genfillx.utils.images import ImageValidationError, decode_image_base64

router = APIRouter(tags=["enhance"], dependencies=[Depends(verify_api_key)])


@router.post("/enhance", response_model=EnhanceResponse)
def enhance_image_endpoint(
    request: EnhanceRequest,
    container: AppContainer = Depends(get_container),
) -> EnhanceResponse:
    """Apply upscaling, color/tone adjustments, preset filters, and format conversion."""
    if request.upscale_factor not in (1, 2, 4):
        raise HTTPException(
            status_code=422,
            detail="upscale_factor must be 1, 2, or 4.",
        )

    try:
        pil_img = decode_image_base64(
            request.image,
            max_bytes=container.settings.max_image_bytes,
            target_mode="RGB",
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    options = EnhancementOptions(
        upscale_factor=request.upscale_factor,
        brightness=request.brightness,
        contrast=request.contrast,
        saturation=request.saturation,
        sharpness=request.sharpness,
        auto_contrast=request.auto_contrast,
        filter_preset=request.filter_preset,  # type: ignore[arg-type]
        output_format=request.output_format,  # type: ignore[arg-type]
        quality=request.quality,
    )
    encoded, meta = enhance_image(pil_img, options)
    return EnhanceResponse(
        image=encoded,
        width=int(meta["width"]),
        height=int(meta["height"]),
        format=str(meta["format"]),
        size_bytes=int(meta["size_bytes"]),
    )
