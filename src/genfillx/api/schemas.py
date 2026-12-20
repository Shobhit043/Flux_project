"""Pydantic schemas for job-based FLUX inference APIs."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class GenerateRequest(BaseModel):
    """Request body for POST /generate."""

    prompt: str = Field(..., min_length=1, max_length=2000, description="Text prompt.")
    negative_prompt: str | None = Field(
        default=None,
        max_length=2000,
        description="Optional negative prompt (used when guidance_scale > 1.0).",
    )
    steps: int = Field(default=4, ge=1, le=100, description="Denoising inference steps.")
    height: int = Field(default=512, ge=64, le=2048, description="Output height in pixels.")
    width: int = Field(default=512, ge=64, le=2048, description="Output width in pixels.")
    guidance_scale: float = Field(default=0.0, ge=0.0, le=50.0)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)

    @field_validator("prompt")
    @classmethod
    def strip_prompt(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Prompt must not be empty or whitespace only.")
        return cleaned


class InpaintRequest(BaseModel):
    """Request body for POST /inpaint (also handles outpainting masks)."""

    input_image: str = Field(..., min_length=1, description="Base64-encoded input RGB image.")
    mask_image: str = Field(..., min_length=1, description="Base64-encoded binary mask image.")
    prompt: str = Field(..., min_length=1, max_length=2000, description="Inpainting prompt.")
    steps: int = Field(default=20, ge=1, le=100, description="Denoising inference steps.")
    height: int | None = Field(default=None, ge=64, le=2048)
    width: int | None = Field(default=None, ge=64, le=2048)
    guidance_scale: float = Field(default=30.0, ge=0.0, le=50.0)
    mask_blur: int = Field(
        default=0, ge=0, le=32, description="Optional Gaussian mask edge feathering."
    )
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)

    @field_validator("prompt")
    @classmethod
    def strip_prompt(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Prompt must not be empty or whitespace only.")
        return cleaned


class JobSubmitResponse(BaseModel):
    """Response returned immediately upon queueing an inference job."""

    job_id: str
    job_type: str
    status: str
    queue_position: int


class JobStatusResponse(BaseModel):
    """Response returned by GET /jobs/{job_id}."""

    job_id: str
    job_type: str
    status: str
    created_at: str
    started_at: str | None = None
    completed_at: str | None = None
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class JobResultResponse(BaseModel):
    """JSON response returned by GET /jobs/{job_id}/result."""

    job_id: str
    status: str
    image: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class EnhanceRequest(BaseModel):
    """Request body for POST /enhance."""

    image: str = Field(..., min_length=1, description="Base64-encoded input image.")
    upscale_factor: int = Field(default=1, ge=1, le=4)
    brightness: float = Field(default=1.0, ge=0.4, le=1.8)
    contrast: float = Field(default=1.0, ge=0.4, le=1.8)
    saturation: float = Field(default=1.0, ge=0.0, le=2.0)
    sharpness: float = Field(default=1.0, ge=0.0, le=2.0)
    auto_contrast: bool = Field(default=False)
    filter_preset: str = Field(
        default="none",
        pattern="^(none|cinematic|warm_vintage|cool_noir|bw_high_contrast|soft_pastel|vivid_pop)$",
    )
    output_format: str = Field(default="PNG", pattern="^(PNG|JPEG|WEBP)$")
    quality: int = Field(default=92, ge=1, le=100)


class EnhanceResponse(BaseModel):
    """Response returned by POST /enhance."""

    image: str
    width: int
    height: int
    format: str
    size_bytes: int


class HealthResponse(BaseModel):
    """Response returned by GET /health."""

    status: str
    worker_running: bool
    active_model: str | None
    device: str
    queue_length: int
    gpu: dict[str, Any]
