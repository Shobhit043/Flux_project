"""Application configuration loaded from environment variables and YAML presets."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for GenFillX API, model lifecycle, and benchmarks."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Credentials & auth
    hf_token: str | None = Field(default=None, validation_alias="HF_TOKEN")
    api_key: str | None = Field(default=None, validation_alias="GENFILLX_API_KEY")

    # Model backends, IDs & quantization
    generation_backend: Literal["flux", "sana_sprint"] = Field(
        default="flux",
        validation_alias="GENFILLX_GENERATION_BACKEND",
    )
    generation_model_id: str = Field(
        default="043dumb/flux_fp4_model",
        validation_alias="GENFILLX_GENERATION_MODEL_ID",
    )
    inpaint_backend: Literal["flux_fill", "sd_inpaint"] = Field(
        default="flux_fill",
        validation_alias="GENFILLX_INPAINT_BACKEND",
    )
    inpaint_model_id: str = Field(
        default="043dumb/flux_fill_fp4_model",
        validation_alias="GENFILLX_INPAINT_MODEL_ID",
    )
    quantization_mode: Literal[
        "prequantized",
        "bnb_nf4",
        "bnb_int8",
        "torchao_int4",
        "torchao_fp8",
        "fp16",
        "bf16",
    ] = Field(default="bnb_nf4", validation_alias="GENFILLX_QUANTIZATION_MODE")
    low_vram_mode: Literal["auto", "true", "false"] = Field(
        default="auto",
        validation_alias="GENFILLX_LOW_VRAM_MODE",
    )
    torch_dtype: Literal["auto", "float16", "bfloat16", "float32"] = Field(
        default="auto",
        validation_alias="GENFILLX_TORCH_DTYPE",
    )
    cache_dir: str = Field(default="./hf_cache", validation_alias="GENFILLX_CACHE_DIR")

    # GPU lifecycle & queue
    device: str = Field(default="auto", validation_alias="GENFILLX_DEVICE")
    max_queue_size: int = Field(default=8, ge=1, le=256, validation_alias="GENFILLX_MAX_QUEUE_SIZE")
    job_timeout_seconds: float = Field(
        default=180.0,
        ge=0.05,
        le=3600.0,
        validation_alias="GENFILLX_JOB_TIMEOUT_SECONDS",
    )
    min_free_vram_gb: float = Field(
        default=1.5,
        ge=0.0,
        validation_alias="GENFILLX_MIN_FREE_VRAM_GB",
    )
    unload_on_switch: bool = Field(default=True, validation_alias="GENFILLX_UNLOAD_ON_SWITCH")
    allow_cpu_fallback: bool = Field(default=False, validation_alias="GENFILLX_ALLOW_CPU_FALLBACK")
    max_retained_jobs: int = Field(default=100, ge=10, le=10000)

    # Validation limits (16px multiple for FLUX latent packing)
    min_dimension: int = Field(default=256, ge=64, validation_alias="GENFILLX_MIN_DIMENSION")
    max_width: int = Field(default=1024, ge=256, le=2048, validation_alias="GENFILLX_MAX_WIDTH")
    max_height: int = Field(default=1024, ge=256, le=2048, validation_alias="GENFILLX_MAX_HEIGHT")
    dimension_multiple: int = Field(default=16, ge=8)
    max_steps: int = Field(default=50, ge=1, le=100, validation_alias="GENFILLX_MAX_STEPS")
    max_image_bytes: int = Field(
        default=10 * 1024 * 1024,
        ge=1024,
        validation_alias="GENFILLX_MAX_IMAGE_BYTES",
    )

    # Server
    host: str = Field(default="0.0.0.0", validation_alias="GENFILLX_HOST")
    port: int = Field(default=8000, ge=1, le=65535, validation_alias="GENFILLX_PORT")
    log_level: str = Field(default="INFO", validation_alias="GENFILLX_LOG_LEVEL")
    log_format: Literal["json", "text"] = Field(
        default="json",
        validation_alias="GENFILLX_LOG_FORMAT",
    )


def load_yaml_config(path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Load YAML configuration file if present."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        return {}
    with cfg_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML config: {cfg_path}")
    return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
