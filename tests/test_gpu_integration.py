"""Optional real-GPU integration tests (skipped in CI and CPU-only hosts)."""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.gpu


def test_real_flux_generation_smoke() -> None:
    if os.getenv("GENFILLX_RUN_GPU_TESTS") != "1":
        pytest.skip("Set GENFILLX_RUN_GPU_TESTS=1 on a CUDA host to run GPU integration tests.")

    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU is not available.")

    from genfillx.config import Settings
    from genfillx.models.flux_generation import run_text_to_image
    from genfillx.models.model_manager import ModelManager

    settings = Settings(
        generation_backend="flux",
        generation_model_id="043dumb/flux_fp4_model",
        quantization_mode="prequantized",
    )
    mgr = ModelManager(settings=settings)
    pipe = mgr.ensure_loaded("generation")
    img = run_text_to_image(
        pipe,
        prompt="A red apple on a wooden table",
        steps=2,
        width=512,
        height=512,
        guidance_scale=0.0,
    )
    assert img.size == (512, 512)
    mgr.unload_model()
