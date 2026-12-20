"""Text-to-image generation runner supporting Sana-Sprint and FLUX pipelines."""

from __future__ import annotations

import inspect
from typing import Any

from PIL import Image


def _accepts_kwarg(pipeline: Any, name: str) -> bool:
    try:
        sig = inspect.signature(pipeline.__call__)
        if name in sig.parameters:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    except (ValueError, TypeError):
        return False


def run_text_to_image(
    pipeline: Any,
    *,
    prompt: str,
    negative_prompt: str | None = None,
    steps: int = 2,
    height: int = 512,
    width: int = 512,
    guidance_scale: float = 4.5,
    seed: int | None = None,
    device: str = "cuda",
) -> Image.Image:
    """Execute text-to-image generation on an already-loaded Sana-Sprint or FLUX pipeline."""
    pipe_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "num_inference_steps": steps,
        "height": height,
        "width": width,
        "guidance_scale": guidance_scale,
    }

    if negative_prompt and guidance_scale > 1.0 and _accepts_kwarg(pipeline, "negative_prompt"):
        pipe_kwargs["negative_prompt"] = negative_prompt
        if _accepts_kwarg(pipeline, "true_cfg_scale"):
            pipe_kwargs["true_cfg_scale"] = guidance_scale

    if _accepts_kwarg(pipeline, "use_resolution_binning") and (width < 1024 or height < 1024):
        pipe_kwargs["use_resolution_binning"] = False

    if seed is not None:
        try:
            import torch

            use_cuda = device.startswith("cuda") and torch.cuda.is_available()
            gen_device = device if use_cuda else "cpu"
            pipe_kwargs["generator"] = torch.Generator(device=gen_device).manual_seed(seed)
        except ImportError:
            pass

    output = pipeline(**pipe_kwargs)
    image = output.images[0]

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    return image
