"""Image inpainting and outpainting runner for SD 1.5 Inpainting and FLUX-Fill pipelines."""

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


def run_inpainting(
    pipeline: Any,
    *,
    prompt: str,
    image: Image.Image,
    mask_image: Image.Image,
    negative_prompt: str | None = None,
    steps: int = 20,
    height: int | None = None,
    width: int | None = None,
    guidance_scale: float = 7.5,
    seed: int | None = None,
    device: str = "cuda",
) -> Image.Image:
    """Execute mask-based inpainting/outpainting on an already-loaded pipeline."""
    target_width = width or image.width
    target_height = height or image.height

    pipe_kwargs: dict[str, Any] = {
        "prompt": prompt,
        "image": image,
        "mask_image": mask_image,
        "num_inference_steps": steps,
        "height": target_height,
        "width": target_width,
        "guidance_scale": guidance_scale,
    }

    if negative_prompt and guidance_scale > 1.0 and _accepts_kwarg(pipeline, "negative_prompt"):
        pipe_kwargs["negative_prompt"] = negative_prompt

    if seed is not None:
        try:
            import torch

            use_cuda = device.startswith("cuda") and torch.cuda.is_available()
            gen_device = device if use_cuda else "cpu"
            pipe_kwargs["generator"] = torch.Generator(device=gen_device).manual_seed(seed)
        except ImportError:
            pass

    output = pipeline(**pipe_kwargs)
    result_image = output.images[0]

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    return result_image
