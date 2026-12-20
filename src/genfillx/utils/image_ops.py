"""User-facing image enhancement, upscaling, filter presets, and format conversion."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

FilterPreset = Literal[
    "none",
    "cinematic",
    "warm_vintage",
    "cool_noir",
    "bw_high_contrast",
    "soft_pastel",
    "vivid_pop",
]

OutputFormat = Literal["PNG", "JPEG", "WEBP"]


@dataclass(frozen=True)
class EnhancementOptions:
    """Parameters controlling image enhancement, upscaling, and export."""

    upscale_factor: int = 1  # 1, 2, or 4 (clamped to max output dimension)
    brightness: float = 1.0  # 0.5 .. 1.5
    contrast: float = 1.0  # 0.5 .. 1.5
    saturation: float = 1.0  # 0.0 .. 2.0
    sharpness: float = 1.0  # 0.0 .. 2.0
    auto_contrast: bool = False
    filter_preset: FilterPreset = "none"
    output_format: OutputFormat = "PNG"
    quality: int = 92


def _apply_filter_preset(image: Image.Image, preset: FilterPreset) -> Image.Image:
    if preset == "none":
        return image

    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)

    if preset == "cinematic":
        # Subtle teal shadows and warm highlights + slight contrast boost
        arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.04 + 4.0, 0, 255)
        arr[:, :, 2] = np.clip(arr[:, :, 2] * 0.96 + 6.0, 0, 255)
        out = Image.fromarray(arr.astype(np.uint8))
        return ImageEnhance.Contrast(out).enhance(1.12)

    if preset == "warm_vintage":
        arr[:, :, 0] = np.clip(arr[:, :, 0] * 1.10 + 8.0, 0, 255)
        arr[:, :, 1] = np.clip(arr[:, :, 1] * 1.03 + 2.0, 0, 255)
        arr[:, :, 2] = np.clip(arr[:, :, 2] * 0.85, 0, 255)
        out = Image.fromarray(arr.astype(np.uint8))
        return ImageEnhance.Color(out).enhance(0.88)

    if preset == "cool_noir":
        gray = ImageOps.grayscale(rgb).convert("RGB")
        g_arr = np.asarray(gray, dtype=np.float32)
        g_arr[:, :, 2] = np.clip(g_arr[:, :, 2] * 1.08 + 6.0, 0, 255)
        out = Image.fromarray(g_arr.astype(np.uint8))
        return ImageEnhance.Contrast(out).enhance(1.22)

    if preset == "bw_high_contrast":
        gray = ImageOps.grayscale(rgb).convert("RGB")
        return ImageEnhance.Contrast(gray).enhance(1.35)

    if preset == "soft_pastel":
        arr = np.clip(arr * 0.88 + 26.0, 0, 255)
        out = Image.fromarray(arr.astype(np.uint8))
        return ImageEnhance.Color(out).enhance(0.85)

    if preset == "vivid_pop":
        out = ImageEnhance.Color(rgb).enhance(1.32)
        return ImageEnhance.Contrast(out).enhance(1.10)

    return rgb


def enhance_image(
    image: Image.Image,
    options: EnhancementOptions,
    *,
    max_output_dimension: int = 2048,
) -> tuple[str, dict[str, int | str]]:
    """Apply upscaling, tone adjustments, preset filters, and format encoding."""
    work = image.convert("RGB")

    if options.upscale_factor > 1:
        target_w = min(max_output_dimension, work.width * options.upscale_factor)
        target_h = min(max_output_dimension, work.height * options.upscale_factor)
        if target_w != work.width or target_h != work.height:
            work = work.resize((target_w, target_h), Image.Resampling.LANCZOS)
            # Subtle detail sharpening after Lanczos upsampling
            work = work.filter(ImageFilter.UnsharpMask(radius=1.2, percent=95, threshold=2))

    if options.auto_contrast:
        work = ImageOps.autocontrast(work, cutoff=1)

    work = _apply_filter_preset(work, options.filter_preset)

    if abs(options.brightness - 1.0) > 1e-3:
        work = ImageEnhance.Brightness(work).enhance(options.brightness)
    if abs(options.contrast - 1.0) > 1e-3:
        work = ImageEnhance.Contrast(work).enhance(options.contrast)
    if abs(options.saturation - 1.0) > 1e-3:
        work = ImageEnhance.Color(work).enhance(options.saturation)
    if abs(options.sharpness - 1.0) > 1e-3:
        work = ImageEnhance.Sharpness(work).enhance(options.sharpness)

    fmt = options.output_format.upper()
    buf = io.BytesIO()
    save_kwargs: dict[str, int] = {}
    if fmt in ("JPEG", "WEBP"):
        save_kwargs["quality"] = max(1, min(100, options.quality))
    work.save(buf, format=fmt, **save_kwargs)
    raw = buf.getvalue()
    encoded = base64.b64encode(raw).decode("utf-8")

    return encoded, {
        "width": work.width,
        "height": work.height,
        "format": fmt,
        "size_bytes": len(raw),
    }
