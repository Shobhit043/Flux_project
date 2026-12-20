"""Image encoding, decoding, mask processing, and validation utilities."""

from __future__ import annotations

import base64
import binascii
import io
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, UnidentifiedImageError


class ImageValidationError(ValueError):
    """Raised when an input image or mask fails validation."""


def encode_image_base64(image: Image.Image, image_format: str = "PNG") -> str:
    """Encode a PIL Image into a base64 UTF-8 string without touching disk."""
    buffer = io.BytesIO()
    save_image = image
    if image_format.upper() == "JPEG" and image.mode not in ("RGB", "L"):
        save_image = image.convert("RGB")
    save_image.save(buffer, format=image_format)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def decode_image_base64(
    encoded: str,
    *,
    max_bytes: int = 10 * 1024 * 1024,
    target_mode: str | None = "RGB",
) -> Image.Image:
    """Decode a base64 image string (or data URI) and enforce payload size limits."""
    if not isinstance(encoded, str) or not encoded.strip():
        raise ImageValidationError("Image payload must be a non-empty base64 string.")

    payload = encoded.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]

    # Quick upper-bound check before allocating full decoded bytes
    estimated_bytes = (len(payload) * 3) // 4
    if estimated_bytes > max_bytes * 1.1:
        raise ImageValidationError(
            f"Encoded image exceeds maximum allowed size ({max_bytes} bytes)."
        )

    try:
        raw_bytes = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageValidationError(f"Invalid base64 image encoding: {exc}") from exc

    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(
            f"Decoded image size ({len(raw_bytes)} bytes) exceeds limit ({max_bytes} bytes)."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            result = img.copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageValidationError(f"Unable to decode image bytes: {exc}") from exc

    if target_mode and result.mode != target_mode:
        result = result.convert(target_mode)
    return result


def align_dimension(
    value: int,
    *,
    multiple: int = 16,
    min_val: int = 256,
    max_val: int = 1024,
) -> int:
    """Round a dimension to the nearest valid multiple within [min_val, max_val]."""
    clamped = max(min_val, min(max_val, int(value)))
    aligned = round(clamped / multiple) * multiple
    aligned = max(min_val, min(max_val, aligned))
    if aligned % multiple != 0:
        aligned = (min_val + multiple - 1) // multiple * multiple
    return int(aligned)


def validate_image_and_mask(
    image: Image.Image,
    mask: Image.Image,
    *,
    min_dimension: int = 256,
    max_width: int = 1024,
    max_height: int = 1024,
) -> tuple[Image.Image, Image.Image]:
    """Validate input image and mask compatibility for FLUX inpainting."""
    if image.width < min_dimension or image.height < min_dimension:
        raise ImageValidationError(
            f"Image dimensions ({image.width}x{image.height}) must be at least "
            f"{min_dimension}x{min_dimension}."
        )
    if image.width > max_width or image.height > max_height:
        raise ImageValidationError(
            f"Image dimensions ({image.width}x{image.height}) exceed maximum "
            f"{max_width}x{max_height}."
        )
    if image.size != mask.size:
        raise ImageValidationError(
            f"Mask dimensions ({mask.width}x{mask.height}) must match "
            f"image dimensions ({image.width}x{image.height})."
        )

    rgb_image = image.convert("RGB") if image.mode != "RGB" else image
    gray_mask = mask.convert("L") if mask.mode != "L" else mask

    mask_arr = np.asarray(gray_mask)
    binary_arr = np.where(mask_arr > 0, 255, 0).astype(np.uint8)
    if int(binary_arr.max()) == 0:
        raise ImageValidationError("Mask cannot be completely empty (all black pixels).")

    return rgb_image, Image.fromarray(binary_arr)


def feather_mask(mask: Image.Image, blur_radius: int = 0) -> Image.Image:
    """Optionally soften mask edges with Gaussian blur for smoother inpaint blending."""
    if blur_radius <= 0:
        return mask
    return mask.convert("L").filter(ImageFilter.GaussianBlur(radius=blur_radius))


def extract_inpaint_image_and_mask(
    image_and_mask: dict[str, Any],
) -> tuple[Image.Image, Image.Image, tuple[int, int]]:
    """Extract RGB background image and binary mask from a Gradio ImageMask payload."""
    if not isinstance(image_and_mask, dict) or "background" not in image_and_mask:
        raise ImageValidationError("Expected Gradio ImageMask dictionary with 'background' key.")

    background = image_and_mask["background"]
    if background is None:
        raise ImageValidationError("Please upload or provide an input image before inpainting.")

    bg_img = (
        background
        if isinstance(background, Image.Image)
        else Image.fromarray(np.asarray(background))
    ).convert("RGB")

    layers = image_and_mask.get("layers") or []
    if not layers:
        raise ImageValidationError("Please draw a mask on the image before running inpainting.")

    layer = layers[0]
    layer_arr = np.asarray(layer)
    if layer_arr.ndim == 3 and layer_arr.shape[2] == 4:
        alpha = layer_arr[:, :, 3]
    elif layer_arr.ndim == 3:
        alpha = layer_arr.max(axis=2)
    elif layer_arr.ndim == 2:
        alpha = layer_arr
    else:
        raise ImageValidationError(f"Unsupported mask layer shape: {layer_arr.shape}")

    binary_mask = np.where(alpha > 0, 255, 0).astype(np.uint8)
    if int(binary_mask.max()) == 0:
        raise ImageValidationError("Drawn mask is empty; highlight the region to inpaint.")

    mask_img = Image.fromarray(binary_mask)
    if mask_img.size != bg_img.size:
        mask_img = mask_img.resize(bg_img.size, Image.Resampling.NEAREST)
    return bg_img, mask_img, bg_img.size


def prepare_outpaint_canvas_and_mask(
    input_image: Image.Image | np.ndarray,
    expansion_pct: int,
    *,
    multiple: int = 16,
    min_dimension: int = 256,
    max_width: int = 1024,
    max_height: int = 1024,
) -> tuple[Image.Image, Image.Image, tuple[int, int]]:
    """Expand an image canvas for outpainting and construct a centered binary mask."""
    if expansion_pct <= 0 or expansion_pct > 200:
        raise ImageValidationError("Outpaint expansion percentage must be between 1 and 200.")

    old_im = (
        input_image.convert("RGB")
        if isinstance(input_image, Image.Image)
        else Image.fromarray(np.asarray(input_image)).convert("RGB")
    )
    old_w, old_h = old_im.size

    raw_w = old_w + round((expansion_pct * old_w) / 100)
    raw_h = old_h + round((expansion_pct * old_h) / 100)
    new_w = align_dimension(raw_w, multiple=multiple, min_val=min_dimension, max_val=max_width)
    new_h = align_dimension(raw_h, multiple=multiple, min_val=min_dimension, max_val=max_height)

    # Ensure original fits inside new canvas if input exceeded max bounds
    if old_w > new_w or old_h > new_h:
        scale = min(new_w / old_w, new_h / old_h) * (100.0 / (100.0 + expansion_pct))
        fit_w = max(64, int(old_w * scale))
        fit_h = max(64, int(old_h * scale))
        old_im = old_im.resize((fit_w, fit_h), Image.Resampling.LANCZOS)
        old_w, old_h = old_im.size

    new_im = Image.new("RGB", (new_w, new_h), "white")
    offset = ((new_w - old_w) // 2, (new_h - old_h) // 2)
    new_im.paste(old_im, offset)

    inner_keep = Image.new("L", (old_w, old_h), 0)
    mask_enlarged = Image.new("L", (new_w, new_h), 255)
    mask_enlarged.paste(inner_keep, offset)

    return new_im, mask_enlarged, (new_w, new_h)
