"""Unit tests for image encoding, decoding, mask extraction, and outpainting utilities."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from genfillx.utils.images import (
    ImageValidationError,
    align_dimension,
    decode_image_base64,
    encode_image_base64,
    extract_inpaint_image_and_mask,
    prepare_outpaint_canvas_and_mask,
    validate_image_and_mask,
)


def test_encode_decode_roundtrip() -> None:
    src = Image.new("RGB", (64, 64), color=(10, 20, 30))
    b64 = encode_image_base64(src)
    decoded = decode_image_base64(b64)
    assert decoded.size == (64, 64)
    assert decoded.mode == "RGB"
    assert decoded.getpixel((0, 0)) == (10, 20, 30)


def test_decode_supports_data_uri_and_rejects_invalid() -> None:
    src = Image.new("RGB", (32, 32), color=(255, 0, 0))
    uri = f"data:image/png;base64,{encode_image_base64(src)}"
    decoded = decode_image_base64(uri)
    assert decoded.size == (32, 32)

    with pytest.raises(ImageValidationError):
        decode_image_base64("not-valid-base64!!!")

    with pytest.raises(ImageValidationError):
        decode_image_base64(encode_image_base64(src), max_bytes=10)


def test_align_dimension() -> None:
    assert align_dimension(513, multiple=16) == 512
    assert align_dimension(639, multiple=16) == 640
    assert align_dimension(100, multiple=16, min_val=256) == 256
    assert align_dimension(2000, multiple=16, max_val=1024) == 1024


def test_validate_image_and_mask_rules() -> None:
    img = Image.new("RGB", (256, 256), color=(100, 100, 100))
    valid_mask = Image.new("L", (256, 256), color=255)
    out_img, out_mask = validate_image_and_mask(img, valid_mask)
    assert out_img.size == (256, 256)
    assert out_mask.mode == "L"

    # Dimension mismatch
    with pytest.raises(ImageValidationError, match="must match"):
        validate_image_and_mask(img, Image.new("L", (512, 256), color=255))

    # Empty black mask
    with pytest.raises(ImageValidationError, match="empty"):
        validate_image_and_mask(img, Image.new("L", (256, 256), color=0))


def test_extract_inpaint_image_and_mask_rgba() -> None:
    bg = np.zeros((256, 256, 3), dtype=np.uint8)
    layer = np.zeros((256, 256, 4), dtype=np.uint8)
    layer[50:100, 50:100, 3] = 255

    img, mask, size = extract_inpaint_image_and_mask({"background": bg, "layers": [layer]})
    assert size == (256, 256)
    assert img.mode == "RGB"
    assert mask.mode == "L"
    assert mask.getpixel((75, 75)) == 255
    assert mask.getpixel((10, 10)) == 0

    with pytest.raises(ImageValidationError):
        extract_inpaint_image_and_mask({"background": bg, "layers": []})


def test_prepare_outpaint_canvas_and_mask() -> None:
    src = Image.new("RGB", (512, 512), color=(40, 80, 120))
    canvas, mask, size = prepare_outpaint_canvas_and_mask(src, expansion_pct=25)
    assert size == (640, 640)
    assert size[0] % 16 == 0 and size[1] % 16 == 0
    assert canvas.size == size
    assert mask.size == size
    # Center is unmasked (black=0), border is masked (white=255)
    assert mask.getpixel((320, 320)) == 0
    assert mask.getpixel((5, 5)) == 255

    with pytest.raises(ImageValidationError):
        prepare_outpaint_canvas_and_mask(src, expansion_pct=0)
