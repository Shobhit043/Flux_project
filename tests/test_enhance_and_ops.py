"""Tests for image enhancement, upscaling, filters, format export, and mask feathering."""

from __future__ import annotations

from fastapi.testclient import TestClient
from PIL import Image
from tests.conftest import make_png_b64

from genfillx.utils.image_ops import EnhancementOptions, enhance_image
from genfillx.utils.images import decode_image_base64, feather_mask


def test_enhance_image_upscale_filters_and_formats() -> None:
    src = Image.new("RGB", (64, 64), color=(100, 140, 180))

    encoded_2x, meta_2x = enhance_image(
        src,
        EnhancementOptions(
            upscale_factor=2,
            brightness=1.1,
            contrast=1.1,
            saturation=1.2,
            sharpness=1.1,
            auto_contrast=True,
            filter_preset="cinematic",
            output_format="PNG",
        ),
    )
    assert meta_2x["width"] == 128
    assert meta_2x["height"] == 128
    assert meta_2x["format"] == "PNG"
    assert decode_image_base64(encoded_2x).size == (128, 128)

    for preset in ("warm_vintage", "cool_noir", "bw_high_contrast", "soft_pastel", "vivid_pop"):
        _, meta = enhance_image(
            src,
            EnhancementOptions(filter_preset=preset, output_format="WEBP", quality=80),
        )
        assert meta["format"] == "WEBP"
        assert meta["size_bytes"] > 0


def test_feather_mask_softens_edges() -> None:
    mask = Image.new("L", (64, 64), color=0)
    for x in range(20, 44):
        for y in range(20, 44):
            mask.putpixel((x, y), 255)

    assert feather_mask(mask, blur_radius=0).getpixel((19, 32)) == 0
    feathered = feather_mask(mask, blur_radius=4)
    assert 0 < feathered.getpixel((19, 32)) < 255


def test_enhance_endpoint(api_client: TestClient) -> None:
    resp = api_client.post(
        "/enhance",
        json={
            "image": make_png_b64(128, 128),
            "upscale_factor": 2,
            "filter_preset": "vivid_pop",
            "output_format": "JPEG",
            "quality": 85,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["width"] == 256
    assert body["height"] == 256
    assert body["format"] == "JPEG"
    assert decode_image_base64(body["image"]).size == (256, 256)

    bad = api_client.post(
        "/enhance",
        json={"image": make_png_b64(64, 64), "upscale_factor": 3},
    )
    assert bad.status_code == 422
