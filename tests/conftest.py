"""Shared pytest fixtures for mocked GenFillX testing (no GPU or HF downloads required)."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from genfillx.api.main import create_app
from genfillx.config import Settings
from genfillx.utils.images import encode_image_base64


class FakeFluxPipeline:
    """Lightweight deterministic mock of FluxPipeline / FluxFillPipeline."""

    def __init__(self, mode: str, delay_seconds: float = 0.0, should_fail: bool = False) -> None:
        self.mode = mode
        self.delay_seconds = delay_seconds
        self.should_fail = should_fail
        self.calls: list[dict[str, Any]] = []
        self._active_calls = 0
        self.max_concurrent_calls = 0
        self._lock = threading.Lock()

    def __call__(self, **kwargs: Any) -> Any:
        with self._lock:
            self._active_calls += 1
            self.max_concurrent_calls = max(self.max_concurrent_calls, self._active_calls)
        try:
            if self.delay_seconds > 0:
                time.sleep(self.delay_seconds)
            if self.should_fail:
                raise RuntimeError("Simulated GPU inference failure")
            self.calls.append(kwargs)
            width = int(kwargs.get("width", 512))
            height = int(kwargs.get("height", 512))
            color = (30, 144, 255) if self.mode == "generation" else (46, 204, 113)
            img = Image.new("RGB", (width, height), color=color)
            return type("FakeOutput", (), {"images": [img]})()
        finally:
            with self._lock:
                self._active_calls -= 1


def make_png_b64(
    width: int = 256,
    height: int = 256,
    color: tuple[int, int, int] = (120, 180, 220),
) -> str:
    img = Image.new("RGB", (width, height), color=color)
    return encode_image_base64(img, "PNG")


def make_mask_b64(width: int = 256, height: int = 256, fill: int = 255) -> str:
    mask = Image.new("L", (width, height), color=fill)
    return encode_image_base64(mask, "PNG")


@pytest.fixture
def base_settings() -> Settings:
    return Settings(
        api_key=None,
        max_queue_size=4,
        job_timeout_seconds=10.0,
        min_dimension=256,
        max_width=1024,
        max_height=1024,
        max_steps=30,
        allow_cpu_fallback=True,
        log_format="text",
    )


@pytest.fixture
def fake_loader():
    created: dict[str, FakeFluxPipeline] = {}

    def _loader(model_key: str, _settings: Settings) -> FakeFluxPipeline:
        pipe = FakeFluxPipeline(mode=model_key)
        created[model_key] = pipe
        return pipe

    _loader.created = created  # type: ignore[attr-defined]
    return _loader


@pytest.fixture
def api_client(base_settings: Settings, fake_loader):
    app = create_app(settings=base_settings, loader_fn=fake_loader)
    with TestClient(app) as client:
        yield client
