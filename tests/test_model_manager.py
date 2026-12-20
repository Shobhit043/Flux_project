"""Unit tests for centralized FLUX ModelManager lifecycle and VRAM safeguards."""

from __future__ import annotations

from PIL import Image

from genfillx.config import Settings
from genfillx.models.flux_generation import run_text_to_image
from genfillx.models.model_manager import (
    InsufficientVRAMError,
    ModelLoadError,
    ModelManager,
)
from genfillx.observability import MetricsRegistry


def test_model_manager_lazy_load_and_switch_unloading() -> None:
    settings = Settings(unload_on_switch=True, allow_cpu_fallback=True)
    metrics = MetricsRegistry()
    load_calls: list[str] = []

    def loader(model_key: str, _cfg: Settings):
        load_calls.append(model_key)
        return {"model": model_key}

    mgr = ModelManager(settings=settings, metrics=metrics, loader_fn=loader)
    assert mgr.active_model is None

    # First load
    gen_pipe = mgr.ensure_loaded("generation")
    assert gen_pipe == {"model": "generation"}
    assert mgr.active_model == "generation"
    assert mgr.is_loaded("generation")

    # Repeated request avoids reloading
    assert mgr.ensure_loaded("generation") == {"model": "generation"}
    assert load_calls == ["generation"]

    # Switching unloads generation before loading inpainting
    inp_pipe = mgr.ensure_loaded("inpainting")
    assert inp_pipe == {"model": "inpainting"}
    assert mgr.active_model == "inpainting"
    assert not mgr.is_loaded("generation")
    assert mgr.is_loaded("inpainting")
    assert load_calls == ["generation", "inpainting"]

    mgr.unload_model()
    assert mgr.active_model is None
    assert not mgr.is_loaded("inpainting")


def test_model_manager_handles_insufficient_vram_and_oom(monkeypatch) -> None:
    settings = Settings(min_free_vram_gb=4.0, allow_cpu_fallback=True)
    mgr = ModelManager(settings=settings, loader_fn=lambda k, s: {"k": k})

    monkeypatch.setattr(mgr, "_free_vram_gb", lambda: 1.2)
    try:
        mgr.ensure_loaded("generation")
        raise AssertionError("Expected InsufficientVRAMError")
    except InsufficientVRAMError as exc:
        assert "1.20 GB" in str(exc)

    def oom_loader(_k: str, _s: Settings):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")

    mgr2 = ModelManager(settings=Settings(allow_cpu_fallback=True), loader_fn=oom_loader)
    try:
        mgr2.ensure_loaded("generation")
        raise AssertionError("Expected InsufficientVRAMError on OOM")
    except InsufficientVRAMError:
        pass

    def bad_loader(_k: str, _s: Settings):
        raise ValueError("Missing repo")

    mgr3 = ModelManager(settings=Settings(allow_cpu_fallback=True), loader_fn=bad_loader)
    try:
        mgr3.ensure_loaded("generation")
        raise AssertionError("Expected ModelLoadError")
    except ModelLoadError:
        pass


def test_run_text_to_image_respects_pipeline_signature() -> None:
    seen: list[dict] = []

    class SanaLikePipe:
        def __call__(
            self,
            prompt,
            num_inference_steps=2,
            height=512,
            width=512,
            guidance_scale=4.5,
            generator=None,
        ):
            seen.append(
                {
                    "prompt": prompt,
                    "steps": num_inference_steps,
                    "guidance_scale": guidance_scale,
                }
            )
            return type("Out", (), {"images": [Image.new("RGB", (width, height))]})()

    img = run_text_to_image(
        SanaLikePipe(),
        prompt="a fox in snow",
        negative_prompt="blurry",
        steps=2,
        width=512,
        height=512,
        guidance_scale=4.5,
    )
    assert img.size == (512, 512)
    assert seen[0]["steps"] == 2
    assert seen[0]["guidance_scale"] == 4.5
