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


def test_run_text_to_image_sets_true_cfg_for_flux_negative_prompt() -> None:
    captured: list[dict] = []

    class FluxLikePipe:
        def __call__(
            self,
            prompt,
            negative_prompt=None,
            true_cfg_scale=1.0,
            num_inference_steps=28,
            height=512,
            width=512,
            guidance_scale=3.5,
            generator=None,
        ):
            captured.append(
                {
                    "negative_prompt": negative_prompt,
                    "true_cfg_scale": true_cfg_scale,
                    "guidance_scale": guidance_scale,
                }
            )
            return type("Out", (), {"images": [Image.new("RGB", (width, height))]})()

    run_text_to_image(
        FluxLikePipe(),
        prompt="a lantern",
        negative_prompt="lowres, blurry",
        steps=20,
        width=512,
        height=512,
        guidance_scale=3.5,
    )
    assert captured[0]["negative_prompt"] == "lowres, blurry"
    assert captured[0]["true_cfg_scale"] == 3.5


def test_finalize_flux_pipeline_and_unload_hooks() -> None:
    events: list[str] = []

    class FakeComp:
        def __init__(self, name: str) -> None:
            self.name = name

        def enable_tiling(self) -> None:
            events.append(f"{self.name}:tiling")

        def to(self, device=None, dtype=None) -> None:
            events.append(f"{self.name}:to:{device}")

    class FakeFluxPipe:
        def __init__(self) -> None:
            self.vae = FakeComp("vae")
            self.text_encoder = FakeComp("text_encoder")

        def enable_vae_slicing(self) -> None:
            events.append("pipe:vae_slicing")

        def enable_attention_slicing(self, _mode: str) -> None:
            events.append("pipe:attn_slicing")

        def to(self, device: str):
            events.append(f"pipe:to:{device}")
            if device == "cuda":
                raise ValueError("simulated bnb .to refusal")
            return self

        def maybe_free_model_hooks(self) -> None:
            events.append("pipe:free_hooks")

        def remove_all_hooks(self) -> None:
            events.append("pipe:remove_hooks")

    settings = Settings(low_vram_mode="false", allow_cpu_fallback=True)
    pipe = ModelManager._finalize_flux_pipeline(FakeFluxPipe(), settings, "cuda", "float16")
    assert "pipe:vae_slicing" in events
    assert "vae:tiling" in events
    assert "pipe:attn_slicing" in events
    assert "text_encoder:to:cuda" in events
    assert "vae:to:cuda" in events

    mgr = ModelManager(settings=settings, loader_fn=lambda _k, _s: pipe)
    mgr.ensure_loaded("generation")
    mgr.unload_model()
    assert "pipe:free_hooks" in events
    assert "pipe:remove_hooks" in events
