"""Centralized GPU-aware model lifecycle manager supporting Sana-Sprint 0.6B, SD 1.5, and FLUX."""

from __future__ import annotations

import contextlib
import gc
import threading
import time
from collections.abc import Callable
from typing import Any, Literal

from genfillx.config import Settings
from genfillx.observability import MetricsRegistry, get_logger

logger = get_logger(__name__)

ModelKey = Literal["generation", "inpainting"]


class ModelLoadError(RuntimeError):
    """Raised when a diffusion pipeline fails to load."""


class InsufficientVRAMError(ModelLoadError):
    """Raised when available GPU memory is below the configured safety threshold."""


class ModelManager:
    """Loads image pipelines on demand, enforces single-model residency on constrained GPUs,
    applies low-VRAM offloading/tiling on <=8 GB cards, and prevents redundant reloads.
    """

    def __init__(
        self,
        settings: Settings,
        metrics: MetricsRegistry | None = None,
        loader_fn: Callable[[ModelKey, Settings], Any] | None = None,
    ) -> None:
        self._settings = settings
        self._metrics = metrics
        self._loader_fn = loader_fn or self._default_load_pipeline
        self._lock = threading.RLock()
        self._loaded_models: dict[ModelKey, Any] = {}
        self._active_model: ModelKey | None = None

    @property
    def active_model(self) -> ModelKey | None:
        with self._lock:
            return self._active_model

    def is_loaded(self, model_key: ModelKey) -> bool:
        with self._lock:
            return model_key in self._loaded_models

    def resolve_device(self) -> str:
        """Resolve runtime device ('cuda' or 'cpu') safely."""
        if self._settings.device != "auto":
            return self._settings.device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def get_gpu_memory_stats(self) -> dict[str, Any]:
        """Return current GPU memory telemetry; safe on CPU-only hosts."""
        try:
            import torch

            if not torch.cuda.is_available():
                return {"available": False, "device": "cpu"}

            props = torch.cuda.get_device_properties(0)
            total_mb = round(props.total_memory / (1024**2), 2)
            allocated_mb = round(torch.cuda.memory_allocated(0) / (1024**2), 2)
            reserved_mb = round(torch.cuda.memory_reserved(0) / (1024**2), 2)
            free_bytes, _ = torch.cuda.mem_get_info(0)
            free_mb = round(free_bytes / (1024**2), 2)
            utilization_pct = round((allocated_mb / total_mb) * 100.0, 2) if total_mb > 0 else 0.0
            return {
                "available": True,
                "device_name": str(props.name),
                "total_mb": total_mb,
                "allocated_mb": allocated_mb,
                "reserved_mb": reserved_mb,
                "free_mb": free_mb,
                "utilization_pct": utilization_pct,
            }
        except Exception as exc:
            return {"available": False, "error": str(exc)}

    def _free_vram_gb(self) -> float | None:
        stats = self.get_gpu_memory_stats()
        if not stats.get("available"):
            return None
        free_mb = stats.get("free_mb")
        return round(float(free_mb) / 1024.0, 3) if free_mb is not None else None

    def unload_model(self, model_key: ModelKey | None = None) -> None:
        """Unload a specific model (or all loaded models) and reclaim GPU VRAM."""
        with self._lock:
            keys = [model_key] if model_key is not None else list(self._loaded_models.keys())
            removed = False
            for key in keys:
                pipe = self._loaded_models.pop(key, None)
                if pipe is not None:
                    removed = True
                    if hasattr(pipe, "maybe_free_model_hooks"):
                        with contextlib.suppress(Exception):
                            pipe.maybe_free_model_hooks()
                    if hasattr(pipe, "remove_all_hooks"):
                        with contextlib.suppress(Exception):
                            pipe.remove_all_hooks()
                    del pipe
                if self._active_model == key:
                    self._active_model = None

            if removed:
                gc.collect()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.ipc_collect()
                except ImportError:
                    pass
                if self._metrics is not None:
                    self._metrics.set_active_model(self._active_model)
                logger.info(
                    "Unloaded model(s)",
                    extra={"extra_fields": {"unloaded": keys, "active_model": self._active_model}},
                )

    def ensure_loaded(self, model_key: ModelKey) -> Any:
        """Return the requested pipeline, loading on demand and unloading peers if needed."""
        with self._lock:
            if model_key in self._loaded_models:
                self._active_model = model_key
                if self._metrics is not None:
                    self._metrics.set_active_model(model_key)
                return self._loaded_models[model_key]

            if self._settings.unload_on_switch and self._loaded_models:
                logger.info(
                    "Switching active model; unloading existing model(s) to preserve VRAM",
                    extra={
                        "extra_fields": {
                            "requested": model_key,
                            "currently_loaded": list(self._loaded_models.keys()),
                        }
                    },
                )
                self.unload_model()

            device = self.resolve_device()
            if (
                device == "cpu"
                and not self._settings.allow_cpu_fallback
                and self._loader_fn == self._default_load_pipeline
            ):
                raise ModelLoadError(
                    "No CUDA GPU available and GENFILLX_ALLOW_CPU_FALLBACK is false."
                )

            free_gb = self._free_vram_gb()
            if free_gb is not None and free_gb < self._settings.min_free_vram_gb:
                raise InsufficientVRAMError(
                    f"Insufficient free GPU memory ({free_gb:.2f} GB < "
                    f"{self._settings.min_free_vram_gb:.2f} GB required) to load '{model_key}'."
                )

            start = time.perf_counter()
            try:
                pipeline = self._loader_fn(model_key, self._settings)
            except InsufficientVRAMError:
                raise
            except Exception as exc:
                msg = str(exc)
                if "out of memory" in msg.lower():
                    gc.collect()
                    try:
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except ImportError:
                        pass
                    raise InsufficientVRAMError(
                        f"CUDA out of memory while loading '{model_key}': {msg}"
                    ) from exc
                raise ModelLoadError(f"Failed to load '{model_key}' pipeline: {msg}") from exc

            elapsed = time.perf_counter() - start
            self._loaded_models[model_key] = pipeline
            self._active_model = model_key
            if self._metrics is not None:
                self._metrics.record_model_load(model_key, elapsed)

            logger.info(
                "Loaded inference pipeline",
                extra={
                    "extra_fields": {
                        "model_key": model_key,
                        "load_seconds": round(elapsed, 3),
                        "device": device,
                    }
                },
            )
            return pipeline

    @staticmethod
    def _resolve_torch_dtype(settings: Settings, device: str) -> Any:
        import torch

        if settings.torch_dtype != "auto":
            return getattr(torch, settings.torch_dtype)
        if device == "cuda" and torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            return torch.bfloat16 if major >= 8 else torch.float16
        return torch.float16 if device == "cuda" else torch.float32

    @staticmethod
    def _should_use_low_vram(settings: Settings, device: str) -> tuple[bool, float]:
        if device != "cuda":
            return False, 0.0
        import torch

        total_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        if settings.low_vram_mode == "true":
            return True, total_gb
        if settings.low_vram_mode == "false":
            return False, total_gb
        return total_gb <= 8.5, total_gb

    @classmethod
    def _apply_low_vram_optimizations(
        cls,
        pipe: Any,
        settings: Settings,
        device: str,
        *,
        quantized_text_encoder: bool = False,
    ) -> Any:
        low_vram, total_gb = cls._should_use_low_vram(settings, device)
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            try:
                pipe.vae.enable_tiling(tile_sample_min_width=512, tile_sample_min_height=512)
            except TypeError:
                pipe.vae.enable_tiling()
        elif hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing("auto")

        if low_vram:
            if quantized_text_encoder:
                # 4-bit/8-bit bitsandbytes text_encoder stays on CUDA (~1.5 GB);
                # offload transformer and VAE separately to avoid meta-tensor hook errors.
                from accelerate import cpu_offload

                for component_name in ("transformer", "vae"):
                    comp = getattr(pipe, component_name, None)
                    if comp is not None:
                        cpu_offload(comp, execution_device="cuda")
                return pipe

            if total_gb <= 4.5 and hasattr(pipe, "enable_sequential_cpu_offload"):
                pipe.enable_sequential_cpu_offload()
            elif hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            else:
                pipe = pipe.to(device)
            return pipe

        if quantized_text_encoder:
            for component_name in ("transformer", "vae"):
                comp = getattr(pipe, component_name, None)
                if comp is not None:
                    comp.to(device)
            return pipe
        return pipe.to(device)

    @classmethod
    def _default_load_pipeline(cls, model_key: ModelKey, settings: Settings) -> Any:
        """Load Sana-Sprint 0.6B, SD 1.5 Inpainting, or FLUX pipelines."""
        import torch

        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            if major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True

        device = (
            "cuda"
            if (settings.device == "auto" and torch.cuda.is_available())
            else (settings.device if settings.device != "auto" else "cpu")
        )
        dtype = cls._resolve_torch_dtype(settings, device)

        if model_key == "generation" and settings.generation_backend == "sana_sprint":
            return cls._load_sana_sprint(settings, device, dtype)

        if model_key == "inpainting" and settings.inpaint_backend == "sd_inpaint":
            return cls._load_sd_inpaint(settings, device, dtype)

        return cls._load_flux_pipeline(model_key, settings, device, dtype)

    @classmethod
    def _load_sana_sprint(cls, settings: Settings, device: str, dtype: Any) -> Any:
        from diffusers import SanaSprintPipeline

        load_kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "cache_dir": settings.cache_dir,
        }
        if settings.hf_token:
            load_kwargs["token"] = settings.hf_token

        quantized_te = False
        # Quantize Gemma-2-2B-IT text_encoder when bitsandbytes is enabled on constrained GPUs/RAM.
        if device == "cuda" and settings.quantization_mode in ("bnb_nf4", "bnb_int8"):
            try:
                from transformers import AutoModel, BitsAndBytesConfig

                quant_cfg = (
                    BitsAndBytesConfig(load_in_8bit=True)
                    if settings.quantization_mode == "bnb_int8"
                    else BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=dtype,
                    )
                )
                text_encoder = AutoModel.from_pretrained(
                    settings.generation_model_id,
                    subfolder="text_encoder",
                    quantization_config=quant_cfg,
                    dtype=dtype,
                    cache_dir=settings.cache_dir,
                    token=settings.hf_token,
                )
                load_kwargs["text_encoder"] = text_encoder
                quantized_te = True
            except Exception as exc:
                logger.warning("Proceeding without quantized Sana text_encoder: %s", exc)

        pipe = SanaSprintPipeline.from_pretrained(settings.generation_model_id, **load_kwargs)
        return cls._apply_low_vram_optimizations(
            pipe,
            settings,
            device,
            quantized_text_encoder=quantized_te,
        )

    @classmethod
    def _load_sd_inpaint(cls, settings: Settings, device: str, dtype: Any) -> Any:
        # SD 1.5 prefers float16 on CUDA for VRAM savings and compatibility.
        import torch
        from diffusers import AutoPipelineForInpainting

        sd_dtype = torch.float16 if device == "cuda" else dtype
        load_kwargs: dict[str, Any] = {
            "torch_dtype": sd_dtype,
            "cache_dir": settings.cache_dir,
        }
        if settings.hf_token:
            load_kwargs["token"] = settings.hf_token

        pipe = AutoPipelineForInpainting.from_pretrained(settings.inpaint_model_id, **load_kwargs)
        return cls._apply_low_vram_optimizations(pipe, settings, device)

    @classmethod
    def _enable_memory_saving_hooks(cls, pipe: Any) -> None:
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            try:
                pipe.vae.enable_tiling(tile_sample_min_width=512, tile_sample_min_height=512)
            except TypeError:
                pipe.vae.enable_tiling()
        elif hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
        if hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing("auto")

    @classmethod
    def _finalize_flux_pipeline(
        cls,
        pipe: Any,
        settings: Settings,
        device: str,
        dtype: Any,
    ) -> Any:
        cls._enable_memory_saving_hooks(pipe)
        low_vram, _ = cls._should_use_low_vram(settings, device)
        if low_vram and hasattr(pipe, "enable_model_cpu_offload"):
            try:
                pipe.enable_model_cpu_offload()
                return pipe
            except Exception as exc:
                logger.warning("Model CPU offload unavailable, falling back to %s: %s", device, exc)

        try:
            return pipe.to(device)
        except Exception as exc:
            # Older bitsandbytes builds reject pipeline-level .to() when 4/8-bit modules exist;
            # move remaining non-quantized components (text_encoder, vae) explicitly.
            logger.warning("Pipeline .to(%s) fallback for non-quantized modules: %s", device, exc)
            for comp_name in ("text_encoder", "vae"):
                comp = getattr(pipe, comp_name, None)
                if comp is not None:
                    comp.to(device=device, dtype=dtype)
            return pipe

    @classmethod
    def _load_flux_pipeline(
        cls,
        model_key: ModelKey,
        settings: Settings,
        device: str,
        dtype: Any,
    ) -> Any:
        from diffusers import FluxFillPipeline, FluxPipeline

        model_id = (
            settings.generation_model_id if model_key == "generation" else settings.inpaint_model_id
        )
        pipeline_cls = FluxPipeline if model_key == "generation" else FluxFillPipeline

        load_kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "cache_dir": settings.cache_dir,
        }
        if settings.hf_token:
            load_kwargs["token"] = settings.hf_token

        if (
            settings.quantization_mode == "prequantized"
            or "fp4" in model_id.lower()
            or "4bit" in model_id.lower()
        ):
            pipe = pipeline_cls.from_pretrained(model_id, **load_kwargs)
            return cls._finalize_flux_pipeline(pipe, settings, device, dtype)

        if settings.quantization_mode in ("bnb_nf4", "bnb_int8"):
            from diffusers import FluxTransformer2DModel
            from transformers import T5EncoderModel

            from genfillx.quantization.bitsandbytes import (
                BnbQuantSpec,
                build_diffusers_bnb_config,
                build_transformers_bnb_config,
            )

            mode = "int8" if settings.quantization_mode == "bnb_int8" else "nf4"
            spec = BnbQuantSpec(
                mode=mode,
                double_quant=True,
                compute_dtype="bfloat16" if str(dtype).endswith("bfloat16") else "float16",
            )
            transformer = FluxTransformer2DModel.from_pretrained(
                model_id,
                subfolder="transformer",
                quantization_config=build_diffusers_bnb_config(spec),
                **load_kwargs,
            )
            text_encoder_2 = T5EncoderModel.from_pretrained(
                model_id,
                subfolder="text_encoder_2",
                quantization_config=build_transformers_bnb_config(spec),
                **load_kwargs,
            )
            pipe = pipeline_cls.from_pretrained(
                model_id,
                transformer=transformer,
                text_encoder_2=text_encoder_2,
                **load_kwargs,
            )
            return cls._finalize_flux_pipeline(pipe, settings, device, dtype)

        if settings.quantization_mode in ("torchao_int4", "torchao_fp8"):
            from diffusers import TorchAoConfig as DiffusersTorchAoConfig
            from diffusers.quantizers import PipelineQuantizationConfig
            from transformers import TorchAoConfig as TransformersTorchAoConfig

            ao_name = (
                "int4_weight_only"
                if settings.quantization_mode == "torchao_int4"
                else "float8_weight_only"
            )
            load_kwargs["quantization_config"] = PipelineQuantizationConfig(
                quant_mapping={
                    "transformer": DiffusersTorchAoConfig(ao_name),
                    "text_encoder_2": TransformersTorchAoConfig(ao_name),
                }
            )
            pipe = pipeline_cls.from_pretrained(model_id, **load_kwargs)
            return cls._finalize_flux_pipeline(pipe, settings, device, dtype)

        pipe = pipeline_cls.from_pretrained(model_id, **load_kwargs)
        return cls._finalize_flux_pipeline(pipe, settings, device, dtype)
