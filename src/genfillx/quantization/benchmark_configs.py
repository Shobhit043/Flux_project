"""Quantization benchmark configurations and result schemas."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class QuantizationTier:
    """Definition of a single precision/quantization benchmark configuration."""

    name: str
    description: str
    compute_dtype: str = "float16"
    use_cpu_offload: bool = False


@dataclass
class BenchmarkConfig:
    """Controlled parameters shared identically across all benchmarked tiers."""

    model_id: str = "black-forest-labs/FLUX.1-schnell"
    prompts: list[str] = field(
        default_factory=lambda: [
            "A glowing crystal forest under a violet sky, bioluminescent trees, ultra-detailed",
            "A futuristic cyberpunk city at night, neon reflections on wet asphalt, cinematic",
            "A realistic golden retriever sitting in a sunlit meadow, shallow depth of field",
            "A ceramic coffee mug on a wooden desk beside a notebook, soft morning light",
            "A serene mountain lake reflecting snow-capped peaks under an overcast sky",
        ]
    )
    seed: int = 42
    width: int = 512
    height: int = 512
    num_inference_steps: int = 4
    guidance_scale: float = 0.0
    warmup_runs: int = 1
    allow_cpu_offload: bool = False
    cache_dir: str = "./hf_cache"
    tiers: list[str] = field(
        default_factory=lambda: [
            "fp16",
            "bf16",
            "bnb_int8",
            "bnb_nf4",
            "torchao_int4",
            "torchao_fp8",
        ]
    )


@dataclass
class TierBenchmarkResult:
    """Measured telemetry for one quantization tier (never fabricated)."""

    tier: str
    status: str  # "completed", "unsupported", or "failed"
    reason: str = ""
    model_id: str = ""
    device_name: str = ""
    model_load_seconds: float | None = None
    weight_footprint_gb: float | None = None
    peak_vram_allocated_gb: float | None = None
    peak_vram_reserved_gb: float | None = None
    avg_latency_seconds: float | None = None
    p50_latency_seconds: float | None = None
    p95_latency_seconds: float | None = None
    images_per_minute: float | None = None
    cpu_ram_rss_gb: float | None = None
    gpu_utilization_pct: float | None = None
    num_runs: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_benchmark_tiers(allow_cpu_offload: bool = False) -> dict[str, QuantizationTier]:
    """Return the canonical quantization tiers supported by the benchmark harness."""
    return {
        "fp16": QuantizationTier(
            name="fp16",
            description="FP16 baseline",
            compute_dtype="float16",
            use_cpu_offload=allow_cpu_offload,
        ),
        "bf16": QuantizationTier(
            name="bf16",
            description="BF16 baseline (Ampere+)",
            compute_dtype="bfloat16",
            use_cpu_offload=allow_cpu_offload,
        ),
        "bnb_int8": QuantizationTier(
            name="bnb_int8",
            description="bitsandbytes LLM.int8() weight quantization",
            compute_dtype="float16",
            use_cpu_offload=allow_cpu_offload,
        ),
        "bnb_nf4": QuantizationTier(
            name="bnb_nf4",
            description="bitsandbytes 4-bit NF4 with double quantization",
            compute_dtype="float16",
            use_cpu_offload=allow_cpu_offload,
        ),
        "torchao_int4": QuantizationTier(
            name="torchao_int4",
            description="torchao INT4 weight-only quantization",
            compute_dtype="bfloat16",
            use_cpu_offload=allow_cpu_offload,
        ),
        "torchao_fp8": QuantizationTier(
            name="torchao_fp8",
            description="torchao FP8 weight-only quantization (Ada/Hopper sm_89+)",
            compute_dtype="bfloat16",
            use_cpu_offload=allow_cpu_offload,
        ),
    }
