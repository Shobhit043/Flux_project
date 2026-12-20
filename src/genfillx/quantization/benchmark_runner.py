"""Controlled quantization benchmark runner, exporter, and report generator."""

from __future__ import annotations

import contextlib
import csv
import gc
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from genfillx.observability import get_logger
from genfillx.quantization.benchmark_configs import (
    BenchmarkConfig,
    QuantizationTier,
    TierBenchmarkResult,
    default_benchmark_tiers,
)
from genfillx.quantization.bitsandbytes import (
    BnbQuantSpec,
    build_diffusers_bnb_config,
    build_transformers_bnb_config,
)
from genfillx.quantization.hardware import (
    HardwareProfile,
    check_quantization_compatibility,
    probe_hardware,
)

logger = get_logger(__name__)


def _process_rss_gb() -> float:
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / (1024**3), 4)
    except Exception:
        return 0.0


def _gpu_utilization_pct() -> float | None:
    try:
        import torch

        if torch.cuda.is_available() and hasattr(torch.cuda, "utilization"):
            return float(torch.cuda.utilization(0))
    except Exception:
        pass
    return None


def _estimate_pipeline_weight_footprint_gb(pipe: Any) -> float:
    total_bytes = 0
    for attr in ("transformer", "text_encoder", "text_encoder_2", "vae"):
        module = getattr(pipe, attr, None)
        if module is None:
            continue
        for param in module.parameters():
            total_bytes += param.numel() * param.element_size()
        for buf in module.buffers():
            total_bytes += buf.numel() * buf.element_size()
    return round(total_bytes / (1024**3), 4)


def _load_pipeline_for_tier(
    tier: QuantizationTier,
    cfg: BenchmarkConfig,
    hf_token: str | None = None,
) -> Any:
    """Instantiate FluxPipeline for a specific quantization tier."""
    import torch

    dtype = getattr(torch, tier.compute_dtype)
    if "sana" in cfg.model_id.lower():
        from diffusers import SanaSprintPipeline
        from transformers import AutoModel, BitsAndBytesConfig

        if tier.name in ("bnb_int8", "bnb_nf4"):
            from accelerate import cpu_offload

            qcfg = (
                BitsAndBytesConfig(load_in_8bit=True)
                if tier.name == "bnb_int8"
                else BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=dtype,
                )
            )
            text_encoder = AutoModel.from_pretrained(
                cfg.model_id,
                subfolder="text_encoder",
                quantization_config=qcfg,
                dtype=dtype,
                cache_dir=cfg.cache_dir,
                token=hf_token,
            )
            pipe = SanaSprintPipeline.from_pretrained(
                cfg.model_id,
                text_encoder=text_encoder,
                dtype=dtype,
                cache_dir=cfg.cache_dir,
                token=hf_token,
            )
            if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling(tile_sample_min_width=512, tile_sample_min_height=512)
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            for comp_name in ("transformer", "vae"):
                comp = getattr(pipe, comp_name, None)
                if comp is not None:
                    if tier.use_cpu_offload:
                        cpu_offload(comp, execution_device="cuda")
                    else:
                        comp.to("cuda")
            return pipe
        pipe = SanaSprintPipeline.from_pretrained(
            cfg.model_id,
            dtype=dtype,
            cache_dir=cfg.cache_dir,
            token=hf_token,
        )
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling(tile_sample_min_width=512, tile_sample_min_height=512)
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()
        if tier.use_cpu_offload:
            pipe.enable_sequential_cpu_offload()
        else:
            pipe = pipe.to("cuda")
        return pipe

    from diffusers import FluxPipeline, FluxTransformer2DModel
    from transformers import T5EncoderModel

    if tier.name in ("fp16", "bf16"):
        pipe = FluxPipeline.from_pretrained(
            cfg.model_id,
            torch_dtype=dtype,
            cache_dir=cfg.cache_dir,
            token=hf_token,
        )
    elif tier.name in ("bnb_int8", "bnb_nf4"):
        mode = "int8" if tier.name == "bnb_int8" else "nf4"
        spec = BnbQuantSpec(mode=mode, double_quant=True, compute_dtype=tier.compute_dtype)
        transformer = FluxTransformer2DModel.from_pretrained(
            cfg.model_id,
            subfolder="transformer",
            quantization_config=build_diffusers_bnb_config(spec),
            torch_dtype=dtype,
            cache_dir=cfg.cache_dir,
            token=hf_token,
        )
        text_encoder_2 = T5EncoderModel.from_pretrained(
            cfg.model_id,
            subfolder="text_encoder_2",
            quantization_config=build_transformers_bnb_config(spec),
            torch_dtype=dtype,
            cache_dir=cfg.cache_dir,
            token=hf_token,
        )
        pipe = FluxPipeline.from_pretrained(
            cfg.model_id,
            transformer=transformer,
            text_encoder_2=text_encoder_2,
            torch_dtype=dtype,
            cache_dir=cfg.cache_dir,
            token=hf_token,
        )
    elif tier.name in ("torchao_int4", "torchao_fp8"):
        from diffusers import TorchAoConfig as DiffusersTorchAoConfig
        from diffusers.quantizers import PipelineQuantizationConfig
        from transformers import TorchAoConfig as TransformersTorchAoConfig

        ao_name = "int4_weight_only" if tier.name == "torchao_int4" else "float8_weight_only"
        quant_cfg = PipelineQuantizationConfig(
            quant_mapping={
                "transformer": DiffusersTorchAoConfig(ao_name),
                "text_encoder_2": TransformersTorchAoConfig(ao_name),
            }
        )
        pipe = FluxPipeline.from_pretrained(
            cfg.model_id,
            quantization_config=quant_cfg,
            torch_dtype=dtype,
            cache_dir=cfg.cache_dir,
            token=hf_token,
        )
    else:
        raise ValueError(f"Unsupported tier: {tier.name}")

    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        with contextlib.suppress(TypeError):
            pipe.vae.enable_tiling()

    if tier.use_cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        try:
            pipe = pipe.to("cuda")
        except Exception as exc:
            logger.warning("Pipeline .to('cuda') fallback for non-quantized modules: %s", exc)
            for comp_name in ("text_encoder", "vae"):
                comp = getattr(pipe, comp_name, None)
                if comp is not None:
                    comp.to(device="cuda", dtype=dtype)

    return pipe


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(round(pct * (len(sorted_vals) - 1)))
    return round(sorted_vals[idx], 4)


def run_tier_benchmark(
    tier: QuantizationTier,
    cfg: BenchmarkConfig,
    hardware: HardwareProfile,
    *,
    hf_token: str | None = None,
    output_image_dir: Path | None = None,
) -> TierBenchmarkResult:
    """Run a controlled benchmark for one quantization tier, never fabricating missing metrics."""
    compat = check_quantization_compatibility(
        tier.name,
        hardware,
        allow_cpu_offload=tier.use_cpu_offload,
    )
    if not compat.supported:
        logger.info("Skipping unsupported tier %s: %s", tier.name, compat.reason)
        return TierBenchmarkResult(
            tier=tier.name,
            status="unsupported",
            reason=compat.reason,
            model_id=cfg.model_id,
            device_name=hardware.device_name,
        )

    import torch

    pipe = None
    try:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        load_start = time.perf_counter()
        pipe = _load_pipeline_for_tier(tier, cfg, hf_token=hf_token)
        torch.cuda.synchronize()
        load_seconds = round(time.perf_counter() - load_start, 4)

        footprint_gb = _estimate_pipeline_weight_footprint_gb(pipe)

        call_extra: dict[str, Any] = {}
        if "sana" in cfg.model_id.lower() and (cfg.width < 1024 or cfg.height < 1024):
            call_extra["use_resolution_binning"] = False

        # Warmup iterations (excluded from latency summary)
        for w_idx in range(cfg.warmup_runs):
            generator = torch.Generator(device="cuda").manual_seed(cfg.seed + w_idx)
            _ = pipe(
                prompt=cfg.prompts[0],
                width=cfg.width,
                height=cfg.height,
                num_inference_steps=cfg.num_inference_steps,
                guidance_scale=cfg.guidance_scale,
                generator=generator,
                **call_extra,
            ).images[0]
            torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        latencies: list[float] = []
        gpu_utils: list[float] = []

        if output_image_dir is not None:
            tier_dir = output_image_dir / tier.name
            tier_dir.mkdir(parents=True, exist_ok=True)
        else:
            tier_dir = None

        for idx, prompt in enumerate(cfg.prompts):
            generator = torch.Generator(device="cuda").manual_seed(cfg.seed + idx)
            t0 = time.perf_counter()
            image = pipe(
                prompt=prompt,
                width=cfg.width,
                height=cfg.height,
                num_inference_steps=cfg.num_inference_steps,
                guidance_scale=cfg.guidance_scale,
                generator=generator,
                **call_extra,
            ).images[0]
            torch.cuda.synchronize()
            latencies.append(time.perf_counter() - t0)

            util = _gpu_utilization_pct()
            if util is not None:
                gpu_utils.append(util)

            if tier_dir is not None:
                image.save(tier_dir / f"sample_{idx:03d}.png")

        peak_alloc_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 4)
        peak_res_gb = round(torch.cuda.max_memory_reserved() / (1024**3), 4)
        ordered = sorted(latencies)
        avg_lat = round(statistics.fmean(ordered), 4)
        images_per_min = round(60.0 / avg_lat, 2) if avg_lat > 0 else 0.0

        return TierBenchmarkResult(
            tier=tier.name,
            status="completed",
            reason="ok",
            model_id=cfg.model_id,
            device_name=hardware.device_name,
            model_load_seconds=load_seconds,
            weight_footprint_gb=footprint_gb,
            peak_vram_allocated_gb=peak_alloc_gb,
            peak_vram_reserved_gb=peak_res_gb,
            avg_latency_seconds=avg_lat,
            p50_latency_seconds=_percentile(ordered, 0.50),
            p95_latency_seconds=_percentile(ordered, 0.95),
            images_per_minute=images_per_min,
            cpu_ram_rss_gb=_process_rss_gb(),
            gpu_utilization_pct=round(statistics.fmean(gpu_utils), 2) if gpu_utils else None,
            num_runs=len(latencies),
        )
    except Exception as exc:  # pragma: no cover - GPU runtime protection
        logger.exception("Benchmark failed for tier %s", tier.name)
        return TierBenchmarkResult(
            tier=tier.name,
            status="failed",
            reason=str(exc),
            model_id=cfg.model_id,
            device_name=hardware.device_name,
        )
    finally:
        if pipe is not None:
            del pipe
        gc.collect()
        if hardware.cuda_available:
            import torch

            torch.cuda.empty_cache()


def run_benchmark_suite(
    cfg: BenchmarkConfig,
    *,
    output_dir: str | Path = "benchmarks/results",
    hf_token: str | None = None,
    save_images: bool = False,
) -> dict[str, Any]:
    """Execute all configured tiers, save JSON/CSV/Markdown/charts, and return summary."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    hardware = probe_hardware()
    tiers_map = default_benchmark_tiers(allow_cpu_offload=cfg.allow_cpu_offload)

    results: list[TierBenchmarkResult] = []
    image_dir = out_path / "images" if save_images else None
    for tier_name in cfg.tiers:
        tier = tiers_map.get(tier_name)
        if tier is None:
            results.append(
                TierBenchmarkResult(
                    tier=tier_name,
                    status="unsupported",
                    reason=f"Unknown tier '{tier_name}'",
                    model_id=cfg.model_id,
                    device_name=hardware.device_name,
                )
            )
            continue
        results.append(
            run_tier_benchmark(
                tier,
                cfg,
                hardware,
                hf_token=hf_token,
                output_image_dir=image_dir,
            )
        )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hardware.to_dict(),
        "config": {
            "model_id": cfg.model_id,
            "width": cfg.width,
            "height": cfg.height,
            "num_inference_steps": cfg.num_inference_steps,
            "guidance_scale": cfg.guidance_scale,
            "seed": cfg.seed,
            "num_prompts": len(cfg.prompts),
            "allow_cpu_offload": cfg.allow_cpu_offload,
        },
        "results": [r.to_dict() for r in results],
    }

    export_benchmark_artifacts(report, results, out_path)
    return report


def format_markdown_table(results: list[TierBenchmarkResult]) -> str:
    """Render benchmark results as a GitHub-flavored Markdown comparison table."""
    headers = [
        (
            "| Tier | Status | Load (s) | Footprint (GB) | Peak Alloc (GB) | "
            "Peak Reserved (GB) | Avg (s) | p50 (s) | p95 (s) | Img/min | Notes |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    rows: list[str] = []
    for r in results:

        def _fmt(val: float | None) -> str:
            return f"{val:.2f}" if val is not None else "N/A"

        rows.append(
            f"| `{r.tier}` | {r.status} | {_fmt(r.model_load_seconds)} | "
            f"{_fmt(r.weight_footprint_gb)} | {_fmt(r.peak_vram_allocated_gb)} | "
            f"{_fmt(r.peak_vram_reserved_gb)} | {_fmt(r.avg_latency_seconds)} | "
            f"{_fmt(r.p50_latency_seconds)} | {_fmt(r.p95_latency_seconds)} | "
            f"{_fmt(r.images_per_minute)} | {r.reason} |"
        )
    return "\n".join(headers + rows)


def generate_benchmark_charts(results: list[TierBenchmarkResult], output_dir: Path) -> Path | None:
    """Generate side-by-side VRAM and latency bar charts if completed results exist."""
    completed = [r for r in results if r.status == "completed"]
    if not completed:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    tiers = [r.tier for r in completed]
    vram_alloc = [r.peak_vram_allocated_gb or 0.0 for r in completed]
    avg_lat = [r.avg_latency_seconds or 0.0 for r in completed]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.bar(tiers, vram_alloc, color="#4A90E2")
    ax1.set_title("Peak GPU VRAM Allocated (GB)")
    ax1.set_ylabel("GB")
    ax1.tick_params(axis="x", rotation=25)

    ax2.bar(tiers, avg_lat, color="#50B88E")
    ax2.set_title("Average Inference Latency (s)")
    ax2.set_ylabel("Seconds")
    ax2.tick_params(axis="x", rotation=25)

    fig.tight_layout()
    chart_path = output_dir / "quantization_benchmark_chart.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)
    return chart_path


def export_benchmark_artifacts(
    report: dict[str, Any],
    results: list[TierBenchmarkResult],
    output_dir: Path,
) -> None:
    """Write JSON, CSV, Markdown table, and optional PNG chart."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark_results.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    csv_path = output_dir / "benchmark_results.csv"
    fieldnames = list(TierBenchmarkResult(tier="x", status="y").to_dict().keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r.to_dict())

    md_content = (
        "# Quantization Benchmark Results\n\n"
        f"- Generated (UTC): `{report['generated_at_utc']}`\n"
        f"- Device: `{report['hardware'].get('device_name')}`\n"
        f"- Compute Capability: `{report['hardware'].get('compute_capability')}`\n"
        f"- Total VRAM (GB): `{report['hardware'].get('total_vram_gb')}`\n\n"
        + format_markdown_table(results)
        + "\n"
    )
    (output_dir / "benchmark_summary.md").write_text(md_content, encoding="utf-8")
    generate_benchmark_charts(results, output_dir)
