"""Unit tests for hardware compatibility checks, benchmark exports, and evaluation tools."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from genfillx.evaluation.benchmark import (
    create_comparison_grid,
    evaluate_tier_outputs,
    export_evaluation_report,
    load_eval_prompts,
)
from genfillx.evaluation.metrics import InpaintingEvaluator
from genfillx.quantization.benchmark_configs import TierBenchmarkResult
from genfillx.quantization.benchmark_runner import export_benchmark_artifacts, format_markdown_table
from genfillx.quantization.hardware import HardwareProfile, check_quantization_compatibility


def test_hardware_compatibility_matrix_t4_vs_ada() -> None:
    t4 = HardwareProfile(
        cuda_available=True,
        device_name="Tesla T4",
        compute_capability=(7, 5),
        total_vram_gb=14.74,
        cpu_ram_gb=12.7,
        python_version="3.11.0",
        has_torch=True,
        has_diffusers=True,
        has_transformers=True,
        has_bitsandbytes=True,
        has_torchao=True,
        has_psutil=True,
    )
    assert check_quantization_compatibility("bnb_nf4", t4).supported is True
    assert check_quantization_compatibility("torchao_fp8", t4).supported is False
    assert check_quantization_compatibility("torchao_int4", t4).supported is False
    assert check_quantization_compatibility("fp16", t4, allow_cpu_offload=False).supported is False
    assert check_quantization_compatibility("fp16", t4, allow_cpu_offload=True).supported is True

    ada = HardwareProfile(
        cuda_available=True,
        device_name="NVIDIA RTX 4090",
        compute_capability=(8, 9),
        total_vram_gb=24.0,
        cpu_ram_gb=64.0,
        python_version="3.11.0",
        has_torch=True,
        has_diffusers=True,
        has_transformers=True,
        has_bitsandbytes=True,
        has_torchao=True,
        has_psutil=True,
    )
    assert check_quantization_compatibility("torchao_fp8", ada).supported is True
    assert check_quantization_compatibility("bf16", ada).supported is True


def test_benchmark_artifact_export_never_fabricates(tmp_path: Path) -> None:
    results = [
        TierBenchmarkResult(
            tier="bnb_nf4",
            status="completed",
            reason="ok",
            model_load_seconds=12.5,
            weight_footprint_gb=9.4,
            peak_vram_allocated_gb=11.8,
            peak_vram_reserved_gb=12.6,
            avg_latency_seconds=4.2,
            p50_latency_seconds=4.1,
            p95_latency_seconds=4.6,
            images_per_minute=14.29,
            num_runs=5,
        ),
        TierBenchmarkResult(
            tier="torchao_fp8",
            status="unsupported",
            reason="Requires sm_89+",
        ),
    ]
    report = {
        "generated_at_utc": "2026-01-01T00:00:00Z",
        "hardware": {
            "device_name": "Tesla T4",
            "compute_capability": "7.5",
            "total_vram_gb": 14.74,
        },
        "results": [r.to_dict() for r in results],
    }
    export_benchmark_artifacts(report, results, tmp_path)

    assert (tmp_path / "benchmark_results.json").exists()
    assert (tmp_path / "benchmark_results.csv").exists()
    assert (tmp_path / "benchmark_summary.md").exists()
    md = format_markdown_table(results)
    assert "N/A" in md
    assert "11.80" in md


def test_eval_prompts_and_inpainting_metrics_and_grid(tmp_path: Path) -> None:
    prompts = load_eval_prompts("configs/eval_prompts.json")
    assert 50 <= len(prompts) <= 100

    # Perfect preservation in unmasked region
    src = Image.new("RGB", (64, 64), color=(50, 100, 150))
    gen = src.copy()
    mask = Image.new("L", (64, 64), color=0)
    for x in range(20, 40):
        for y in range(20, 40):
            mask.putpixel((x, y), 255)
            gen.putpixel((x, y), (200, 200, 200))

    ev = InpaintingEvaluator()
    metrics = ev.evaluate(
        source_image=src,
        mask_image=mask,
        generated_image=gen,
        reference_image=gen,
    )
    assert metrics.unmasked_mae == 0.0
    assert metrics.unmasked_exact_ratio == 1.0
    assert metrics.masked_mae == 0.0

    # Grid & mocked evaluation report
    tier_dir = tmp_path / "bnb_nf4"
    tier_dir.mkdir()
    for idx in range(2):
        sample = Image.new("RGB", (64, 64), color=(10 * idx, 80, 120))
        sample.save(tier_dir / f"sample_{idx:03d}.png")

    class StubScorer:
        def score_pair(self, _img, _prompt) -> float:
            return 31.5

    report = evaluate_tier_outputs(
        {"bnb_nf4": tier_dir},
        prompts[:2],
        clip_evaluator=StubScorer(),  # type: ignore[arg-type]
        pick_evaluator=StubScorer(),  # type: ignore[arg-type]
    )
    md_path = export_evaluation_report(report, tmp_path / "out", baseline_tier="bnb_nf4")
    assert md_path.exists()
    eval_data = json.loads((tmp_path / "out" / "evaluation_results.json").read_text())
    assert eval_data["tiers"][0]["avg_clip_score"] == 31.5

    grid_path = create_comparison_grid(
        {"bnb_nf4": [src, gen]},
        [p["prompt"] for p in prompts[:2]],
        tmp_path / "grid.png",
        cell_size=64,
    )
    assert grid_path.exists()
