"""Reproducible evaluation runner, comparison grid builder, and degradation reporting."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from genfillx.evaluation.metrics import (
    CLIPScoreEvaluator,
    GenEvalEvaluator,
    PickScoreEvaluator,
)


def load_eval_prompts(path: str | Path = "configs/eval_prompts.json") -> list[dict[str, Any]]:
    """Load the standardized prompt benchmark suite."""
    prompt_path = Path(path)
    data = json.loads(prompt_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected list of prompts in {prompt_path}")
    return data


def create_comparison_grid(
    tier_images: dict[str, list[Image.Image]],
    prompts: list[str],
    output_path: str | Path,
    *,
    max_rows: int = 8,
    cell_size: int = 256,
) -> Path:
    """Create a labeled side-by-side image grid comparing quantization tiers."""
    tiers = list(tier_images.keys())
    if not tiers:
        raise ValueError("tier_images must contain at least one tier.")

    num_rows = min(max_rows, len(prompts), *(len(v) for v in tier_images.values()))
    if num_rows == 0:
        raise ValueError("No images available to build comparison grid.")

    header_h = 36
    pad = 8
    cols = len(tiers)
    width = cols * cell_size + (cols + 1) * pad
    height = header_h + num_rows * (cell_size + pad) + pad

    canvas = Image.new("RGB", (width, height), color=(24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    for c_idx, tier_name in enumerate(tiers):
        x = pad + c_idx * (cell_size + pad)
        draw.text((x + 6, 10), tier_name, fill=(240, 240, 245))
        for r_idx in range(num_rows):
            y = header_h + pad + r_idx * (cell_size + pad)
            thumb = (
                tier_images[tier_name][r_idx]
                .convert("RGB")
                .resize(
                    (cell_size, cell_size),
                    Image.Resampling.LANCZOS,
                )
            )
            canvas.paste(thumb, (x, y))

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    return out


def evaluate_tier_outputs(
    tier_image_dirs: dict[str, Path],
    prompt_records: list[dict[str, Any]],
    *,
    enable_clip: bool = True,
    enable_pickscore: bool = True,
    enable_geneval: bool = False,
    clip_evaluator: CLIPScoreEvaluator | None = None,
    pick_evaluator: PickScoreEvaluator | None = None,
    geneval_evaluator: GenEvalEvaluator | None = None,
) -> dict[str, Any]:
    """Evaluate generated images across quantization tiers using complementary metrics."""
    clip_eval = clip_evaluator or (CLIPScoreEvaluator() if enable_clip else None)
    pick_eval = pick_evaluator or (PickScoreEvaluator() if enable_pickscore else None)
    geneval_eval = geneval_evaluator or (GenEvalEvaluator() if enable_geneval else None)

    tier_summaries: list[dict[str, Any]] = []
    per_item_rows: list[dict[str, Any]] = []

    for tier_name, img_dir in tier_image_dirs.items():
        if not img_dir.exists():
            continue

        clip_scores: list[float] = []
        pick_scores: list[float] = []
        geneval_passes: list[bool] = []

        for idx, rec in enumerate(prompt_records):
            img_path = img_dir / f"sample_{idx:03d}.png"
            if not img_path.exists():
                continue

            with Image.open(img_path) as handle:
                img = handle.convert("RGB")

            prompt = rec["prompt"]
            clip_val = clip_eval.score_pair(img, prompt) if clip_eval else None
            pick_val = pick_eval.score_pair(img, prompt) if pick_eval else None

            if clip_val is not None:
                clip_scores.append(clip_val)
            if pick_val is not None:
                pick_scores.append(pick_val)

            geneval_passed = None
            if geneval_eval and rec.get("expected_objects"):
                g_res = geneval_eval.evaluate_item(img, rec["expected_objects"])
                if g_res.get("evaluated"):
                    geneval_passed = bool(g_res["passed"])
                    geneval_passes.append(geneval_passed)

            per_item_rows.append(
                {
                    "tier": tier_name,
                    "prompt_id": rec.get("id", f"p{idx:03d}"),
                    "category": rec.get("category", "general"),
                    "clip_score": clip_val,
                    "pick_score": pick_val,
                    "geneval_passed": geneval_passed,
                }
            )

        tier_summaries.append(
            {
                "tier": tier_name,
                "num_evaluated": max(len(clip_scores), len(pick_scores)),
                "avg_clip_score": round(statistics.fmean(clip_scores), 4) if clip_scores else None,
                "avg_pick_score": round(statistics.fmean(pick_scores), 4) if pick_scores else None,
                "geneval_accuracy": (
                    round(sum(1 for p in geneval_passes if p) / len(geneval_passes), 4)
                    if geneval_passes
                    else None
                ),
            }
        )

    return {
        "tiers": tier_summaries,
        "items": per_item_rows,
        "methodology_note": (
            "CLIPScore (semantic alignment) and PickScore (learned human preference) are "
            "complementary automated proxies rather than definitive ground-truth "
            "measures of visual quality."
        ),
    }


def export_evaluation_report(
    report: dict[str, Any],
    output_dir: str | Path,
    *,
    baseline_tier: str = "fp16",
) -> Path:
    """Write JSON, CSV, and Markdown degradation report comparing tiers against a baseline."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    (out / "evaluation_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    items = report.get("items", [])
    if items:
        with (out / "evaluation_items.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(items[0].keys()))
            writer.writeheader()
            writer.writerows(items)

    tiers = report.get("tiers", [])
    baseline = next((t for t in tiers if t["tier"] == baseline_tier), tiers[0] if tiers else None)

    lines = [
        "# Quantization Image Quality Evaluation Report",
        "",
        f"> {report.get('methodology_note', '')}",
        "",
        (
            "| Tier | Evaluated | Avg CLIPScore | Δ CLIP vs Baseline | "
            "Avg PickScore | Δ PickScore vs Baseline | GenEval Acc |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for t in tiers:

        def _fmt(v: float | None) -> str:
            return f"{v:.4f}" if v is not None else "N/A"

        def _delta(curr: float | None, base: float | None) -> str:
            if curr is None or base is None:
                return "N/A"
            return f"{curr - base:+.4f}"

        base_clip = baseline.get("avg_clip_score") if baseline else None
        base_pick = baseline.get("avg_pick_score") if baseline else None
        d_clip = _delta(t.get("avg_clip_score"), base_clip)
        d_pick = _delta(t.get("avg_pick_score"), base_pick)
        lines.append(
            f"| `{t['tier']}` | {t['num_evaluated']} | {_fmt(t.get('avg_clip_score'))} | "
            f"{d_clip} | {_fmt(t.get('avg_pick_score'))} | {d_pick} | "
            f"{_fmt(t.get('geneval_accuracy'))} |"
        )

    md_path = out / "evaluation_report.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path
