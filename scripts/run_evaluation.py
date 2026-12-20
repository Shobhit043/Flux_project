"""CLI to evaluate generated images across quantization tiers."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from genfillx.evaluation.benchmark import (
    create_comparison_grid,
    evaluate_tier_outputs,
    export_evaluation_report,
    load_eval_prompts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate quantization tiers with CLIPScore & PickScore."
    )
    parser.add_argument("--prompts", default="configs/eval_prompts.json", help="Prompt JSON path.")
    parser.add_argument(
        "--images-root",
        default="benchmarks/results/images",
        help="Directory containing per-tier subdirectories (e.g., fp16/, bnb_nf4/).",
    )
    parser.add_argument(
        "--output-dir",
        default="benchmarks/eval_results",
        help="Report output directory.",
    )
    parser.add_argument(
        "--baseline-tier",
        default="fp16",
        help="Baseline tier for delta calculation.",
    )
    parser.add_argument("--disable-pickscore", action="store_true")
    parser.add_argument("--enable-geneval", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prompts = load_eval_prompts(args.prompts)
    images_root = Path(args.images_root)

    tier_dirs = (
        {p.name: p for p in sorted(images_root.iterdir()) if p.is_dir()}
        if images_root.exists()
        else {}
    )

    report = evaluate_tier_outputs(
        tier_dirs,
        prompts,
        enable_clip=True,
        enable_pickscore=not args.disable_pickscore,
        enable_geneval=args.enable_geneval,
    )
    report_path = export_evaluation_report(
        report,
        args.output_dir,
        baseline_tier=args.baseline_tier,
    )

    tier_images: dict[str, list[Image.Image]] = {}
    for tier_name, tier_dir in tier_dirs.items():
        imgs = []
        for idx in range(min(8, len(prompts))):
            sample = tier_dir / f"sample_{idx:03d}.png"
            if sample.exists():
                with Image.open(sample) as handle:
                    imgs.append(handle.convert("RGB"))
        if imgs:
            tier_images[tier_name] = imgs

    if tier_images:
        create_comparison_grid(
            tier_images,
            [p["prompt"] for p in prompts[:8]],
            Path(args.output_dir) / "comparison_grid.png",
        )

    print(f"Evaluation report written to {report_path}")


if __name__ == "__main__":
    main()
