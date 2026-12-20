"""CLI for running controlled FLUX quantization benchmarks."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

from genfillx.quantization.benchmark_configs import BenchmarkConfig
from genfillx.quantization.benchmark_runner import run_benchmark_suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run controlled FLUX quantization benchmarks.")
    parser.add_argument("--config", default="configs/benchmark.yaml", help="YAML benchmark config.")
    parser.add_argument("--output-dir", default="benchmarks/results", help="Directory for outputs.")
    parser.add_argument("--model-id", default=None, help="Override model ID.")
    parser.add_argument("--tiers", nargs="*", default=None, help="Specific tiers to run.")
    parser.add_argument("--allow-cpu-offload", action="store_true")
    parser.add_argument("--save-images", action="store_true", help="Save generated sample PNGs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_data = {}
    cfg_path = Path(args.config)
    if cfg_path.exists():
        cfg_data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    cfg = BenchmarkConfig(**cfg_data)
    if args.model_id:
        cfg.model_id = args.model_id
    if args.tiers:
        cfg.tiers = args.tiers
    if args.allow_cpu_offload:
        cfg.allow_cpu_offload = True

    report = run_benchmark_suite(
        cfg,
        output_dir=args.output_dir,
        hf_token=os.getenv("HF_TOKEN"),
        save_images=args.save_images,
    )
    print(f"Benchmark completed. Results written to {args.output_dir}")
    for entry in report["results"]:
        print(f"  - {entry['tier']}: {entry['status']} ({entry['reason']})")


if __name__ == "__main__":
    main()
