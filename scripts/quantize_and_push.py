"""CLI to quantize FLUX transformer or T5 text_encoder_2 and push to Hugging Face Hub."""

from __future__ import annotations

import argparse
import os

from genfillx.quantization.bitsandbytes import BnbQuantSpec, quantize_and_push_component


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize a FLUX component and push to HF Hub.")
    parser.add_argument(
        "--base-model-id",
        default="black-forest-labs/FLUX.1-schnell",
        help="Source Hugging Face model ID.",
    )
    parser.add_argument(
        "--component",
        choices=["transformer", "text_encoder_2"],
        required=True,
        help="Pipeline component to quantize.",
    )
    parser.add_argument(
        "--hub-repo-id",
        required=True,
        help="Destination Hugging Face Hub repository ID.",
    )
    parser.add_argument("--mode", choices=["nf4", "int8"], default="nf4")
    parser.add_argument("--no-double-quant", action="store_true")
    parser.add_argument("--compute-dtype", choices=["float16", "bfloat16"], default="float16")
    parser.add_argument("--cache-dir", default="./hf_cache")
    parser.add_argument("--private", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = BnbQuantSpec(
        mode=args.mode,
        double_quant=not args.no_double_quant,
        compute_dtype=args.compute_dtype,
    )
    repo = quantize_and_push_component(
        base_model_id=args.base_model_id,
        component=args.component,
        hub_repo_id=args.hub_repo_id,
        spec=spec,
        cache_dir=args.cache_dir,
        hf_token=os.getenv("HF_TOKEN"),
        private=args.private,
    )
    print(f"Successfully pushed quantized {args.component} to {repo}")


if __name__ == "__main__":
    main()
