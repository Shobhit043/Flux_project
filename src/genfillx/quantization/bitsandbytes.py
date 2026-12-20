"""Reusable bitsandbytes quantization configuration and Hugging Face Hub export helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class BnbQuantSpec:
    """Configuration for 4-bit or 8-bit bitsandbytes quantization."""

    mode: Literal["nf4", "int8"] = "nf4"
    double_quant: bool = True
    compute_dtype: str = "float16"


def build_diffusers_bnb_config(spec: BnbQuantSpec) -> Any:
    """Build a diffusers BitsAndBytesConfig for FluxTransformer2DModel."""
    import torch
    from diffusers import BitsAndBytesConfig as DiffusersBitsAndBytesConfig

    dtype = getattr(torch, spec.compute_dtype)
    if spec.mode == "int8":
        return DiffusersBitsAndBytesConfig(load_in_8bit=True)
    return DiffusersBitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=spec.double_quant,
        bnb_4bit_compute_dtype=dtype,
    )


def build_transformers_bnb_config(spec: BnbQuantSpec) -> Any:
    """Build a transformers BitsAndBytesConfig for T5EncoderModel (text_encoder_2)."""
    import torch
    from transformers import BitsAndBytesConfig as TransformersBitsAndBytesConfig

    dtype = getattr(torch, spec.compute_dtype)
    if spec.mode == "int8":
        return TransformersBitsAndBytesConfig(load_in_8bit=True)
    return TransformersBitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=spec.double_quant,
        bnb_4bit_compute_dtype=dtype,
    )


def quantize_and_push_component(
    *,
    base_model_id: str,
    component: Literal["transformer", "text_encoder_2"],
    hub_repo_id: str,
    spec: BnbQuantSpec | None = None,
    cache_dir: str = "./hf_cache",
    hf_token: str | None = None,
    private: bool = False,
) -> str:
    """Quantize a FLUX component and push it to Hugging Face Hub.

    Preserves the workflow originally implemented in `quantization codes/*.ipynb`.
    """
    import torch

    quant_spec = spec or BnbQuantSpec()
    dtype = getattr(torch, quant_spec.compute_dtype)

    if component == "transformer":
        from diffusers import FluxTransformer2DModel

        model = FluxTransformer2DModel.from_pretrained(
            base_model_id,
            subfolder="transformer",
            quantization_config=build_diffusers_bnb_config(quant_spec),
            torch_dtype=dtype,
            cache_dir=cache_dir,
            token=hf_token,
        )
    elif component == "text_encoder_2":
        from transformers import T5EncoderModel

        model = T5EncoderModel.from_pretrained(
            base_model_id,
            subfolder="text_encoder_2",
            quantization_config=build_transformers_bnb_config(quant_spec),
            torch_dtype=dtype,
            cache_dir=cache_dir,
            token=hf_token,
        )
    else:
        raise ValueError(
            f"Unsupported component '{component}'. Expected 'transformer' or 'text_encoder_2'."
        )

    model.push_to_hub(hub_repo_id, token=hf_token, private=private)
    return hub_repo_id
