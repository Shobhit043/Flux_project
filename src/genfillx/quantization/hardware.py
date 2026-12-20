"""Hardware and package probing for safe quantization tier selection."""

from __future__ import annotations

import importlib.util
import platform
from dataclasses import asdict, dataclass
from typing import Any


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


@dataclass(frozen=True)
class HardwareProfile:
    """Detected compute hardware and installed quantization backends."""

    cuda_available: bool
    device_name: str
    compute_capability: tuple[int, int] | None
    total_vram_gb: float
    cpu_ram_gb: float
    python_version: str
    has_torch: bool
    has_diffusers: bool
    has_transformers: bool
    has_bitsandbytes: bool
    has_torchao: bool
    has_psutil: bool

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.compute_capability is not None:
            major, minor = self.compute_capability
            data["compute_capability"] = f"{major}.{minor}"
        return data


@dataclass(frozen=True)
class CompatibilityResult:
    """Outcome of checking whether a quantization tier can run on the host."""

    supported: bool
    reason: str


def _get_cpu_ram_gb() -> float:
    if _has_module("psutil"):
        import psutil

        return round(psutil.virtual_memory().total / (1024**3), 2)
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024**2), 2)
    except OSError:
        pass
    return 0.0


def probe_hardware() -> HardwareProfile:
    """Inspect CUDA capabilities, VRAM, CPU RAM, and installed ML libraries."""
    has_torch = _has_module("torch")
    cuda_available = False
    device_name = "CPU"
    compute_capability: tuple[int, int] | None = None
    total_vram_gb = 0.0

    if has_torch:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            device_name = str(props.name)
            compute_capability = (int(props.major), int(props.minor))
            total_vram_gb = round(props.total_memory / (1024**3), 2)

    return HardwareProfile(
        cuda_available=cuda_available,
        device_name=device_name,
        compute_capability=compute_capability,
        total_vram_gb=total_vram_gb,
        cpu_ram_gb=_get_cpu_ram_gb(),
        python_version=platform.python_version(),
        has_torch=has_torch,
        has_diffusers=_has_module("diffusers"),
        has_transformers=_has_module("transformers"),
        has_bitsandbytes=_has_module("bitsandbytes"),
        has_torchao=_has_module("torchao"),
        has_psutil=_has_module("psutil"),
    )


def check_quantization_compatibility(
    tier_name: str,
    hardware: HardwareProfile,
    *,
    allow_cpu_offload: bool = False,
) -> CompatibilityResult:
    """Determine if a quantization tier is supported on the detected hardware."""
    if not hardware.has_torch or not hardware.has_diffusers or not hardware.has_transformers:
        return CompatibilityResult(
            False,
            "Missing core ML dependencies (torch, diffusers, transformers).",
        )
    if not hardware.cuda_available or hardware.compute_capability is None:
        return CompatibilityResult(
            False,
            "No CUDA GPU detected; quantized FLUX benchmarking requires a CUDA GPU.",
        )

    major, minor = hardware.compute_capability
    vram = hardware.total_vram_gb

    if tier_name == "fp16":
        if vram < 24.0 and not allow_cpu_offload:
            return CompatibilityResult(
                False,
                f"FP16 FLUX baseline requires ~24+ GB VRAM without CPU offload "
                f"(detected {vram} GB on {hardware.device_name}).",
            )
        return CompatibilityResult(True, "Supported")

    if tier_name == "bf16":
        if major < 8:
            return CompatibilityResult(
                False,
                f"Native BF16 Tensor Cores require Ampere+ (sm_80+); "
                f"detected sm_{major}{minor} ({hardware.device_name}).",
            )
        if vram < 24.0 and not allow_cpu_offload:
            return CompatibilityResult(
                False,
                f"BF16 FLUX baseline requires ~24+ GB VRAM without CPU offload "
                f"(detected {vram} GB).",
            )
        return CompatibilityResult(True, "Supported")

    if tier_name == "bnb_int8":
        if not hardware.has_bitsandbytes:
            return CompatibilityResult(False, "bitsandbytes package is not installed.")
        if vram < 15.5 and not allow_cpu_offload:
            return CompatibilityResult(
                False,
                f"8-bit FLUX (transformer + T5) typically exceeds ~15.5 GB VRAM "
                f"without CPU offload (detected {vram} GB).",
            )
        return CompatibilityResult(True, "Supported")

    if tier_name == "bnb_nf4":
        if not hardware.has_bitsandbytes:
            return CompatibilityResult(False, "bitsandbytes package is not installed.")
        if vram < 10.0 and not allow_cpu_offload:
            return CompatibilityResult(
                False,
                f"4-bit NF4 FLUX requires at least ~10-12 GB VRAM (detected {vram} GB).",
            )
        return CompatibilityResult(True, "Supported")

    if tier_name == "torchao_int4":
        if not hardware.has_torchao:
            return CompatibilityResult(False, "torchao package is not installed.")
        if major < 8:
            return CompatibilityResult(
                False,
                f"torchao INT4 tinygemm kernels require Ampere+ (sm_80+); "
                f"detected sm_{major}{minor} ({hardware.device_name}).",
            )
        if vram < 11.0 and not allow_cpu_offload:
            return CompatibilityResult(
                False,
                f"torchao INT4 FLUX requires at least ~11-14 GB VRAM (detected {vram} GB).",
            )
        return CompatibilityResult(True, "Supported")

    if tier_name == "torchao_fp8":
        if not hardware.has_torchao:
            return CompatibilityResult(False, "torchao package is not installed.")
        if (major, minor) < (8, 9):
            return CompatibilityResult(
                False,
                f"torchao FP8 inference requires Ada Lovelace or Hopper (sm_89+); "
                f"detected sm_{major}{minor} ({hardware.device_name}).",
            )
        if vram < 16.0 and not allow_cpu_offload:
            return CompatibilityResult(
                False,
                f"FP8 FLUX requires ~16-18+ GB VRAM without CPU offload (detected {vram} GB).",
            )
        return CompatibilityResult(True, "Supported")

    return CompatibilityResult(False, f"Unknown quantization tier: {tier_name}")
