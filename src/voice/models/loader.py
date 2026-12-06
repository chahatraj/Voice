"""Optimized GPU-direct model loading utilities (bf16, TF32, SDPA, torch.compile)."""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

LOGGER = logging.getLogger(__name__)


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolves execution device without falling back silently when CUDA is requested."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device was explicitly requested, but torch.cuda.is_available() is False."
        )
    return device


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    """Maps a config string to a supported torch.dtype on the target device."""
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    key = dtype_name.lower()
    if key not in mapping:
        raise ValueError(
            f"Unsupported dtype {dtype_name!r}. Choose from {sorted(mapping)}."
        )
    dtype = mapping[key]
    if device.type == "cpu" and dtype == torch.float16:
        return torch.float32
    if (
        device.type == "cuda"
        and dtype == torch.bfloat16
        and not torch.cuda.is_bf16_supported()
    ):
        return torch.float16
    return dtype


def configure_cuda_fast_math() -> None:
    """Enables TF32 matmul/cuDNN and Flash/SDPA kernels on Ampere+ GPUs."""
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if hasattr(torch.backends.cuda, "enable_flash_sdp"):
        torch.backends.cuda.enable_flash_sdp(True)
    if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
        torch.backends.cuda.enable_mem_efficient_sdp(True)


def maybe_compile(model: Any, enabled: bool, mode: str = "reduce-overhead") -> Any:
    """Optionally wraps a PyTorch module with torch.compile, falling back visibly."""
    if not enabled:
        return model
    if not hasattr(torch, "compile"):
        LOGGER.warning("torch.compile unavailable; running eager mode.")
        return model
    try:
        return torch.compile(model, mode=mode)
    except Exception as exc:
        LOGGER.warning("torch.compile failed (%s); falling back to eager mode.", exc)
        return model


def require_hf_token(repo_id: str) -> str:
    """Reads HF_TOKEN from environment with an explicit error for gated repositories."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise EnvironmentError(
            f"Repository {repo_id!r} is gated and requires HF_TOKEN in the environment "
            "(load it via `source src/env.sh` with `.agents/.env`)."
        )
    return token
