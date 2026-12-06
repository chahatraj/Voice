"""Custom Triton GPU kernels with verified PyTorch fallbacks."""

from voice.kernels.audio_ops import (
    HAS_TRITON,
    apcg_velocity_euler_step,
    build_mel_filterbank,
    power_to_log_mel,
    rms_normalize_and_limit,
)
from voice.kernels.metrics_ops import batched_cosine_similarity

__all__ = [
    "HAS_TRITON",
    "apcg_velocity_euler_step",
    "batched_cosine_similarity",
    "build_mel_filterbank",
    "power_to_log_mel",
    "rms_normalize_and_limit",
]
