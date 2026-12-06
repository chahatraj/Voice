"""Model registry, GPU-direct loaders, and local TTS/ASR/embedding runners."""

from voice.models.asr import ASRBackend, create_asr_backend
from voice.models.embeddings import AcousticEmbeddingVerifier
from voice.models.loader import (
    configure_cuda_fast_math,
    maybe_compile,
    require_hf_token,
    resolve_device,
    resolve_dtype,
)
from voice.models.registry import MODEL_CATALOG, ModelSpec, get_model_spec
from voice.models.tts import (
    TTSBackend,
    create_tts_backend,
    run_apcg_flow_matching_loop,
)

__all__ = [
    "ASRBackend",
    "AcousticEmbeddingVerifier",
    "MODEL_CATALOG",
    "ModelSpec",
    "TTSBackend",
    "configure_cuda_fast_math",
    "create_asr_backend",
    "create_tts_backend",
    "get_model_spec",
    "maybe_compile",
    "require_hf_token",
    "resolve_device",
    "resolve_dtype",
    "run_apcg_flow_matching_loop",
]
