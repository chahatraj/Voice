"""Curated catalog of verified 2026 local open-weight speech models on HuggingFace."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and minimum hardware requirements for a supported open model."""

    key: str
    role: str  # 'asr', 'tts', 'embedding'
    backend: str
    repo_id: str
    params_b: float
    min_vram_gb: float
    gated: bool
    supports_apcg: bool = False
    notes: str = ""


MODEL_CATALOG: dict[str, ModelSpec] = {
    # --- Open Local ASR Models ---
    "parakeet_tdt_v3": ModelSpec(
        key="parakeet_tdt_v3",
        role="asr",
        backend="nemo",
        repo_id="nvidia/parakeet-tdt-0.6b-v3",
        params_b=0.6,
        min_vram_gb=4.0,
        gated=False,
        notes="NVIDIA FastConformer-TDT v3; highest batch RTFx throughput.",
    ),
    "nemotron_streaming": ModelSpec(
        key="nemotron_streaming",
        role="asr",
        backend="nemo",
        repo_id="nvidia/nemotron-speech-streaming-en-0.6b",
        params_b=0.6,
        min_vram_gb=4.0,
        gated=False,
        notes="NVIDIA Nemotron Speech streaming English ASR (voice-agent latency focus).",
    ),
    "canary_qwen_2.5b": ModelSpec(
        key="canary_qwen_2.5b",
        role="asr",
        backend="nemo",
        repo_id="nvidia/canary-qwen-2.5b",
        params_b=2.5,
        min_vram_gb=10.0,
        gated=False,
        notes="NVIDIA hybrid FastConformer + Qwen SALM.",
    ),
    "whisper_v3_turbo": ModelSpec(
        key="whisper_v3_turbo",
        role="asr",
        backend="whisper",
        repo_id="openai/whisper-large-v3-turbo",
        params_b=0.8,
        min_vram_gb=4.0,
        gated=False,
        notes="OpenAI Whisper large-v3-turbo via faster-whisper or HF SDPA bf16.",
    ),
    "qwen3_asr_1.7b": ModelSpec(
        key="qwen3_asr_1.7b",
        role="asr",
        backend="qwen3_asr",
        repo_id="Qwen/Qwen3-ASR-1.7B",
        params_b=1.7,
        min_vram_gb=8.0,
        gated=False,
        notes="Alibaba Qwen3-ASR 1.7B multilingual/dialect-robust ASR.",
    ),
    # --- Open Local Zero-Shot TTS Models ---
    "f5_tts": ModelSpec(
        key="f5_tts",
        role="tts",
        backend="f5_tts",
        repo_id="SWivid/F5-TTS",
        params_b=0.33,
        min_vram_gb=6.0,
        gated=False,
        supports_apcg=True,
        notes="Flow-Matching DiT zero-shot TTS; native velocity-level APCG support.",
    ),
    "indic_f5": ModelSpec(
        key="indic_f5",
        role="tts",
        backend="indic_f5",
        repo_id="ai4bharat/IndicF5",
        params_b=0.4,
        min_vram_gb=6.0,
        gated=True,
        supports_apcg=True,
        notes="AI4Bharat F5-TTS trained on Indic speech; gated=auto (requires HF_TOKEN).",
    ),
    "qwen3_tts_1.7b": ModelSpec(
        key="qwen3_tts_1.7b",
        role="tts",
        backend="qwen3_tts",
        repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        params_b=1.7,
        min_vram_gb=8.0,
        gated=False,
        supports_apcg=False,
        notes="Qwen3-TTS 1.7B zero-shot reference audio cloning.",
    ),
    "magpie_tts": ModelSpec(
        key="magpie_tts",
        role="tts",
        backend="nemo_tts",
        repo_id="nvidia/magpie_tts_multilingual_357m",
        params_b=0.36,
        min_vram_gb=4.0,
        gated=False,
        supports_apcg=False,
        notes="NVIDIA Nemotron Speech Magpie multilingual TTS.",
    ),
    # --- Speaker Timbre & Accent Verification ---
    "ecapa_timbre": ModelSpec(
        key="ecapa_timbre",
        role="embedding",
        backend="speechbrain",
        repo_id="speechbrain/spkrec-ecapa-voxceleb",
        params_b=0.02,
        min_vram_gb=1.0,
        gated=False,
        notes="ECAPA-TDNN speaker timbre embedding.",
    ),
    "commonaccent_ecapa": ModelSpec(
        key="commonaccent_ecapa",
        role="embedding",
        backend="speechbrain",
        repo_id="Jzuluaga/accent-id-commonaccent_ecapa",
        params_b=0.02,
        min_vram_gb=1.0,
        gated=False,
        notes="CommonAccent ECAPA-TDNN accent classifier and embedding extractor.",
    ),
}


def get_model_spec(key: str) -> ModelSpec:
    """Looks up a registered open model by short key."""
    if key not in MODEL_CATALOG:
        valid = ", ".join(sorted(MODEL_CATALOG))
        raise KeyError(f"Unknown model key {key!r}. Registered keys: {valid}")
    return MODEL_CATALOG[key]
