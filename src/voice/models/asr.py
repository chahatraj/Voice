"""Batched local open-weight ASR runners (Whisper, NVIDIA Parakeet/Nemotron, Qwen3-ASR)."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from voice.analysis.wer import (
    normalize_text,
    score_transcript,
    word_has_coda_cluster,
    word_has_dental_fricative,
)
from voice.config import ModelConfig
from voice.data.corpora import load_audio_mono
from voice.data.taxonomy import canonicalize_l1
from voice.kernels import rms_normalize_and_limit
from voice.models.loader import (
    configure_cuda_fast_math,
    maybe_compile,
    resolve_device,
    resolve_dtype,
)
from voice.types import TranscriptionRecord

LOGGER = logging.getLogger(__name__)


class ASRBackend(ABC):
    """Unified batched interface for local open-weight ASR engines."""

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self.dtype = resolve_dtype(config.dtype, self.device)

    @abstractmethod
    def transcribe_files(self, audio_paths: Sequence[Path]) -> list[tuple[str, float]]:
        """Returns ``[(hypothesis_text, latency_seconds), ...]`` for each audio file."""

    def evaluate_utterances(
        self,
        utterance_ids: Sequence[str],
        speaker_ids: Sequence[str],
        l1_languages: Sequence[str],
        is_native_flags: Sequence[bool],
        audio_paths: Sequence[Path],
        reference_texts: Sequence[str],
        source_kind: str,
        tts_model: str | None = None,
        guidance_alpha: float | None = None,
    ) -> list[TranscriptionRecord]:
        """Transcribes and scores a batch of utterances into typed TranscriptionRecords."""
        hyps = self.transcribe_files(audio_paths)
        records: list[TranscriptionRecord] = []
        for idx, (hyp_text, latency_s) in enumerate(hyps):
            ref_text = reference_texts[idx]
            status = "ok" if hyp_text.strip() else "empty"
            scored = score_transcript(ref_text, hyp_text, normalize_numerals=True)
            records.append(
                TranscriptionRecord(
                    utterance_id=utterance_ids[idx],
                    speaker_id=speaker_ids[idx],
                    l1_language=l1_languages[idx],
                    is_native=bool(is_native_flags[idx]),
                    source_kind=source_kind,
                    asr_model=self.config.name,
                    tts_model=tts_model,
                    guidance_alpha=guidance_alpha,
                    reference_text=ref_text,
                    hypothesis_text=hyp_text,
                    wer=float(scored["wer"]),
                    cer=float(scored["cer"]),
                    accuracy_pct=float(scored["accuracy_pct"]),
                    substitutions=int(scored["substitutions"]),
                    deletions=int(scored["deletions"]),
                    insertions=int(scored["insertions"]),
                    num_ref_words=int(scored["num_ref_words"]),
                    latency_s=float(latency_s),
                    wrong_words=tuple(scored["wrong_words"]),  # type: ignore[arg-type]
                    status=status,
                )
            )
        return records


class WhisperASRBackend(ASRBackend):
    """Optimized HuggingFace Whisper runner with bf16, SDPA, and Triton RMS preprocessing."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        configure_cuda_fast_math()
        self._pipe = None

    def _ensure_loaded(self) -> None:
        if self._pipe is not None:
            return
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        repo_id = self.config.repo_id or "openai/whisper-large-v3-turbo"
        LOGGER.info(
            "Loading Whisper ASR %s on %s (%s)", repo_id, self.device, self.dtype
        )
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            repo_id,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        ).to(self.device)
        model = maybe_compile(model, self.config.use_compile)
        processor = AutoProcessor.from_pretrained(repo_id)
        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            torch_dtype=self.dtype,
            device=self.device,
            batch_size=self.config.batch_size,
        )

    def transcribe_files(self, audio_paths: Sequence[Path]) -> list[tuple[str, float]]:
        self._ensure_loaded()
        assert self._pipe is not None
        t0 = time.perf_counter()
        inputs = []
        for path in audio_paths:
            wav, sr = load_audio_mono(path, target_sr=16000)
            wav = rms_normalize_and_limit(
                wav.to(self.device) if self.device.type == "cuda" else wav,
                use_triton=self.config.use_triton_kernels,
            )
            inputs.append({"array": wav.detach().cpu().numpy(), "sampling_rate": sr})

        outputs = self._pipe(
            inputs,
            generate_kwargs={"language": "english", "task": "transcribe"},
        )
        per_item = (time.perf_counter() - t0) / max(1, len(audio_paths))
        return [(str(out.get("text", "")).strip(), per_item) for out in outputs]


class ParakeetNeMoASRBackend(ASRBackend):
    """NVIDIA NeMo FastConformer-TDT / Nemotron Speech batched ASR backend."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        configure_cuda_fast_math()
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import nemo.collections.asr as nemo_asr
        except ImportError as exc:
            raise ImportError(
                "ParakeetNeMoASRBackend requires `nemo_toolkit[asr]`."
            ) from exc
        repo_id = self.config.repo_id or "nvidia/parakeet-tdt-0.6b-v3"
        LOGGER.info("Loading NVIDIA NeMo ASR %s on %s", repo_id, self.device)
        self._model = nemo_asr.models.ASRModel.from_pretrained(model_name=repo_id)
        self._model = self._model.to(self.device)
        self._model.eval()

    def transcribe_files(self, audio_paths: Sequence[Path]) -> list[tuple[str, float]]:
        self._ensure_loaded()
        assert self._model is not None
        t0 = time.perf_counter()
        str_paths = [str(p) for p in audio_paths]
        outputs = self._model.transcribe(str_paths, batch_size=self.config.batch_size)
        per_item = (time.perf_counter() - t0) / max(1, len(audio_paths))
        results: list[tuple[str, float]] = []
        for item in outputs:
            text = item.text if hasattr(item, "text") else str(item)
            results.append((text.strip(), per_item))
        return results


class DeterministicMockASRBackend(ASRBackend):
    """Deterministic phonological-error simulator strictly for offline CI & unit tests.

    NOT for scientific reporting. Models realistic L1-dependent Accent Laundering
    (gamma ~ 0.55 at alpha=0, recovering toward gamma ~ 1.0 at alpha ~ 0.75, and
    degrading native WER when over-corrected at alpha >= 2.0) so all calibration,
    fidelity-gate, and downstream agent-cascade code paths are tested rigorously.
    """

    _L1_BASE_ERROR: dict[str, float] = {
        "English": 0.025,
        "Urdu": 0.045,
        "Hindi": 0.055,
        "Tamil": 0.065,
        "Sinhala": 0.085,
        "Bengali": 0.110,
        "Sylheti": 0.125,
        "Nepali": 0.130,
        "Thai": 0.155,
        "Khmer": 0.165,
    }

    _DENTAL_SUBS: dict[str, str] = {
        "three": "tree",
        "third": "turd",
        "thick": "tick",
        "thursday": "tuesday",
        "theme": "team",
        "north": "nort",
        "health": "help",
        "brother": "broder",
        "thread": "tread",
        "math": "mat",
        "thirteenth": "thirteen",
        "both": "boat",
        "auth": "art",
        "path": "pat",
        "these": "dees",
        "things": "tings",
        "this": "dis",
    }

    _CODA_SUBS: dict[str, str] = {
        "drafts": "draft",
        "logs": "log",
        "six": "sick",
        "bags": "back",
        "spoons": "spoon",
        "flights": "flight",
        "tests": "test",
        "scripts": "script",
        "slabs": "slab",
        "kids": "kid",
        "receipts": "receipt",
        "ask": "axe",
        "tasks": "tax",
        "sixteen": "sixty",
        "fifteen": "fifty",
        "sixth": "six",
        "sheet": "seat",
    }

    def transcribe_files(self, audio_paths: Sequence[Path]) -> list[tuple[str, float]]:
        return [("", 0.001) for _ in audio_paths]

    def evaluate_utterances(
        self,
        utterance_ids: Sequence[str],
        speaker_ids: Sequence[str],
        l1_languages: Sequence[str],
        is_native_flags: Sequence[bool],
        audio_paths: Sequence[Path],
        reference_texts: Sequence[str],
        source_kind: str,
        tts_model: str | None = None,
        guidance_alpha: float | None = None,
    ) -> list[TranscriptionRecord]:
        records: list[TranscriptionRecord] = []
        alpha = float(guidance_alpha) if guidance_alpha is not None else 0.0

        for idx, ref_text in enumerate(reference_texts):
            l1 = l1_languages[idx]
            is_native = bool(is_native_flags[idx])
            profile = canonicalize_l1(l1)
            base_err = self._L1_BASE_ERROR.get(l1, 0.10)

            # Retention curve in synthetic mode:
            # alpha=0 -> gamma ~= 0.55 (Accent Laundering)
            # alpha=0.75 -> gamma ~= 1.00 (Calibrated APCG)
            # alpha>=2.0 -> over-correction degrades native intelligibility too
            if source_kind == "synthetic":
                if is_native:
                    over_pen = (max(0.0, alpha - 1.2) ** 2) * 0.06
                    eff_err = base_err + over_pen
                else:
                    nat_base = self._L1_BASE_ERROR["English"]
                    retention = max(0.15, 0.55 + 0.60 * alpha)
                    eff_err = nat_base + retention * (base_err - nat_base)
            else:
                eff_err = base_err

            seed_val = abs(
                hash((utterance_ids[idx], self.config.name, source_kind))
            ) % (2**32)
            rng = np.random.default_rng(seed_val)
            tokens = normalize_text(ref_text, normalize_numerals=True).split()
            hyp_tokens: list[str] = []
            for tok in tokens:
                p_err = eff_err
                if not profile.has_dental_fricative and word_has_dental_fricative(tok):
                    p_err *= 2.4 if l1 in {"Thai", "Khmer"} else 1.5
                if not profile.allows_complex_coda and word_has_coda_cluster(tok):
                    p_err *= 2.1
                if (
                    tok in {"sixteen", "fifteen", "sheet", "tasks", "ask"}
                    and not is_native
                ):
                    p_err *= 1.8

                if rng.random() < min(0.85, p_err):
                    if tok in self._DENTAL_SUBS:
                        hyp_tokens.append(self._DENTAL_SUBS[tok])
                    elif tok in self._CODA_SUBS:
                        hyp_tokens.append(self._CODA_SUBS[tok])
                    else:
                        hyp_tokens.append(tok + "a" if len(tok) > 3 else "uh")
                else:
                    hyp_tokens.append(tok)

            hyp_text = " ".join(hyp_tokens)
            scored = score_transcript(ref_text, hyp_text, normalize_numerals=True)
            records.append(
                TranscriptionRecord(
                    utterance_id=utterance_ids[idx],
                    speaker_id=speaker_ids[idx],
                    l1_language=l1,
                    is_native=is_native,
                    source_kind=source_kind,
                    asr_model=self.config.name,
                    tts_model=tts_model,
                    guidance_alpha=guidance_alpha,
                    reference_text=ref_text,
                    hypothesis_text=hyp_text,
                    wer=float(scored["wer"]),
                    cer=float(scored["cer"]),
                    accuracy_pct=float(scored["accuracy_pct"]),
                    substitutions=int(scored["substitutions"]),
                    deletions=int(scored["deletions"]),
                    insertions=int(scored["insertions"]),
                    num_ref_words=int(scored["num_ref_words"]),
                    latency_s=0.001,
                    wrong_words=tuple(scored["wrong_words"]),  # type: ignore[arg-type]
                    status="ok",
                )
            )
        return records


def create_asr_backend(config: ModelConfig, mock_mode: bool = False) -> ASRBackend:
    """Factory creating the configured local ASR backend."""
    if mock_mode or config.backend == "mock":
        return DeterministicMockASRBackend(config)
    if config.backend == "whisper":
        return WhisperASRBackend(config)
    if config.backend == "nemo":
        return ParakeetNeMoASRBackend(config)
    raise ValueError(
        f"Unsupported ASR backend {config.backend!r}. Supported: 'whisper', 'nemo', 'mock'."
    )
