"""Fast, deterministic corpora loaders for GMU Speech Accent Archive and Svarah."""

from __future__ import annotations

import csv
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import soundfile as sf
import torch

from voice.data.taxonomy import canonicalize_l1
from voice.kernels import rms_normalize_and_limit
from voice.types import SpeakerSample

# Standardized 69-word GMU Speech Accent Archive passage ("Please call Stella").
STELLA_PASSAGE = (
    "Please call Stella. Ask her to bring these things with her from the store: "
    "Six spoons of fresh snow peas, five thick slabs of blue cheese, and maybe a "
    "snack for her brother Bob. We also need a small plastic snake and a big toy "
    "frog for the kids. She can scoop these things into three red bags, and we "
    "will go meet her Wednesday at the train station."
)

# Deterministic split for paired human-vs-clone validation:
# first sentence (~6-8s) conditions the TTS; remaining 3 sentences (~16-20s) are held out.
STELLA_REF_TEXT = (
    "Please call Stella. Ask her to bring these things with her from the store:"
)
STELLA_TARGET_TEXT = (
    "Six spoons of fresh snow peas, five thick slabs of blue cheese, and maybe a "
    "snack for her brother Bob. We also need a small plastic snake and a big toy "
    "frog for the kids. She can scoop these things into three red bags, and we "
    "will go meet her Wednesday at the train station."
)


def load_audio_mono(
    path: str | Path,
    target_sr: int = 16000,
) -> tuple[torch.Tensor, int]:
    """Loads an audio file to mono float32 waveform resampled to ``target_sr``."""
    wav_np, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = wav_np.mean(axis=1)
    wav = torch.from_numpy(mono)
    if sr != target_sr:
        # Linear polyphase-safe fallback if torchaudio is unavailable.
        try:
            import torchaudio

            wav = torchaudio.functional.resample(
                wav.unsqueeze(0), sr, target_sr
            ).squeeze(0)
        except Exception:
            new_len = max(1, int(round(len(mono) * target_sr / sr)))
            x_old = np.linspace(0.0, 1.0, num=len(mono), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
            wav = torch.from_numpy(np.interp(x_new, x_old, mono).astype(np.float32))
    return wav, target_sr


def split_reference_and_target(
    waveform: torch.Tensor,
    sample_rate: int = 16000,
    ref_ratio: float = 0.27,
    min_ref_s: float = 3.0,
    max_ref_s: float = 8.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Splits a full reading into a conditioning prompt and held-out human utterance."""
    total_samples = waveform.numel()
    total_s = total_samples / sample_rate
    ref_s = min(max_ref_s, max(min_ref_s, total_s * ref_ratio))
    split_idx = min(int(round(ref_s * sample_rate)), max(1, total_samples // 2))
    return waveform[:split_idx], waveform[split_idx:]


def load_gmu_csv_records(csv_path: str | Path) -> list[dict[str, object]]:
    """Loads Hasini's exported speaker-level GMU results CSV with canonical L1 mapping.

    Handles both percentage strings ('94.60%') and float accuracy values.
    """
    rows: list[dict[str, object]] = []
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            speaker_id = (raw.get("Speaker ID") or raw.get("speaker_id") or "").strip()
            if not speaker_id:
                continue
            raw_lang = (raw.get("Language") or raw.get("l1_language") or "").strip()
            country = (raw.get("Country") or raw.get("country") or "").strip()
            acc_str = (raw.get("Accuracy") or raw.get("accuracy_pct") or "").strip()
            if not acc_str:
                continue
            acc_val = float(acc_str.rstrip("%"))
            if acc_val <= 1.0:
                acc_val *= 100.0
            wer = max(0.0, 1.0 - acc_val / 100.0)
            wrong_raw = (raw.get("Wrong Words") or raw.get("wrong_words") or "").strip()
            wrong_words = [
                w.strip().lower()
                for w in wrong_raw.split(",")
                if w.strip() and w.strip() not in {"—", "-", "none", "n/a"}
            ]
            profile = canonicalize_l1(raw_lang, country=country)
            rows.append(
                {
                    "speaker_id": speaker_id,
                    "raw_language": raw_lang,
                    "l1_language": profile.l1_name,
                    "country": country,
                    "language_family": profile.family,
                    "region": profile.region,
                    "joshi_class": profile.joshi_class,
                    "resource_tier": profile.resource_tier,
                    "is_native": profile.is_native_english,
                    "has_dental_fricative": profile.has_dental_fricative,
                    "allows_complex_coda": profile.allows_complex_coda,
                    "accuracy_pct": acc_val,
                    "wer": wer,
                    "wrong_words": wrong_words,
                }
            )
    return rows


def build_synthetic_fixture_speakers(
    seed: int = 42,
    speakers_per_l1: int = 4,
    l1_list: Sequence[str] | None = None,
) -> list[SpeakerSample]:
    """Creates a deterministic offline speaker cohort spanning native + South/SE Asian L1s.

    Used for unit tests, CI smoke runs, and Colab dry-runs when raw audio is not mounted.
    """
    chosen_l1s = list(
        l1_list
        or (
            "English",
            "Hindi",
            "Urdu",
            "Tamil",
            "Bengali",
            "Sylheti",
            "Nepali",
            "Sinhala",
            "Thai",
            "Khmer",
        )
    )
    country_by_l1 = {
        "English": "USA",
        "Hindi": "India",
        "Urdu": "Pakistan",
        "Tamil": "Sri Lanka",
        "Bengali": "Bangladesh",
        "Sylheti": "Bangladesh",
        "Nepali": "Nepal",
        "Sinhala": "Sri Lanka",
        "Thai": "Thailand",
        "Khmer": "Cambodia",
    }
    samples: list[SpeakerSample] = []
    for l1 in chosen_l1s:
        country = country_by_l1.get(l1, "Unknown")
        profile = canonicalize_l1(l1, country=country)
        for idx in range(1, speakers_per_l1 + 1):
            samples.append(
                SpeakerSample(
                    speaker_id=f"{profile.l1_name.lower().replace(' ', '_')}_{idx}",
                    corpus="gmu_fixture",
                    l1_language=profile.l1_name,
                    country=country,
                    language_family=profile.family,
                    joshi_class=profile.joshi_class,
                    is_native=profile.is_native_english,
                    audio_path=None,
                    ref_text=STELLA_REF_TEXT,
                    target_text=STELLA_TARGET_TEXT,
                    ref_duration_s=5.5,
                    target_duration_s=17.0,
                    metadata={"seed": seed, "fixture": True},
                )
            )
    return samples


def load_local_audio_directory(
    manifest_csv: str | Path,
    audio_root: str | Path,
) -> list[SpeakerSample]:
    """Loads real human paired audio samples from a local manifest CSV."""
    root = Path(audio_root)
    samples: list[SpeakerSample] = []
    with Path(manifest_csv).open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            profile = canonicalize_l1(
                row["l1_language"], country=row.get("country", "")
            )
            if row.get("qc_flag") not in (None, "", "ok"):
                continue  # only clips that passed the build checks (see gmu_build)

            def _abs(key: str) -> str | None:
                rel = (row.get(key) or "").strip()
                return str((root / rel).resolve()) if rel else None

            audio_abs = _abs("audio_path") or _abs("full_audio_path")
            samples.append(
                SpeakerSample(
                    speaker_id=row["speaker_id"].strip(),
                    corpus=row.get("corpus", "local").strip(),
                    l1_language=profile.l1_name,
                    country=row.get("country", "").strip(),
                    language_family=profile.family,
                    joshi_class=profile.joshi_class,
                    is_native=profile.is_native_english,
                    audio_path=audio_abs,
                    ref_audio_path=_abs("ref_audio_path"),
                    target_audio_path=_abs("target_audio_path"),
                    ref_text=row.get("ref_text", STELLA_REF_TEXT),
                    target_text=row.get("target_text", STELLA_TARGET_TEXT),
                )
            )
    return samples


class PrefetchAudioBatcher:
    """Asynchronous multi-worker audio loader with padded batching and Triton RMS norm."""

    def __init__(
        self,
        paths: Sequence[str | Path],
        batch_size: int = 16,
        sample_rate: int = 16000,
        num_workers: int = 4,
        device: str | torch.device = "cpu",
        normalize: bool = True,
        use_triton: bool = True,
    ) -> None:
        self.paths = [Path(p) for p in paths]
        self.batch_size = max(1, int(batch_size))
        self.sample_rate = sample_rate
        self.num_workers = max(1, int(num_workers))
        self.device = torch.device(device)
        self.normalize = normalize
        self.use_triton = use_triton

    def __len__(self) -> int:
        return math.ceil(len(self.paths) / self.batch_size)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor, list[Path]]]:
        with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
            for start in range(0, len(self.paths), self.batch_size):
                chunk = self.paths[start : start + self.batch_size]
                loaded = list(
                    pool.map(lambda p: load_audio_mono(p, self.sample_rate)[0], chunk)
                )
                lengths = torch.tensor([w.numel() for w in loaded], dtype=torch.long)
                max_len = int(lengths.max().item()) if len(loaded) > 0 else 1
                batch = torch.zeros((len(loaded), max_len), dtype=torch.float32)
                for i, wav in enumerate(loaded):
                    batch[i, : wav.numel()] = wav
                if self.device.type == "cuda":
                    batch = batch.pin_memory().to(self.device, non_blocking=True)
                    lengths = lengths.to(self.device, non_blocking=True)
                if self.normalize:
                    batch = rms_normalize_and_limit(batch, use_triton=self.use_triton)
                yield batch, lengths, chunk
