"""Build the paired human GMU dataset: one reference clip and one held-out clip per speaker.

Every GMU Speech Accent Archive speaker reads the same "Please call Stella" passage. We cut each
reading after its first two sentences ("... from the store:"):

* the **reference clip** (first two sentences) is what a voice-cloning TTS model listens to;
* the **target clip** (the rest) is the held-out human speech we later compare clones against.

The cut point comes from Whisper word timestamps aligned to the known passage, so it lands in the
pause after "store" even when a word or two is misrecognized.

Audio comes from the Archive's public OSF repositories (CC BY-NC-SA 4.0):
MP3 https://osf.io/yh23d, FLAC https://osf.io/e2j5y.
"""

from __future__ import annotations

import csv
import difflib
import re
import time
import urllib.request
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import soundfile as sf

from voice.data.corpora import STELLA_PASSAGE, STELLA_REF_TEXT, STELLA_TARGET_TEXT
from voice.data.taxonomy import canonicalize_l1

SAMPLE_RATE = 16000
SPEAKER_INFO_URL = "https://osf.io/download/9tupa/"  # speaker_information.xlsx on OSF
NATIVE_COUNTRIES = {"usa", "uk", "australia", "canada", "new zealand", "ireland"}

_WORD = re.compile(r"[a-z']+")


def normalize_words(text: str) -> list[str]:
    """Lowercase words without punctuation, as used for alignment and WER."""
    return _WORD.findall(text.lower().replace("’", "'"))


PASSAGE_WORDS = normalize_words(STELLA_PASSAGE)
# Index of "store", the last word of the reference part of the passage.
REF_LAST_INDEX = len(normalize_words(STELLA_REF_TEXT)) - 1


def _resource_csv(name: str) -> list[dict[str, str]]:
    path = resources.files("voice.data").joinpath("resources", name)
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_speaker_list(name: str = "hasini_gmu_speakers.csv") -> list[dict[str, str]]:
    """Speakers of the preliminary study: speaker_id, raw_language, country."""
    return _resource_csv(name)


def load_osf_index() -> dict[str, dict[str, str]]:
    """Maps speaker_id -> {format: download_url}; MP3 and FLAC folders of the OSF repositories."""
    index: dict[str, dict[str, str]] = {}
    for row in _resource_csv("gmu_osf_audio_index.csv"):
        index.setdefault(row["speaker_id"], {})[row["format"]] = row["download_url"]
    return index


def load_speaker_metadata(xlsx_path: str | Path) -> dict[str, dict[str, Any]]:
    """Reads the Archive's speaker_information.xlsx into speaker_id -> metadata."""
    import pandas as pd

    df = pd.read_excel(xlsx_path)
    out: dict[str, dict[str, Any]] = {}
    keep = [
        "native_language",
        "city",
        "country",
        "age",
        "gender",
        "onset_age",
        "english_residence",
        "length_of_residence",
        "learning_style",
    ]
    for _, row in df.iterrows():
        sid = str(row["speech_sample"]).rsplit(".", 1)[0]
        out[sid] = {k: (None if pd.isna(row[k]) else row[k]) for k in keep}
    return out


def fetch_file(url: str, dest: Path, retries: int = 3, pause_s: float = 0.3) -> None:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            tmp = dest.with_suffix(dest.suffix + ".part")
            req = urllib.request.Request(
                url, headers={"User-Agent": "voice-research/0.1"}
            )
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fh:
                fh.write(resp.read())
            tmp.replace(dest)
            time.sleep(pause_s)  # be polite to OSF
            return
        except Exception as exc:  # network hiccup: wait and retry
            last = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"download failed for {url}: {last}")


def download_speaker_audio(
    speaker_id: str,
    raw_dir: str | Path,
    index: dict[str, dict[str, str]] | None = None,
    upload_dir: str | Path | None = None,
) -> tuple[Path | None, str]:
    """Gets one speaker's recording. Returns (path, source) with source in
    {'cached', 'upload', 'osf_mp3', 'osf_flac', 'missing'}.

    Order: a file already in ``raw_dir``; a file you uploaded to ``upload_dir`` (any of
    .mp3/.flac/.wav/.m4a); the OSF MP3; the OSF FLAC.
    """
    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    for ext in ("mp3", "flac", "wav", "m4a"):
        p = raw / f"{speaker_id}.{ext}"
        if p.exists() and p.stat().st_size > 0:
            return p, "cached"
    if upload_dir is not None:
        for ext in ("mp3", "flac", "wav", "m4a"):
            p = Path(upload_dir) / f"{speaker_id}.{ext}"
            if p.exists() and p.stat().st_size > 0:
                return p, "upload"
    index = index if index is not None else load_osf_index()
    urls = index.get(speaker_id, {})
    for fmt in ("mp3", "flac"):
        if fmt in urls:
            dest = raw / f"{speaker_id}.{fmt}"
            fetch_file(urls[fmt], dest)
            return dest, f"osf_{fmt}"
    return None, "missing"


def load_wav16k(path: str | Path) -> np.ndarray:
    """Decodes MP3/FLAC/WAV to mono float32 at 16 kHz."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        wav = data.mean(axis=1)
    except Exception:  # older libsndfile without MP3: fall back to librosa/ffmpeg
        import librosa

        wav, sr = librosa.load(str(path), sr=None, mono=True)
    if sr != SAMPLE_RATE:
        import librosa

        wav = librosa.resample(
            np.asarray(wav, dtype=np.float32), orig_sr=sr, target_sr=SAMPLE_RATE
        )
    return np.asarray(wav, dtype=np.float32)


@dataclass
class SplitResult:
    split_s: float | None
    method: str  # 'anchor' | 'neighbor' | 'failed'
    ref_words_matched: (
        int  # passage words of the reference part found in the transcript
    )
    transcript: str
    window: tuple[float, float] | None = (
        None  # (end of "store", start of next word) per ASR
    )


def find_split_time(words: Sequence[tuple[str, float, float]]) -> SplitResult:
    """Finds the cut between "... from the store:" and "Six spoons ...".

    ``words`` are (word, start_s, end_s) from an ASR with word timestamps. The transcript is
    aligned to the passage; the cut sits halfway between the end of "store" and the start of the
    next spoken word. If "store" itself was misheard, the nearest matched neighbours are used.
    """
    hyp = []
    for w, s, e in words:
        for token in normalize_words(w):
            hyp.append((token, float(s), float(e)))
    transcript = " ".join(t for t, _, _ in hyp)
    if not hyp:
        return SplitResult(None, "failed", 0, transcript)

    matcher = difflib.SequenceMatcher(
        a=PASSAGE_WORDS, b=[t for t, _, _ in hyp], autojunk=False
    )
    ref_to_hyp: dict[int, int] = {}
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            ref_to_hyp[block.a + k] = block.b + k
    matched_ref = sum(1 for i in ref_to_hyp if i <= REF_LAST_INDEX)

    if REF_LAST_INDEX in ref_to_hyp:
        h = ref_to_hyp[REF_LAST_INDEX]
        end = hyp[h][2]
        nxt = hyp[h + 1][1] if h + 1 < len(hyp) else end
        return SplitResult(
            (end + max(end, nxt)) / 2,
            "anchor",
            matched_ref,
            transcript,
            (end, max(end, nxt)),
        )

    before = [i for i in ref_to_hyp if REF_LAST_INDEX - 3 <= i < REF_LAST_INDEX]
    after = [i for i in ref_to_hyp if REF_LAST_INDEX < i <= REF_LAST_INDEX + 3]
    if before and after:
        hb, ha = ref_to_hyp[max(before)], ref_to_hyp[min(after)]
        # Unmatched spoken words between the two anchors stand for the missing passage words
        # (including "store"); give the reference part its share of them.
        missing_ref = REF_LAST_INDEX - max(before)  # includes "store"
        missing_tgt = min(after) - REF_LAST_INDEX - 1
        gap = list(range(hb + 1, ha))
        take = round(len(gap) * missing_ref / (missing_ref + missing_tgt)) if gap else 0
        last_ref = gap[take - 1] if take > 0 else hb
        end = hyp[last_ref][2]
        start = hyp[last_ref + 1][1] if last_ref + 1 < len(hyp) else end
        return SplitResult(
            (end + max(end, start)) / 2,
            "neighbor",
            matched_ref,
            transcript,
            (end, max(end, start)),
        )
    return SplitResult(None, "failed", matched_ref, transcript)


def quietest_point(
    wav: np.ndarray, lo_s: float, hi_s: float, frame_s: float = 0.02
) -> float:
    """Time of the quietest 20 ms frame between ``lo_s`` and ``hi_s``: the pause between words.

    Whisper word timestamps can be off by a tenth of a second or more, which is enough to cut
    into the next word when a speaker runs "store" and "six" together.
    """
    lo, hi = max(0, int(lo_s * SAMPLE_RATE)), min(len(wav), int(hi_s * SAMPLE_RATE))
    n = int(frame_s * SAMPLE_RATE)
    hop = n // 2
    if hi - lo < n:
        return (lo_s + hi_s) / 2
    seg = wav[lo:hi]
    starts = np.arange(0, len(seg) - n + 1, hop)
    rms = np.array([np.sqrt(np.mean(seg[i : i + n] ** 2)) for i in starts])
    best = int(starts[int(np.argmin(rms))])
    return (lo + best + n / 2) / SAMPLE_RATE


SIX_LIKE = {
    "six",
    "sick",
    "sicks",
    "sex",
    "sixth",
    "sits",
    "seeks",
    "sis",
    "siks",
    "sixe",
}


def target_starts_right(words: Sequence[tuple[str, float, float]]) -> bool:
    """True when one of the first two words heard in the target clip sounds like "six"."""
    # Whisper often writes the number as a digit ("6 spoons"), so keep digits here.
    tokens = [t for w, _, _ in words for t in re.findall(r"[a-z0-9']+", w.lower())][:2]
    return any(
        t in SIX_LIKE
        or t == "6"
        or difflib.SequenceMatcher(a=t, b="six").ratio() >= 0.67
        for t in tokens
    )


class WordTimestampASR:
    """Whisper with word timestamps through the transformers pipeline."""

    def __init__(
        self, model_id: str = "openai/whisper-large-v3-turbo", device: str | None = None
    ):
        import torch
        from transformers import pipeline

        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model_id,
            dtype=dtype,
            device=device,
        )

    def words(
        self, wav: np.ndarray, max_s: float = 28.0
    ) -> list[tuple[str, float, float]]:
        """Word timestamps for the first ``max_s`` seconds: the cut after "store" comes well
        before that, and staying under Whisper's 30 s window keeps it fast and light on memory.
        """
        clip = wav[: int(max_s * SAMPLE_RATE)]
        out = self.pipe(
            {"raw": clip, "sampling_rate": SAMPLE_RATE},
            return_timestamps="word",
            generate_kwargs={"language": "en", "task": "transcribe"},
        )
        res = []
        for ch in out.get("chunks", []):
            s, e = ch["timestamp"]
            if s is None:
                continue
            res.append((ch["text"], float(s), float(e if e is not None else s)))
        return res


def qc_flag(
    split: SplitResult, ref_s: float, target_s: float, target_ok: bool = True
) -> str:
    """'ok' or a short reason to listen to the clip before using it."""
    reasons = []
    if split.method == "failed":
        return "no_split"
    if split.method != "anchor":
        reasons.append("store_misheard")
    if split.ref_words_matched < 9:  # the reference part has 14 words
        reasons.append("ref_words_low")
    if not 2.5 <= ref_s <= 15.0:
        reasons.append("ref_length")
    if target_s < 8.0:
        reasons.append("target_short")
    if not target_ok:
        reasons.append("target_start")
    return "ok" if not reasons else ";".join(reasons)


MANIFEST_COLUMNS = [
    "speaker_id",
    "corpus",
    "raw_language",
    "l1_language",
    "country",
    "is_native",
    "joshi_class",
    "language_family",
    "audio_source",
    "full_audio_path",
    "ref_audio_path",
    "target_audio_path",
    "ref_text",
    "target_text",
    "full_duration_s",
    "ref_duration_s",
    "target_duration_s",
    "split_s",
    "split_method",
    "ref_words_matched",
    "qc_flag",
    "whisper_transcript",
    "target_first_words",
    "age",
    "gender",
    "onset_age",
    "english_residence",
    "length_of_residence",
]


def build_paired_dataset(
    speakers: Iterable[dict[str, str]],
    out_root: str | Path,
    asr: WordTimestampASR | None = None,
    upload_dir: str | Path | None = None,
    metadata: dict[str, dict[str, Any]] | None = None,
    overrides: dict[str, float] | None = None,
    progress: bool = True,
) -> list[dict[str, Any]]:
    """Downloads, converts, splits and writes ``out_root/manifest.csv``. Safe to re-run: files
    already present are reused, so an interrupted Colab session picks up where it stopped.

    ``overrides`` maps speaker_id -> split time in seconds you chose by listening; it replaces
    the automatic split for that speaker.
    """
    out = Path(out_root)
    dirs = {k: out / "audio" / k for k in ("raw", "full", "ref", "target")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    index = load_osf_index()
    metadata = metadata or {}
    overrides = overrides or {}
    # Resume: keep finished speakers from an earlier run unless you gave them an override.
    done: dict[str, dict[str, Any]] = {}
    manifest_path = out / "manifest.csv"
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                files_ok = all(
                    r.get(k) and (out / r[k]).exists()
                    for k in ("ref_audio_path", "target_audio_path")
                )
                if files_ok and r["speaker_id"] not in overrides:
                    done[r["speaker_id"]] = r
    asr_holder: list[WordTimestampASR] = [asr] if asr is not None else []
    rows: list[dict[str, Any]] = []

    items = list(speakers)
    iterator: Iterable[dict[str, str]] = items
    if progress:
        from tqdm.auto import tqdm

        iterator = tqdm(items, desc="speakers")
    for sp in iterator:
        sid = sp["speaker_id"].strip()
        if sid in done:
            rows.append(done[sid])
            continue
        country = sp.get("country", "").strip()
        profile = canonicalize_l1(sp.get("raw_language", ""), country=country)
        is_native = country.lower() in NATIVE_COUNTRIES
        row: dict[str, Any] = {
            "speaker_id": sid,
            "corpus": "gmu_saa",
            "raw_language": sp.get("raw_language", ""),
            "l1_language": profile.l1_name,
            "country": country,
            "is_native": is_native,
            "joshi_class": profile.joshi_class,
            "language_family": profile.family,
            "ref_text": STELLA_REF_TEXT,
            "target_text": STELLA_TARGET_TEXT,
        }
        meta = metadata.get(sid, {})
        for k in (
            "age",
            "gender",
            "onset_age",
            "english_residence",
            "length_of_residence",
        ):
            row[k] = meta.get(k)

        src, source = download_speaker_audio(sid, dirs["raw"], index, upload_dir)
        row["audio_source"] = source
        if src is None:
            row["qc_flag"] = "missing_audio"
            rows.append(row)
            continue

        full_p, ref_p, tgt_p = (
            dirs[k] / f"{sid}.wav" for k in ("full", "ref", "target")
        )
        wav = load_wav16k(src)
        if not full_p.exists():
            sf.write(str(full_p), wav, SAMPLE_RATE)
        if not asr_holder:  # load Whisper only when there is work for it
            asr_holder.append(WordTimestampASR())
        split = find_split_time(asr_holder[0].words(wav))
        if sid in overrides:
            split = SplitResult(
                float(overrides[sid]),
                "manual",
                split.ref_words_matched,
                split.transcript,
            )
        row.update(
            full_audio_path=str(full_p.relative_to(out)),
            full_duration_s=round(len(wav) / SAMPLE_RATE, 2),
            split_method=split.method,
            ref_words_matched=split.ref_words_matched,
            whisper_transcript=split.transcript,
        )
        if split.split_s is None:
            row["qc_flag"] = "no_split"
            rows.append(row)
            continue
        asr_ = asr_holder[0] if asr_holder else None
        split_s = split.split_s
        if split.method != "manual" and split.window is not None:
            # snap to the pause between "store" and "six"
            split_s = quietest_point(wav, split.window[0] - 0.25, split.window[1])
        target_ok, first = True, ""
        for attempt in range(2):
            tgt_words = (
                asr_.words(wav[int(split_s * SAMPLE_RATE) :], max_s=3.0) if asr_ else []
            )
            first = " ".join(w.strip() for w, _, _ in tgt_words[:3])
            target_ok = split.method == "manual" or target_starts_right(tgt_words)
            if target_ok or attempt == 1:
                break
            # cut landed inside "six": look for the pause a little earlier and check again
            split_s = quietest_point(wav, split_s - 0.6, split_s - 0.05)
        split = SplitResult(
            split_s,
            split.method,
            split.ref_words_matched,
            split.transcript,
            split.window,
        )
        cut = int(round(split.split_s * SAMPLE_RATE))
        ref_wav, tgt_wav = wav[:cut], wav[cut:]
        sf.write(str(ref_p), ref_wav, SAMPLE_RATE)
        sf.write(str(tgt_p), tgt_wav, SAMPLE_RATE)
        ref_s, tgt_s = len(ref_wav) / SAMPLE_RATE, len(tgt_wav) / SAMPLE_RATE
        row.update(
            ref_audio_path=str(ref_p.relative_to(out)),
            target_audio_path=str(tgt_p.relative_to(out)),
            ref_duration_s=round(ref_s, 2),
            target_duration_s=round(tgt_s, 2),
            split_s=round(split.split_s, 3),
            target_first_words=first,
            qc_flag=(
                "ok"
                if split.method == "manual"
                else qc_flag(split, ref_s, tgt_s, target_ok)
            ),
        )
        rows.append(row)

    with (out / "manifest.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in MANIFEST_COLUMNS})
    return rows


def split_result_dict(split: SplitResult) -> dict[str, Any]:
    return asdict(split)
