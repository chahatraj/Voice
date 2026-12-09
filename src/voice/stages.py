"""One helper per pipeline stage, used by the meeting notebooks (``notebooks/meetings``).

Every stage reads and writes plain CSV files under one project folder (on Colab:
``MyDrive/voice_project``) and is resumable: re-running skips rows already finished.

    m01  gmu_paired/manifest.csv            (voice.data.gmu_build)
    m02  results/asr_human.csv              transcribe the held-out human clips
    m03  synth/target/cfg2.0/*.wav          clone each speaker saying the held-out text
         results/clones.csv
    m04  results/asr_clones.csv             transcribe the clones; compare gaps (fidelity)
    m05  results/sweep.csv, calibration.json  guidance-strength sweep, pick a setting
    m06  synth/commands/... , results/commands.csv   the 32 commands in every accent
    m07  results/agent.csv                  recognizer + agent on the commands
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import soundfile as sf

from voice.analysis.fidelity import evaluate_accent_fidelity, select_calibrated_alpha
from voice.analysis.stats import bootstrap_mean_ci
from voice.analysis.wer import score_transcript
from voice.config import FidelityGateConfig
from voice.data.gmu_build import SAMPLE_RATE, load_wav16k
from voice.types import AgentTaskSpec, ToolCall, TranscriptionRecord

# ---------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------


def load_dataset(data_dir: str | Path, usable_only: bool = True) -> pd.DataFrame:
    """The meeting-1 manifest; by default only speakers whose cut passed the checks."""
    df = pd.read_csv(Path(data_dir) / "manifest.csv")
    if usable_only:
        df = df[df.qc_flag.eq("ok")].copy()
    df["is_native"] = df.is_native.astype(str).str.lower().eq("true")
    df["group"] = np.where(df.is_native, "Native English", df.country)
    return df.reset_index(drop=True)


def take_per_group(
    df: pd.DataFrame, per_group: int | None, by: str = "group", seed: int = 0
) -> pd.DataFrame:
    """At most ``per_group`` speakers from each group (all when None), same picks every run."""
    if per_group is None:
        return df
    return (
        df.sample(frac=1.0, random_state=seed)
        .groupby(by, group_keys=False)
        .head(per_group)
        .sort_values(["group", "speaker_id"])
        .reset_index(drop=True)
    )


def _append_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def _done_keys(path: Path, key_cols: Sequence[str]) -> set[tuple[str, ...]]:
    if not path.exists():
        return set()
    done = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {tuple(r) for r in done[list(key_cols)].itertuples(index=False)}


def _cuda_dtype():
    import torch

    if not torch.cuda.is_available():
        return "cpu", torch.float32
    # T4 (free Colab) has no fast bfloat16; float16 is the safe choice everywhere.
    return "cuda:0", torch.float16


# ---------------------------------------------------------------------------------------
# Speech recognition (m02, m04, m05, m07)
# ---------------------------------------------------------------------------------------

ASR_MODELS = {
    # multilingual, trained on ~5M hours of web audio
    "whisper": "openai/whisper-large-v3-turbo",
    # English only, trained on 960 hours of audiobooks read by (mostly US) native speakers
    "wav2vec2": "facebook/wav2vec2-large-960h-lv60-self",
}


class SpeechRecognizer:
    """An open speech recognizer through the transformers pipeline."""

    def __init__(self, name: str = "whisper", batch_size: int = 8):
        from transformers import pipeline

        self.name = name
        self.repo_id = ASR_MODELS.get(name, name)
        self.is_whisper = "whisper" in self.repo_id
        device, dtype = _cuda_dtype()
        self.batch_size = batch_size
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=self.repo_id,
            dtype=dtype,
            device=device,
        )

    def transcribe(self, wavs: Sequence[np.ndarray]) -> list[str]:
        if not self.is_whisper:
            outs = self.pipe(
                [{"raw": w, "sampling_rate": SAMPLE_RATE} for w in wavs],
                batch_size=self.batch_size,
                chunk_length_s=30,
            )
            return [str(o.get("text", "")).strip() for o in outs]
        # Whisper hears 30 s at a time: batch the short clips, read longer ones on their own.
        gen = {"language": "en", "task": "transcribe"}
        texts: list[str] = [""] * len(wavs)
        short = [i for i, w in enumerate(wavs) if len(w) <= 30 * SAMPLE_RATE]
        if short:
            outs = self.pipe(
                [{"raw": wavs[i], "sampling_rate": SAMPLE_RATE} for i in short],
                batch_size=self.batch_size,
                generate_kwargs=gen,
            )
            for i, o in zip(short, outs):
                texts[i] = str(o.get("text", "")).strip()
        for i in (i for i in range(len(wavs)) if i not in set(short)):
            x = {"raw": wavs[i], "sampling_rate": SAMPLE_RATE}
            try:  # Whisper's own long-form decoding
                o = self.pipe(x, return_timestamps=True, generate_kwargs=gen)
            except Exception:  # older/newer transformers: fall back to 30 s chunks
                o = self.pipe(x, chunk_length_s=30, generate_kwargs=gen)
            texts[i] = str(o.get("text", "")).strip()
        return texts


def transcribe_table(
    items: pd.DataFrame,
    audio_col: str,
    text_col: str,
    asr: SpeechRecognizer,
    out_csv: str | Path,
    root: str | Path,
    key_cols: Sequence[str] = ("speaker_id",),
    keep_cols: Sequence[str] = (),
    chunk: int = 32,
) -> pd.DataFrame:
    """Transcribes ``items[audio_col]`` (paths under ``root``), scores against
    ``items[text_col]`` and appends to ``out_csv``. Rows already there are skipped."""
    from tqdm.auto import tqdm

    out_csv, root = Path(out_csv), Path(root)
    keys = list(key_cols) + ["asr_model"]
    done = _done_keys(out_csv, keys)
    todo = [
        r
        for r in items.to_dict("records")
        if tuple(str(r[k]) for k in key_cols) + (asr.name,) not in done
    ]
    for start in tqdm(range(0, len(todo), chunk), desc=f"{asr.name}", disable=not todo):
        batch = todo[start : start + chunk]
        hyps = asr.transcribe([load_wav16k(root / r[audio_col]) for r in batch])
        rows = []
        for r, hyp in zip(batch, hyps):
            s = score_transcript(r[text_col], hyp, normalize_numerals=True)
            row = {k: r[k] for k in key_cols}
            row.update({k: r[k] for k in keep_cols if k not in row})
            row.update(
                asr_model=asr.name,
                reference=r[text_col],
                transcript=hyp,
                wer=round(float(s["wer"]), 4),
                accuracy_pct=round(float(s["accuracy_pct"]), 2),
                wrong_words=", ".join(s["wrong_words"]),
            )
            rows.append(row)
        _append_rows(out_csv, rows)
    return pd.read_csv(out_csv)


def group_summary(
    df: pd.DataFrame, value: str = "accuracy_pct", by: Sequence[str] = ("group",)
) -> pd.DataFrame:
    """n, mean and 95% bootstrap interval of ``value`` per group."""
    rows = []
    for key, g in df.groupby(list(by)):
        mean, lo, hi = bootstrap_mean_ci(
            g[value].astype(float).tolist(), n_resamples=1000
        )
        key = key if isinstance(key, tuple) else (key,)
        rows.append(
            {
                **dict(zip(by, key)),
                "n": len(g),
                "mean": mean,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return pd.DataFrame(rows, columns=[*by, "n", "mean", "ci_low", "ci_high"]).round(2)


# ---------------------------------------------------------------------------------------
# Voice cloning (m03, m05, m06)
# ---------------------------------------------------------------------------------------

F5_MAX_REF_S = (
    11.5  # F5-TTS cuts longer prompts at 12 s, which breaks the prompt transcript
)


class VoiceCloner:
    """F5-TTS zero-shot voice cloning: speaks new text in the voice of a reference clip."""

    def __init__(self, model: str = "F5TTS_v1_Base"):
        from f5_tts.api import F5TTS

        device, _ = _cuda_dtype()
        self.model = model
        self.tts = F5TTS(model=model, device=device)

    def clone(
        self,
        ref_audio: str | Path,
        ref_text: str,
        text: str,
        out_path: str | Path,
        cfg_strength: float = 2.0,
        nfe_step: int = 32,
        seed: int = 0,
    ) -> float:
        """Writes a 16 kHz WAV; returns its duration in seconds."""
        # F5-TTS tends to drop the last words of short text that lacks final punctuation.
        text = text.strip()
        if text and text[-1] not in ".!?":
            text += "."
        import contextlib
        import io

        # F5-TTS sets the length from the speaker's pace; for a fast speaker saying a short
        # command that estimate is too short and the last words get cut. Give short texts at
        # least 0.4 s per word; longer texts keep the speaker's own pace.
        fix_duration = None
        n_words = len(text.split())
        if n_words < 12:
            ref_s = sf.info(str(ref_audio)).duration
            est = ref_s * len(text.encode()) / max(1, len(ref_text.encode()))
            if 0.4 * n_words > est:
                fix_duration = ref_s + 0.4 * n_words
        quiet = io.StringIO()  # F5-TTS prints every input text
        with contextlib.redirect_stdout(quiet):
            wav, sr, _ = self.tts.infer(
                ref_file=str(ref_audio),
                ref_text=ref_text,
                gen_text=text,
                cfg_strength=cfg_strength,
                nfe_step=nfe_step,
                seed=seed,
                fix_duration=fix_duration,
                show_info=lambda *a, **k: None,
            )
        wav = np.asarray(wav, dtype=np.float32)
        if sr != SAMPLE_RATE:
            import librosa

            wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), wav, SAMPLE_RATE)
        return len(wav) / SAMPLE_RATE


def clone_table(
    items: pd.DataFrame,
    cloner: VoiceCloner,
    out_csv: str | Path,
    root: str | Path,
    out_subdir: str,
    text_col: str = "target_text",
    item_col: str | None = None,
    cfg_strength: float = 2.0,
    nfe_step: int = 32,
    data_root: str | Path | None = None,
) -> pd.DataFrame:
    """Clones every row: the speaker's reference clip says ``row[text_col]``.

    Files go to ``root/out_subdir/<speaker_id>[__<item>].wav``; ``out_csv`` gets one row per
    clone. Reference clips are read from ``data_root`` (default ``root/gmu_paired``, the
    meeting-1 dataset). Rows already in ``out_csv`` are skipped. Speakers whose reference clip is longer
    than F5-TTS accepts are recorded with status ``ref_too_long`` and not cloned.
    """
    from tqdm.auto import tqdm

    out_csv, root = Path(out_csv), Path(root)
    data_root = Path(data_root) if data_root is not None else root / "gmu_paired"
    setting = f"cfg{cfg_strength:g}"
    keys = ("speaker_id", "item", "setting")
    done = _done_keys(out_csv, keys)
    todo = []
    for r in items.to_dict("records"):
        item = str(r[item_col]) if item_col else "target"
        if (str(r["speaker_id"]), item, setting) not in done:
            todo.append((r, item))
    for i, (r, item) in enumerate(
        tqdm(todo, desc=f"cloning ({setting})", disable=not todo)
    ):
        name = r["speaker_id"] if item == "target" else f"{r['speaker_id']}__{item}"
        rel = Path(out_subdir) / f"{name}.wav"
        row = {
            "speaker_id": r["speaker_id"],
            "item": item,
            "setting": setting,
            "cfg_strength": cfg_strength,
            "group": r["group"],
            "l1_language": r["l1_language"],
            "is_native": r["is_native"],
            "text": r[text_col],
            "audio_path": str(rel),
        }
        if float(r["ref_duration_s"]) > F5_MAX_REF_S:
            row.update(duration_s="", status="ref_too_long")
        else:
            dur = cloner.clone(
                data_root / r["ref_audio_path"],
                r["ref_text"],
                r[text_col],
                root / rel,
                cfg_strength=cfg_strength,
                nfe_step=nfe_step,
                seed=i,
            )
            row.update(duration_s=round(dur, 2), status="ok")
        _append_rows(out_csv, [row])
    return pd.read_csv(out_csv)


def speaker_similarity(
    pairs: Iterable[tuple[str | Path, str | Path]], device: str | None = None
) -> list[float]:
    """Cosine similarity of speaker embeddings (SpeechBrain ECAPA) for (clone, human) pairs.
    About 0.75 and above: most listeners would say it is the same voice."""
    import torch
    from speechbrain.inference.speaker import EncoderClassifier

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    enc = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": dev}
    )
    sims = []
    with torch.inference_mode():
        for a, b in pairs:
            ea, eb = (
                enc.encode_batch(
                    torch.from_numpy(load_wav16k(p)).unsqueeze(0).to(dev)
                ).squeeze()
                for p in (a, b)
            )
            sims.append(float(torch.nn.functional.cosine_similarity(ea, eb, dim=0)))
    return sims


# ---------------------------------------------------------------------------------------
# Fidelity: does the clone keep the human accent gap? (m04, m05)
# ---------------------------------------------------------------------------------------


def _records(
    df: pd.DataFrame, source_kind: str, group_col: str
) -> list[TranscriptionRecord]:
    out = []
    for r in df.to_dict("records"):
        out.append(
            TranscriptionRecord(
                utterance_id=f"{r['speaker_id']}_{source_kind}",
                speaker_id=str(r["speaker_id"]),
                l1_language=str(r[group_col]),
                is_native=bool(r["is_native"]),
                source_kind=source_kind,
                asr_model=str(r["asr_model"]),
                tts_model=r.get("setting") if source_kind == "synthetic" else None,
                guidance_alpha=(
                    float(r["cfg_strength"]) if "cfg_strength" in r else None
                ),
                reference_text=str(r["reference"]),
                hypothesis_text=str(r["transcript"]),
                wer=float(r["wer"]),
                cer=float("nan"),
                accuracy_pct=float(r["accuracy_pct"]),
                substitutions=0,
                deletions=0,
                insertions=0,
                num_ref_words=len(str(r["reference"]).split()),
                latency_s=0.0,
                wrong_words=tuple(
                    w
                    for w in str(r.get("wrong_words", "")).split(", ")
                    if w and w != "nan"
                ),
                status="ok",
            )
        )
    return out


def fidelity_report(
    human: pd.DataFrame,
    clones: pd.DataFrame,
    group_col: str = "group",
    timbre: Sequence[float] | None = None,
    gate: FidelityGateConfig | None = None,
):
    """Compares, per group, the human recognition gap to native speakers with the clone gap.

    Returns (report, table): ``report.retention_slope_gamma`` near 1 means clones keep the real
    gaps; below 1 means cloning softens accents. Only speakers present in both are used.
    """
    both = set(human.speaker_id) & set(clones.speaker_id)
    hum = human[human.speaker_id.isin(both)]
    syn = clones[clones.speaker_id.isin(both)]
    report = evaluate_accent_fidelity(
        _records(hum, "human", group_col),
        _records(syn, "synthetic", group_col),
        gate=gate,
        timbre_similarities=timbre,
        bootstrap_resamples=1000,
    )
    nat_h = hum[hum.is_native].wer.mean()
    nat_s = syn[syn.is_native].wer.mean()
    rows = []
    for g in sorted(set(hum[group_col]) - {"Native English"}):
        h, s = hum[hum[group_col] == g], syn[syn[group_col] == g]
        if len(h) and len(s):
            rows.append(
                {
                    group_col: g,
                    "n": len(h),
                    "human_gap_pts": round(100 * (h.wer.mean() - nat_h), 2),
                    "clone_gap_pts": round(100 * (s.wer.mean() - nat_s), 2),
                }
            )
    return report, pd.DataFrame(rows)


def pick_setting(reports: Sequence[Any], gate: FidelityGateConfig | None = None):
    """The guidance setting whose clones keep the human gaps best (slope closest to 1)
    without making native speakers' clones harder to recognize."""
    return select_calibrated_alpha(reports, gate=gate)


def save_json(obj: dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=float))


# ---------------------------------------------------------------------------------------
# Agent (m07)
# ---------------------------------------------------------------------------------------

_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "thirty": 30, "fifty": 50, "sixty": 60,
    "first": 1, "second": 2, "third": 3, "sixth": 6, "thirteenth": 13,
}  # fmt: skip


def tool_catalog(tasks: Sequence[AgentTaskSpec]) -> dict[str, dict[str, str]]:
    """tool name -> {argument: 'string' | 'integer'}, from the task suite's expected calls."""
    cat: dict[str, dict[str, str]] = {}
    for t in tasks:
        args = cat.setdefault(t.expected_call.tool_name, {})
        for k, v in t.expected_call.arguments.items():
            args[k] = "integer" if isinstance(v, int) else "string"
    return cat


def _norm_value(v: Any, kind: str) -> Any:
    if kind == "integer":
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return int(v)
        s = str(v).strip().lower()
        if s.isdigit():
            return int(s)
        return _NUM_WORDS.get(s, s)
    return re.sub(r"\s+", " ", str(v).strip().lower())


def normalize_call(
    raw: dict[str, Any] | None, catalog: dict[str, dict[str, str]]
) -> ToolCall | None:
    """Turns the agent's JSON into a ToolCall with values in the suite's format."""
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("tool", raw.get("tool_name", ""))).strip()
    args = raw.get("arguments", {}) or {}
    spec = catalog.get(name, {})
    clean = {k: _norm_value(v, spec.get(k, "string")) for k, v in args.items()}
    return ToolCall(name, clean)


class ToolAgent:
    """A small open instruction-tuned LLM that turns a spoken command into one tool call."""

    def __init__(
        self,
        tasks: Sequence[AgentTaskSpec],
        model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device, dtype = _cuda_dtype()
        self.model_id = model_id
        self.catalog = tool_catalog(tasks)
        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(
            device
        )
        self.model.eval()
        self.torch = torch
        tools = "\n".join(
            f"- {name}(" + ", ".join(f"{a}: {t}" for a, t in args.items()) + ")"
            for name, args in sorted(self.catalog.items())
        )
        self.system = (
            "You are the action layer of a voice assistant. You receive the text a speech "
            "recognizer produced from a user's spoken command. Call exactly one tool.\n"
            f"Tools:\n{tools}\n"
            'Reply with JSON only: {"tool": "<name>", "arguments": {...}}. '
            "Use lowercase strings and plain integers. If a value is not stated, use null."
        )

    def __call__(
        self, transcripts: Sequence[str], batch_size: int = 16
    ) -> list[ToolCall | None]:
        out: list[ToolCall | None] = []
        for i in range(0, len(transcripts), batch_size):
            prompts = [
                self.tok.apply_chat_template(
                    [
                        {"role": "system", "content": self.system},
                        {"role": "user", "content": t},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for t in transcripts[i : i + batch_size]
            ]
            enc = self.tok(prompts, return_tensors="pt", padding=True).to(
                self.model.device
            )
            with self.torch.inference_mode():
                gen = self.model.generate(**enc, max_new_tokens=96, do_sample=False)
            for text in self.tok.batch_decode(
                gen[:, enc.input_ids.shape[1] :], skip_special_tokens=True
            ):
                m = re.search(r"\{.*\}", text, flags=re.S)
                try:
                    out.append(
                        normalize_call(
                            json.loads(m.group(0)) if m else None, self.catalog
                        )
                    )
                except json.JSONDecodeError:
                    out.append(None)
        return out


def _words(v: Any) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(v).lower()))


def argument_matches(expected: Any, predicted: Any) -> bool:
    """Numbers must be equal; for text, every expected word must appear in the answer
    ("drafts" matches "witness drafts", "tasks" does not match "tax")."""
    if isinstance(expected, bool):
        truth = {True: {"true", "yes", "1"}, False: {"false", "no", "0"}}[expected]
        return str(predicted).strip().lower() in truth
    if isinstance(expected, (int, float)):
        try:
            return float(predicted) == float(expected)
        except (TypeError, ValueError):
            return False
    if isinstance(expected, (list, dict)):
        return json.dumps(expected, sort_keys=True) == json.dumps(
            predicted, sort_keys=True
        )
    return bool(_words(expected)) and _words(expected) <= _words(predicted)


def score_calls(
    tasks_by_id: dict[str, AgentTaskSpec],
    task_ids: Sequence[str],
    calls: Sequence[ToolCall | None],
) -> list[dict[str, Any]]:
    """Exact-match scoring of predicted tool calls against the expected ones."""
    rows = []
    for tid, call in zip(task_ids, calls):
        exp = tasks_by_id[tid].expected_call
        tool_ok = call is not None and call.tool_name == exp.tool_name
        args_ok = tool_ok and all(
            argument_matches(v, call.arguments.get(k)) for k, v in exp.arguments.items()
        )
        rows.append(
            {
                "predicted": json.dumps(call.to_dict()) if call else "",
                "tool_ok": tool_ok,
                "success": bool(args_ok),
                "failure": (
                    "none"
                    if args_ok
                    else ("wrong_tool" if not tool_ok else "wrong_argument")
                ),
            }
        )
    return rows


def amplification_table(
    agent: pd.DataFrame, by: str = "group", success_col: str = "success"
) -> pd.DataFrame:
    """Per group: word error gap and task failure gap to native speakers, and their ratio
    (EAR = failure gap / word error gap; above 1 means errors hit the words that matter).
    """
    nat = agent[agent.is_native]
    nat_wer, nat_fail = nat.wer.mean(), 1 - nat[success_col].mean()
    rows = []
    for g, d in agent[~agent.is_native].groupby(by):
        d_wer = d.wer.mean() - nat_wer
        d_fail = (1 - d[success_col].mean()) - nat_fail
        rows.append(
            {
                by: g,
                "commands": len(d),
                "wer_gap_pts": round(100 * d_wer, 1),
                "failure_gap_pts": round(100 * d_fail, 1),
                "EAR": (
                    round(d_fail / max(d_wer, 0.005), 2) if d_wer > 0 else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


def chosen_setting(path: str | Path, default: float = 2.0) -> float:
    """cfg_strength picked in meeting 5 (default F5-TTS setting until then)."""
    p = Path(path)
    if p.exists():
        return float(json.loads(p.read_text()).get("cfg_strength", default))
    return default


__all__ = [
    "ASR_MODELS",
    "SpeechRecognizer",
    "ToolAgent",
    "VoiceCloner",
    "amplification_table",
    "chosen_setting",
    "clone_table",
    "fidelity_report",
    "group_summary",
    "load_dataset",
    "normalize_call",
    "pick_setting",
    "save_json",
    "score_calls",
    "speaker_similarity",
    "take_per_group",
    "tool_catalog",
    "transcribe_table",
]
