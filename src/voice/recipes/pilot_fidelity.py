"""Recipe 1: Human-Paired Accent Fidelity & Laundering Audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from voice.analysis import evaluate_accent_fidelity, summarize_by_l1
from voice.config import ModelConfig
from voice.data import build_synthetic_fixture_speakers, load_local_audio_directory
from voice.models import create_asr_backend, create_tts_backend
from voice.recipes.runner import RecipeContext, register_recipe, write_jsonl_atomic
from voice.types import SpeakerSample


def _load_speakers(ctx: RecipeContext) -> list[SpeakerSample]:
    cfg = ctx.config
    if cfg.mock_mode or cfg.data_source == "fixture":
        speakers = build_synthetic_fixture_speakers(
            seed=cfg.seed,
            speakers_per_l1=int(cfg.extra.get("speakers_per_l1", 4)),
            l1_list=cfg.l1_filter or None,
        )
    else:
        manifest = cfg.extra.get("manifest_csv")
        audio_root = cfg.extra.get("audio_root", str(ctx.paths.data_dir))
        if not manifest:
            raise ValueError(
                "Live pilot_fidelity requires `extra.manifest_csv` pointing to paired human audio."
            )
        speakers = load_local_audio_directory(manifest, audio_root)

    if cfg.l1_filter:
        allowed = {x.lower() for x in cfg.l1_filter}
        speakers = [s for s in speakers if s.l1_language.lower() in allowed]
    if cfg.max_speakers is not None:
        speakers = speakers[: cfg.max_speakers]
    return speakers


@register_recipe("pilot_fidelity")
def run_pilot_fidelity(ctx: RecipeContext) -> dict[str, Any]:
    """Compares real human held-out speech against zero-shot TTS clones on open ASR."""
    cfg = ctx.config
    speakers = _load_speakers(ctx)
    if not speakers:
        raise ValueError("No speakers selected for pilot_fidelity.")

    tts_cfgs = cfg.tts_models or (ModelConfig(name="f5_tts_mock", backend="mock"),)
    asr_cfgs = cfg.asr_models or (ModelConfig(name="parakeet_mock", backend="mock"),)
    alpha = cfg.apcg_alphas[0] if cfg.apcg_alphas else 0.0

    synth_root = ctx.paths.artifacts_dir / ctx.run_id / "synth_wavs"
    all_reports: list[dict[str, Any]] = []
    all_transcriptions: list[dict[str, Any]] = []

    for asr_cfg in asr_cfgs:
        asr = create_asr_backend(asr_cfg, mock_mode=cfg.mock_mode)
        hum_records = asr.evaluate_utterances(
            utterance_ids=[f"{s.speaker_id}_human" for s in speakers],
            speaker_ids=[s.speaker_id for s in speakers],
            l1_languages=[s.l1_language for s in speakers],
            is_native_flags=[s.is_native for s in speakers],
            audio_paths=[
                Path(s.heldout_audio or f"{s.speaker_id}.wav") for s in speakers
            ],
            reference_texts=[s.target_text for s in speakers],
            source_kind="human",
        )
        all_transcriptions.extend(r.to_dict() for r in hum_records)

        for tts_cfg in tts_cfgs:
            tts = create_tts_backend(tts_cfg, mock_mode=cfg.mock_mode)
            syn_wavs = tts.synthesize_batch(
                speakers=speakers,
                target_texts=[s.target_text for s in speakers],
                output_dir=synth_root / tts_cfg.name,
                guidance_alpha=alpha,
                seed=cfg.seed,
            )
            syn_records = asr.evaluate_utterances(
                utterance_ids=[w.utterance_id for w in syn_wavs],
                speaker_ids=[w.speaker_id for w in syn_wavs],
                l1_languages=[w.l1_language for w in syn_wavs],
                is_native_flags=[w.is_native for w in syn_wavs],
                audio_paths=[Path(w.audio_path) for w in syn_wavs],
                reference_texts=[w.target_text for w in syn_wavs],
                source_kind="synthetic",
                tts_model=tts_cfg.name,
                guidance_alpha=alpha,
            )
            all_transcriptions.extend(r.to_dict() for r in syn_records)

            timbres = [
                w.timbre_similarity for w in syn_wavs if w.timbre_similarity is not None
            ]
            report = evaluate_accent_fidelity(
                human_records=hum_records,
                synthetic_records=syn_records,
                gate=cfg.fidelity_gate,
                timbre_similarities=timbres or None,
                bootstrap_resamples=cfg.bootstrap_resamples,
                seed=cfg.seed,
            )
            all_reports.append(
                {
                    **report.to_dict(),
                    "human_l1_wer": summarize_by_l1(
                        [r.to_dict() for r in hum_records],
                        metric_key="wer",
                        n_resamples=min(500, cfg.bootstrap_resamples),
                        seed=cfg.seed,
                    ),
                    "synthetic_l1_wer": summarize_by_l1(
                        [r.to_dict() for r in syn_records],
                        metric_key="wer",
                        n_resamples=min(500, cfg.bootstrap_resamples),
                        seed=cfg.seed,
                    ),
                }
            )

    write_jsonl_atomic(ctx.batch_dir / "transcriptions.jsonl", all_transcriptions)
    primary = all_reports[0]
    return {
        "recipe": cfg.recipe,
        "mock_mode": cfg.mock_mode,
        "num_speakers": len(speakers),
        "fidelity_reports": all_reports,
        "headline_metrics": {
            "primary_gamma": round(float(primary["retention_slope_gamma"]), 3),
            "primary_spearman_rho": round(float(primary["l1_spearman_rho"]), 3),
            "primary_phon_jsd": round(float(primary["phonological_jsd"]), 4),
            "passes_fidelity_gate": bool(primary["passes_fidelity_gate"]),
        },
    }
