"""Recipe 2: Calibrate APCG guidance alpha* against the Human-Paired Fidelity Gate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from voice.analysis import evaluate_accent_fidelity, select_calibrated_alpha
from voice.config import ModelConfig
from voice.models import create_asr_backend, create_tts_backend
from voice.recipes.pilot_fidelity import _load_speakers
from voice.recipes.runner import RecipeContext, register_recipe, write_json_atomic
from voice.types import FidelityReport


@register_recipe("apcg_calibration")
def run_apcg_calibration(ctx: RecipeContext) -> dict[str, Any]:
    """Sweeps APCG guidance weights alpha and solves for calibrated alpha*."""
    cfg = ctx.config
    speakers = _load_speakers(ctx)
    tts_cfg = (
        cfg.tts_models[0] if cfg.tts_models else ModelConfig("f5_tts_mock", "mock")
    )
    asr_cfg = (
        cfg.asr_models[0] if cfg.asr_models else ModelConfig("parakeet_mock", "mock")
    )
    alphas = (
        cfg.apcg_alphas
        if len(cfg.apcg_alphas) > 1
        else (-0.4, 0.0, 0.4, 0.75, 1.1, 1.8)
    )

    asr = create_asr_backend(asr_cfg, mock_mode=cfg.mock_mode)
    tts = create_tts_backend(tts_cfg, mock_mode=cfg.mock_mode)
    synth_root = ctx.paths.artifacts_dir / ctx.run_id / "apcg_sweep"

    hum_records = asr.evaluate_utterances(
        utterance_ids=[f"{s.speaker_id}_human" for s in speakers],
        speaker_ids=[s.speaker_id for s in speakers],
        l1_languages=[s.l1_language for s in speakers],
        is_native_flags=[s.is_native for s in speakers],
        audio_paths=[Path(s.heldout_audio or f"{s.speaker_id}.wav") for s in speakers],
        reference_texts=[s.target_text for s in speakers],
        source_kind="human",
    )

    sweep_reports: list[FidelityReport] = []
    for alpha in alphas:
        syn_wavs = tts.synthesize_batch(
            speakers=speakers,
            target_texts=[s.target_text for s in speakers],
            output_dir=synth_root / f"alpha_{alpha:+.2f}",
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
        timbres = [
            w.timbre_similarity for w in syn_wavs if w.timbre_similarity is not None
        ]
        rep = evaluate_accent_fidelity(
            human_records=hum_records,
            synthetic_records=syn_records,
            gate=cfg.fidelity_gate,
            timbre_similarities=timbres or None,
            bootstrap_resamples=cfg.bootstrap_resamples,
            seed=cfg.seed,
        )
        sweep_reports.append(rep)

    best_report, passed = select_calibrated_alpha(sweep_reports, gate=cfg.fidelity_gate)
    curve = [r.to_dict() for r in sweep_reports]
    write_json_atomic(ctx.batch_dir / "apcg_curve.json", curve)

    baseline_zero = next(
        (r for r in sweep_reports if abs(r.guidance_alpha) < 1e-6), sweep_reports[0]
    )
    return {
        "recipe": cfg.recipe,
        "mock_mode": cfg.mock_mode,
        "asr_model": asr_cfg.name,
        "tts_model": tts_cfg.name,
        "num_speakers": len(speakers),
        "baseline_alpha_0": baseline_zero.to_dict(),
        "calibrated_best": best_report.to_dict(),
        "calibration_passed_all_gates": passed,
        "sweep_curve": curve,
        "headline_metrics": {
            "baseline_gamma": round(baseline_zero.retention_slope_gamma, 3),
            "calibrated_alpha": round(best_report.guidance_alpha, 3),
            "calibrated_gamma": round(best_report.retention_slope_gamma, 3),
            "calibrated_spearman_rho": round(best_report.l1_spearman_rho, 3),
            "passed_all_gates": passed,
        },
    }
