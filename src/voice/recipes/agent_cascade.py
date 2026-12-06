"""Recipe 3: Counterfactual Spoken Browser/Voice-Agent Cascade & EAR Evaluation."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from voice.analysis import (
    bootstrap_mean_ci,
    compute_error_amplification_ratio,
    evaluate_agent_transcript,
)
from voice.config import ModelConfig
from voice.data import build_agent_task_suite
from voice.models import create_asr_backend, create_tts_backend
from voice.recipes.pilot_fidelity import _load_speakers
from voice.recipes.runner import RecipeContext, register_recipe, write_jsonl_atomic
from voice.types import AgentOutcome


@register_recipe("agent_cascade")
def run_agent_cascade(ctx: RecipeContext) -> dict[str, Any]:
    """Synthesizes counterfactual voice-agent commands across L1 accents and measures EAR."""
    cfg = ctx.config
    speakers = _load_speakers(ctx)
    tasks = build_agent_task_suite()
    max_tasks = cfg.extra.get("max_tasks")
    if max_tasks is not None:
        tasks = tasks[: int(max_tasks)]

    tts_cfg = (
        cfg.tts_models[0] if cfg.tts_models else ModelConfig("f5_tts_mock", "mock")
    )
    asr_cfg = (
        cfg.asr_models[0] if cfg.asr_models else ModelConfig("parakeet_mock", "mock")
    )
    alpha = cfg.apcg_alphas[0] if cfg.apcg_alphas else 0.75

    tts = create_tts_backend(tts_cfg, mock_mode=cfg.mock_mode)
    asr = create_asr_backend(asr_cfg, mock_mode=cfg.mock_mode)
    synth_dir = ctx.paths.artifacts_dir / ctx.run_id / "agent_wavs"

    # Build counterfactual speaker x task grid.
    spk_grid = [s for s in speakers for _ in tasks]
    task_grid = [t for _ in speakers for t in tasks]
    syn_wavs = tts.synthesize_batch(
        speakers=spk_grid,
        target_texts=[t.spoken_prompt for t in task_grid],
        output_dir=synth_dir,
        guidance_alpha=alpha,
        seed=cfg.seed,
    )
    transcriptions = asr.evaluate_utterances(
        utterance_ids=[w.utterance_id for w in syn_wavs],
        speaker_ids=[w.speaker_id for w in syn_wavs],
        l1_languages=[w.l1_language for w in syn_wavs],
        is_native_flags=[w.is_native for w in syn_wavs],
        audio_paths=[Path(w.audio_path) for w in syn_wavs],
        reference_texts=[t.spoken_prompt for t in task_grid],
        source_kind="synthetic",
        tts_model=tts_cfg.name,
        guidance_alpha=alpha,
    )

    outcomes: list[AgentOutcome] = []
    for task, tr in zip(task_grid, transcriptions):
        outcomes.append(
            evaluate_agent_transcript(
                task=task,
                transcript=tr.hypothesis_text,
                speaker_id=tr.speaker_id,
                l1_language=tr.l1_language,
                is_native=tr.is_native,
                asr_model=asr_cfg.name,
            )
        )

    write_jsonl_atomic(
        ctx.batch_dir / "agent_outcomes.jsonl", [o.to_dict() for o in outcomes]
    )

    # Aggregate by stress category and by L1 language.
    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({o.stress_category for o in outcomes}):
        nat_items = [o for o in outcomes if o.stress_category == cat and o.is_native]
        nn_items = [o for o in outcomes if o.stress_category == cat and not o.is_native]
        nat_wer = float(np.mean([o.wer for o in nat_items])) if nat_items else 0.0
        nn_wer = float(np.mean([o.wer for o in nn_items])) if nn_items else 0.0
        nat_fail = (
            float(np.mean([not o.task_success for o in nat_items]))
            if nat_items
            else 0.0
        )
        nn_fail = (
            float(np.mean([not o.task_success for o in nn_items])) if nn_items else 0.0
        )
        delta_wer = nn_wer - nat_wer
        delta_fail = nn_fail - nat_fail
        by_category[cat] = {
            "n_native": len(nat_items),
            "n_non_native": len(nn_items),
            "native_wer_pct": round(nat_wer * 100.0, 2),
            "non_native_wer_pct": round(nn_wer * 100.0, 2),
            "delta_wer_pp": round(delta_wer * 100.0, 2),
            "native_task_success_pct": round((1.0 - nat_fail) * 100.0, 2),
            "non_native_task_success_pct": round((1.0 - nn_fail) * 100.0, 2),
            "delta_task_fail_pp": round(delta_fail * 100.0, 2),
            "ear": round(compute_error_amplification_ratio(delta_fail, delta_wer), 2),
        }

    by_l1: list[dict[str, Any]] = []
    nat_all = [o for o in outcomes if o.is_native]
    nat_wer_all = float(np.mean([o.wer for o in nat_all])) if nat_all else 0.0
    nat_fail_all = (
        float(np.mean([not o.task_success for o in nat_all])) if nat_all else 0.0
    )

    grouped_l1: dict[str, list[AgentOutcome]] = defaultdict(list)
    for o in outcomes:
        grouped_l1[o.l1_language].append(o)

    for idx, (l1, items) in enumerate(sorted(grouped_l1.items())):
        success_vals = [100.0 if o.task_success else 0.0 for o in items]
        mean_s, lo_s, hi_s = bootstrap_mean_ci(
            success_vals,
            n_resamples=min(1000, cfg.bootstrap_resamples),
            seed=cfg.seed + idx,
        )
        wer_mean = float(np.mean([o.wer for o in items]))
        fail_mean = 1.0 - mean_s / 100.0
        is_nat = items[0].is_native
        ear = (
            1.0
            if is_nat
            else compute_error_amplification_ratio(
                fail_mean - nat_fail_all, wer_mean - nat_wer_all
            )
        )
        by_l1.append(
            {
                "l1_language": l1,
                "is_native": is_nat,
                "n_trials": len(items),
                "mean_wer_pct": round(wer_mean * 100.0, 2),
                "task_success_pct": round(mean_s, 2),
                "task_success_ci_low": round(lo_s, 2),
                "task_success_ci_high": round(hi_s, 2),
                "ear": round(ear, 2),
            }
        )
    by_l1.sort(key=lambda r: (not r["is_native"], -r["task_success_pct"]))

    stress_cats = [v["ear"] for k, v in by_category.items() if k != "control"]
    ctrl_ear = by_category.get("control", {}).get("ear", 0.0)
    return {
        "recipe": cfg.recipe,
        "mock_mode": cfg.mock_mode,
        "tts_model": tts_cfg.name,
        "asr_model": asr_cfg.name,
        "guidance_alpha": alpha,
        "num_speakers": len(speakers),
        "num_tasks": len(tasks),
        "total_trials": len(outcomes),
        "by_stress_category": by_category,
        "by_l1": by_l1,
        "headline_metrics": {
            "total_trials": len(outcomes),
            "control_ear": round(float(ctrl_ear), 2),
            "stress_mean_ear": round(
                float(np.mean(stress_cats)) if stress_cats else 0.0, 2
            ),
            "native_task_success_pct": round((1.0 - nat_fail_all) * 100.0, 2),
        },
    }
