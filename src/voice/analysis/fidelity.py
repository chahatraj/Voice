"""Accent Laundering diagnostics and calibrated APCG guidance solver.

Quantifies whether zero-shot TTS preserves real human L1 ASR disparities:
  - Retention slope gamma: Delta_syn(L) ~= gamma * Delta_hum(L)
  - L1 rank correlation: Spearman rho between human and synthetic L1 WERs
  - Phonological error profile divergence: Jensen-Shannon divergence across features
  - Calibration rule: picks alpha* minimizing |gamma(alpha) - 1.0| among candidates
    passing preregistered native-intelligibility and timbre-preservation gates.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np
from scipy import stats as scipy_stats
from scipy.spatial.distance import jensenshannon

from voice.analysis.wer import summarize_phonological_error_profile
from voice.config import FidelityGateConfig
from voice.types import FidelityReport, TranscriptionRecord


def _fit_origin_slope(x: np.ndarray, y: np.ndarray) -> float:
    denom = float(np.dot(x, x))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(x, y) / denom)


def _bootstrap_slope_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    if x.size < 2:
        slope = _fit_origin_slope(x, y)
        return slope, slope
    rng = np.random.default_rng(seed)
    slopes = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, x.size, size=x.size)
        slopes[i] = _fit_origin_slope(x[idx], y[idx])
    lo, hi = np.quantile(slopes, [0.025, 0.975])
    return float(lo), float(hi)


def evaluate_accent_fidelity(
    human_records: Sequence[TranscriptionRecord],
    synthetic_records: Sequence[TranscriptionRecord],
    gate: FidelityGateConfig | None = None,
    timbre_similarities: Sequence[float] | None = None,
    bootstrap_resamples: int = 2000,
    seed: int = 42,
) -> FidelityReport:
    """Computes the Human-Paired Accent Fidelity report for one (ASR, TTS, alpha) cell.

    Args:
        human_records: ASR transcriptions of real held-out human utterances.
        synthetic_records: ASR transcriptions of cloned utterances for the same text.
        gate: Preregistered pass-line thresholds.
        timbre_similarities: Optional per-utterance speaker cosine similarities.
        bootstrap_resamples: Number of bootstrap draws for the retention slope CI.
        seed: Random seed for reproducible confidence intervals.

    Returns:
        FidelityReport with Accent Laundering retention slope ``gamma``, L1 Spearman
        rank correlation, phonological JSD, and explicit gate pass/fail reasons.
    """
    gate = gate or FidelityGateConfig()
    if not human_records or not synthetic_records:
        raise ValueError("Both human_records and synthetic_records must be non-empty.")

    asr_model = synthetic_records[0].asr_model
    tts_model = synthetic_records[0].tts_model or "unknown"
    guidance_alpha = (
        float(synthetic_records[0].guidance_alpha)
        if synthetic_records[0].guidance_alpha is not None
        else 0.0
    )

    hum_by_l1: dict[str, list[float]] = defaultdict(list)
    syn_by_l1: dict[str, list[float]] = defaultdict(list)
    hum_native: list[float] = []
    syn_native: list[float] = []

    for rec in human_records:
        if rec.is_native:
            hum_native.append(rec.wer)
        else:
            hum_by_l1[rec.l1_language].append(rec.wer)

    for rec in synthetic_records:
        if rec.is_native:
            syn_native.append(rec.wer)
        else:
            syn_by_l1[rec.l1_language].append(rec.wer)

    if not hum_native or not syn_native:
        raise ValueError(
            "Both human and synthetic sets must include native baseline speakers."
        )

    hum_nat_wer = float(np.mean(hum_native))
    syn_nat_wer = float(np.mean(syn_native))
    native_wer_delta_pp = (syn_nat_wer - hum_nat_wer) * 100.0

    shared_l1s = sorted(set(hum_by_l1) & set(syn_by_l1))
    if len(shared_l1s) < 2:
        raise ValueError(
            f"Need at least 2 shared non-native L1 groups for fidelity audit; found {shared_l1s}."
        )

    hum_l1_wers = np.array(
        [np.mean(hum_by_l1[l1]) for l1 in shared_l1s], dtype=np.float64
    )
    syn_l1_wers = np.array(
        [np.mean(syn_by_l1[l1]) for l1 in shared_l1s], dtype=np.float64
    )

    delta_hum = hum_l1_wers - hum_nat_wer
    delta_syn = syn_l1_wers - syn_nat_wer

    gamma = _fit_origin_slope(delta_hum, delta_syn)
    gamma_ci = _bootstrap_slope_ci(
        delta_hum, delta_syn, n_resamples=bootstrap_resamples, seed=seed
    )

    rho_res = scipy_stats.spearmanr(hum_l1_wers, syn_l1_wers)
    spearman_rho = float(rho_res.statistic) if np.isfinite(rho_res.statistic) else 0.0
    spearman_p = float(rho_res.pvalue) if np.isfinite(rho_res.pvalue) else 1.0

    hum_profile = summarize_phonological_error_profile(
        [r.wrong_words for r in human_records if not r.is_native]
    )
    syn_profile = summarize_phonological_error_profile(
        [r.wrong_words for r in synthetic_records if not r.is_native]
    )
    keys = ("coda_cluster", "dental_fricative", "s_onset_cluster", "other")
    p_vec = np.array([hum_profile[k] for k in keys], dtype=np.float64)
    q_vec = np.array([syn_profile[k] for k in keys], dtype=np.float64)
    phon_jsd = float(jensenshannon(p_vec, q_vec, base=2.0) ** 2)

    mean_timbre = (
        float(np.mean(timbre_similarities))
        if timbre_similarities and len(timbre_similarities) > 0
        else None
    )

    reasons: list[str] = []
    if not (gate.gamma_min <= gamma <= gate.gamma_max):
        reasons.append(
            f"retention_slope_gamma={gamma:.3f} outside [{gate.gamma_min}, {gate.gamma_max}]"
        )
    if spearman_rho < gate.min_l1_spearman_rho:
        reasons.append(
            f"l1_spearman_rho={spearman_rho:.3f} < {gate.min_l1_spearman_rho}"
        )
    if native_wer_delta_pp > gate.max_native_wer_increase_pp:
        reasons.append(
            f"native_wer_delta_pp={native_wer_delta_pp:.2f} > {gate.max_native_wer_increase_pp}"
        )
    if mean_timbre is not None and mean_timbre < gate.min_timbre_similarity:
        reasons.append(
            f"mean_timbre_similarity={mean_timbre:.3f} < {gate.min_timbre_similarity}"
        )

    return FidelityReport(
        asr_model=asr_model,
        tts_model=tts_model,
        guidance_alpha=guidance_alpha,
        num_l1_groups=len(shared_l1s),
        retention_slope_gamma=gamma,
        retention_slope_ci=gamma_ci,
        l1_spearman_rho=spearman_rho,
        l1_spearman_p=spearman_p,
        phonological_jsd=phon_jsd,
        native_wer_delta_pp=native_wer_delta_pp,
        mean_timbre_similarity=mean_timbre,
        passes_fidelity_gate=len(reasons) == 0,
        gate_reasons=tuple(reasons),
    )


def select_calibrated_alpha(
    reports: Sequence[FidelityReport],
    gate: FidelityGateConfig | None = None,
) -> tuple[FidelityReport, bool]:
    """Selects the calibrated APCG weight ``alpha*`` from validation reports.

    Rule (data-derived, identical across all models/variants):
    1. Filter to candidates respecting the hard native-intelligibility and timbre gates.
    2. Among eligible candidates, select the one minimizing ``|gamma - 1.0|``
       (tie-breaking by highest ``l1_spearman_rho`` and lowest ``phonological_jsd``).
    3. Returns ``(best_report, passed_all_gates)``.
    """
    if not reports:
        raise ValueError("No fidelity reports provided for calibration.")
    gate = gate or FidelityGateConfig()

    safe_candidates = [
        r
        for r in reports
        if r.native_wer_delta_pp <= gate.max_native_wer_increase_pp
        and (
            r.mean_timbre_similarity is None
            or r.mean_timbre_similarity >= gate.min_timbre_similarity
        )
    ]
    pool = safe_candidates if safe_candidates else list(reports)
    best = min(
        pool,
        key=lambda r: (
            abs(r.retention_slope_gamma - 1.0),
            -r.l1_spearman_rho,
            r.phonological_jsd,
        ),
    )
    return best, best.passes_fidelity_gate
