"""Tests for Accent Laundering slope gamma, Fidelity Gate, and APCG calibration."""

from __future__ import annotations

from voice.analysis import evaluate_accent_fidelity, select_calibrated_alpha
from voice.config import FidelityGateConfig
from voice.types import TranscriptionRecord


def _make_record(
    speaker_id: str,
    l1: str,
    is_native: bool,
    wer: float,
    source_kind: str,
    alpha: float = 0.0,
    wrong: tuple[str, ...] = ("things", "slabs"),
) -> TranscriptionRecord:
    return TranscriptionRecord(
        utterance_id=f"{speaker_id}_{source_kind}_{alpha}",
        speaker_id=speaker_id,
        l1_language=l1,
        is_native=is_native,
        source_kind=source_kind,
        asr_model="test_asr",
        tts_model="test_tts" if source_kind == "synthetic" else None,
        guidance_alpha=alpha if source_kind == "synthetic" else None,
        reference_text="six spoons of thick slabs",
        hypothesis_text="six spoons of thick slabs",
        wer=wer,
        cer=wer * 0.6,
        accuracy_pct=max(0.0, (1.0 - wer) * 100.0),
        substitutions=1,
        deletions=0,
        insertions=0,
        num_ref_words=5,
        latency_s=0.01,
        wrong_words=wrong,
    )


def test_retention_slope_recovers_exact_laundering_factor() -> None:
    hum_wers = {
        "English": 0.02,
        "Hindi": 0.06,
        "Nepali": 0.12,
        "Thai": 0.18,
        "Khmer": 0.22,
    }
    hum = [
        _make_record(f"s_{l1}", l1, l1 == "English", w, "human")
        for l1, w in hum_wers.items()
    ]
    # Exact 50% accent laundering: Delta_syn = 0.50 * Delta_hum
    syn_laundered = [
        _make_record(
            f"s_{l1}",
            l1,
            l1 == "English",
            0.02 + 0.50 * (w - 0.02),
            "synthetic",
            alpha=0.0,
        )
        for l1, w in hum_wers.items()
    ]
    rep = evaluate_accent_fidelity(hum, syn_laundered, bootstrap_resamples=200, seed=42)
    assert abs(rep.retention_slope_gamma - 0.50) < 1e-6
    assert abs(rep.l1_spearman_rho - 1.0) < 1e-6
    assert not rep.passes_fidelity_gate
    assert any("retention_slope_gamma" in r for r in rep.gate_reasons)


def test_apcg_calibration_selects_safe_optimum_not_overcorrected() -> None:
    hum_wers = {"English": 0.02, "Hindi": 0.06, "Nepali": 0.12, "Thai": 0.18}
    hum = [
        _make_record(f"s_{l1}", l1, l1 == "English", w, "human")
        for l1, w in hum_wers.items()
    ]

    def _build_syn(
        alpha: float, gamma_val: float, nat_pen: float
    ) -> list[TranscriptionRecord]:
        return [
            _make_record(
                f"s_{l1}",
                l1,
                l1 == "English",
                (0.02 + nat_pen) + gamma_val * (w - 0.02),
                "synthetic",
                alpha=alpha,
            )
            for l1, w in hum_wers.items()
        ]

    gate = FidelityGateConfig()
    r_launder = evaluate_accent_fidelity(
        hum, _build_syn(0.0, 0.55, 0.0), gate=gate, timbre_similarities=[0.90]
    )
    r_good = evaluate_accent_fidelity(
        hum, _build_syn(0.75, 0.98, 0.005), gate=gate, timbre_similarities=[0.84]
    )
    # Over-corrected hits gamma=1.00 but violates native intelligibility gate (+5 pp)
    r_over = evaluate_accent_fidelity(
        hum, _build_syn(2.0, 1.00, 0.05), gate=gate, timbre_similarities=[0.60]
    )

    best, passed = select_calibrated_alpha([r_launder, r_good, r_over], gate=gate)
    assert passed is True
    assert best.guidance_alpha == 0.75
