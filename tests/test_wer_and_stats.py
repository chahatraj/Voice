"""Tests for WER scoring, phonological tagging, L1 taxonomy, and statistics."""

from __future__ import annotations

from voice.analysis import (
    bootstrap_mean_ci,
    holm_bonferroni,
    mann_whitney_with_effect,
    normalize_text,
    score_transcript,
    word_has_coda_cluster,
    word_has_dental_fricative,
    word_has_s_onset_cluster,
)
from voice.data import canonicalize_l1


def test_l1_canonicalization_separates_country_and_south_asian_english() -> None:
    urdu = canonicalize_l1("Urdu", country="Pakistan")
    pashto = canonicalize_l1("Pashto", country="Pakistan")
    assert urdu.l1_name == "Urdu" and pashto.l1_name == "Pashto"
    assert urdu.family == "Indo-Aryan" and pashto.family == "Iranian"

    sa_eng = canonicalize_l1("English", country="India")
    assert not sa_eng.is_native_english
    us_eng = canonicalize_l1("English", country="USA")
    assert us_eng.is_native_english


def test_phonological_detectors_match_known_stella_words() -> None:
    for w in ("things", "spoons", "slabs", "bags", "kids", "six", "ask", "drafts"):
        assert word_has_coda_cluster(w), f"Expected coda cluster for {w}"
    for w in ("these", "things", "with", "thick", "three", "brother", "thursday"):
        assert word_has_dental_fricative(w), f"Expected dental fricative for {w}"
    for w in ("stella", "store", "spoons", "snow", "slabs", "snack", "small", "snake"):
        assert word_has_s_onset_cluster(w), f"Expected s-onset cluster for {w}"
    assert not word_has_s_onset_cluster("she")
    assert not word_has_dental_fricative("thai")


def test_score_transcript_normalizes_numerals() -> None:
    assert normalize_text("6 spoons, 5 thick slabs!") == "six spoons five thick slabs"
    res = score_transcript(
        "six spoons of fresh snow peas", "6 spoons of fresh snow peas"
    )
    assert res["wer"] == 0.0
    assert res["accuracy_pct"] == 100.0


def test_bootstrap_and_holm_properties() -> None:
    m1, lo1, hi1 = bootstrap_mean_ci([90.0, 92.0, 95.0, 98.0, 96.0], seed=42)
    m2, lo2, hi2 = bootstrap_mean_ci([90.0, 92.0, 95.0, 98.0, 96.0], seed=42)
    assert (m1, lo1, hi1) == (m2, lo2, hi2)
    assert lo1 <= m1 <= hi1

    mw = mann_whitney_with_effect([98, 97, 99, 96, 98], [80, 82, 79, 85, 81])
    assert mw["p_value"] < 0.05
    assert mw["rank_biserial"] > 0.8

    adj = holm_bonferroni([0.001, 0.04, 0.02, 0.5])
    assert adj[0] <= adj[2] <= adj[1] <= adj[3] <= 1.0
