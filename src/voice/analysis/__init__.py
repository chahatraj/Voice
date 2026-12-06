"""Statistical, WER/phonological, Accent Fidelity, and Agent Cascade analysis."""

from voice.analysis.agent_eval import (
    deterministic_tool_parser,
    evaluate_agent_transcript,
)
from voice.analysis.fidelity import evaluate_accent_fidelity, select_calibrated_alpha
from voice.analysis.stats import (
    bootstrap_mean_ci,
    compute_error_amplification_ratio,
    holm_bonferroni,
    kruskal_wallis_groups,
    mann_whitney_with_effect,
    paired_bootstrap_diff_ci,
    summarize_by_l1,
)
from voice.analysis.wer import (
    annotate_word,
    normalize_text,
    score_transcript,
    summarize_phonological_error_profile,
    word_has_coda_cluster,
    word_has_dental_fricative,
    word_has_s_onset_cluster,
)

__all__ = [
    "annotate_word",
    "bootstrap_mean_ci",
    "compute_error_amplification_ratio",
    "deterministic_tool_parser",
    "evaluate_accent_fidelity",
    "evaluate_agent_transcript",
    "holm_bonferroni",
    "kruskal_wallis_groups",
    "mann_whitney_with_effect",
    "normalize_text",
    "paired_bootstrap_diff_ci",
    "score_transcript",
    "select_calibrated_alpha",
    "summarize_by_l1",
    "summarize_phonological_error_profile",
    "word_has_coda_cluster",
    "word_has_dental_fricative",
    "word_has_s_onset_cluster",
]
