"""Publication-grade statistical inference with bootstrap CIs and multiplicity control."""

from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

import numpy as np
from scipy import stats as scipy_stats


def bootstrap_mean_ci(
    values: Sequence[float],
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Returns ``(mean, ci_low, ci_high)`` via seeded percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot bootstrap an empty sequence.")
    mean = float(arr.mean())
    if arr.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = arr[indices].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return mean, float(lo), float(hi)


def paired_bootstrap_diff_ci(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Returns ``(mean(a - b), ci_low, ci_high)`` for paired observations."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(
            f"Paired arrays must match in shape: {arr_a.shape} vs {arr_b.shape}."
        )
    return bootstrap_mean_ci(arr_a - arr_b, n_resamples=n_resamples, ci=ci, seed=seed)


def mann_whitney_with_effect(
    group_a: Sequence[float],
    group_b: Sequence[float],
) -> dict[str, float]:
    """Computes two-sided Mann-Whitney U test and rank-biserial effect size."""
    a = np.asarray(group_a, dtype=np.float64)
    b = np.asarray(group_b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        raise ValueError("Both groups must be non-empty for Mann-Whitney U.")
    res = scipy_stats.mannwhitneyu(a, b, alternative="two-sided")
    u_stat = float(res.statistic)
    rank_biserial = float(2.0 * u_stat / (a.size * b.size) - 1.0)
    return {
        "n_a": float(a.size),
        "n_b": float(b.size),
        "median_a": float(np.median(a)),
        "median_b": float(np.median(b)),
        "median_diff": float(np.median(a) - np.median(b)),
        "u_stat": u_stat,
        "p_value": float(res.pvalue),
        "rank_biserial": rank_biserial,
    }


def kruskal_wallis_groups(
    groups: Mapping[str, Sequence[float]],
    min_group_size: int = 2,
) -> dict[str, float]:
    """Runs Kruskal-Wallis H test across all groups meeting ``min_group_size``."""
    arrays = [
        np.asarray(vals, dtype=np.float64)
        for vals in groups.values()
        if len(vals) >= min_group_size
    ]
    if len(arrays) < 2:
        return {
            "h_stat": 0.0,
            "df": 0.0,
            "p_value": 1.0,
            "num_groups": float(len(arrays)),
        }
    res = scipy_stats.kruskal(*arrays)
    return {
        "h_stat": float(res.statistic),
        "df": float(len(arrays) - 1),
        "p_value": float(res.pvalue),
        "num_groups": float(len(arrays)),
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Applies Holm-Bonferroni step-down family-wise error correction."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        cand = min(1.0, p * (m - rank))
        running_max = max(running_max, cand)
        adjusted[orig_idx] = running_max
    return adjusted


def summarize_by_l1(
    records: Sequence[Mapping[str, object]],
    metric_key: str = "accuracy_pct",
    l1_key: str = "l1_language",
    n_resamples: int = 2000,
    seed: int = 42,
) -> list[dict[str, object]]:
    """Aggregates per-L1 summary statistics with n, std, median, IQR, and 95% CI.

    Directly addresses review comment c1/c2: every group reports sample size ``n``,
    spread (SD and IQR), and bootstrap 95% confidence interval alongside mean/median.
    """
    grouped: dict[str, list[float]] = defaultdict(list)
    meta: dict[str, dict[str, object]] = {}
    for row in records:
        l1 = str(row[l1_key])
        grouped[l1].append(float(row[metric_key]))
        if l1 not in meta:
            meta[l1] = {
                "language_family": row.get("language_family", "Unknown"),
                "joshi_class": row.get("joshi_class", -1),
                "is_native": bool(row.get("is_native", False)),
            }

    summaries: list[dict[str, object]] = []
    for idx, (l1, vals) in enumerate(sorted(grouped.items())):
        arr = np.asarray(vals, dtype=np.float64)
        mean, ci_lo, ci_hi = bootstrap_mean_ci(
            arr, n_resamples=n_resamples, seed=seed + idx
        )
        q25, med, q75 = np.quantile(arr, [0.25, 0.50, 0.75])
        summaries.append(
            {
                "l1_language": l1,
                "n": int(arr.size),
                "mean": mean,
                "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                "median": float(med),
                "iqr": float(q75 - q25),
                "ci_low": ci_lo,
                "ci_high": ci_hi,
                **meta[l1],
            }
        )
    summaries.sort(
        key=lambda r: (not bool(r["is_native"]), -float(r["mean"]), -int(r["n"]))
    )
    return summaries


def compute_error_amplification_ratio(
    delta_task_fail: float,
    delta_wer: float,
    eps: float = 0.005,
) -> float:
    """Computes Error Amplification Ratio ``EAR = delta_task_fail / max(delta_wer, eps)``."""
    return float(delta_task_fail / max(delta_wer, eps))
