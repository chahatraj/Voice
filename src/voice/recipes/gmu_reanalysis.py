"""Recipe 0: L1-grouped reanalysis of the GMU Speech Accent Archive baseline.

Fixes two methodological gaps identified in review comments (c1, c2):
  1. Groups speakers strictly by canonical L1 language rather than country.
  2. Reports sample size n, SD, median, IQR, and seeded 95% bootstrap CIs alongside
     Mann-Whitney U, rank-biserial effect size, Kruskal-Wallis H, and phonological
     error-profile breakdowns.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from voice.analysis import (
    holm_bonferroni,
    kruskal_wallis_groups,
    mann_whitney_with_effect,
    summarize_by_l1,
    summarize_phonological_error_profile,
)
from voice.data import load_gmu_csv_records
from voice.recipes.runner import RecipeContext, register_recipe, write_json_atomic


@register_recipe("gmu_l1_reanalysis")
def run_gmu_l1_reanalysis(ctx: RecipeContext) -> dict[str, Any]:
    """Runs L1-grouped statistical reanalysis on Hasini's exported GMU CSV."""
    cfg = ctx.config
    if not cfg.input_csv:
        raise ValueError("Recipe 'gmu_l1_reanalysis' requires `input_csv` in config.")
    csv_path = Path(cfg.input_csv)
    if not csv_path.is_absolute():
        csv_path = (ctx.paths.repo_root / csv_path).resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"GMU baseline CSV not found: {csv_path}")

    rows = load_gmu_csv_records(csv_path)
    if not rows:
        raise ValueError(f"No valid speaker rows parsed from {csv_path}")

    l1_summary = summarize_by_l1(
        rows,
        metric_key="accuracy_pct",
        l1_key="l1_language",
        n_resamples=cfg.bootstrap_resamples,
        seed=cfg.seed,
    )
    country_summary = summarize_by_l1(
        rows,
        metric_key="accuracy_pct",
        l1_key="country",
        n_resamples=cfg.bootstrap_resamples,
        seed=cfg.seed + 100,
    )

    native_accs = [float(r["accuracy_pct"]) for r in rows if r["is_native"]]
    non_native_accs = [float(r["accuracy_pct"]) for r in rows if not r["is_native"]]

    native_vs_non = (
        mann_whitney_with_effect(native_accs, non_native_accs)
        if native_accs and non_native_accs
        else {}
    )

    non_native_by_l1: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if not row["is_native"]:
            non_native_by_l1[str(row["l1_language"])].append(float(row["accuracy_pct"]))
    kw_l1 = kruskal_wallis_groups(non_native_by_l1, min_group_size=3)

    # Pairwise Native vs each L1 with n >= 5 (Holm-Bonferroni corrected).
    per_l1_tests: list[dict[str, Any]] = []
    if native_accs:
        raw_ps: list[float] = []
        l1_names: list[str] = []
        raw_results: list[dict[str, float]] = []
        for l1, vals in sorted(non_native_by_l1.items()):
            if len(vals) >= 5:
                res = mann_whitney_with_effect(native_accs, vals)
                raw_results.append(res)
                raw_ps.append(res["p_value"])
                l1_names.append(l1)
        adj_ps = holm_bonferroni(raw_ps)
        for l1, res, p_adj in zip(l1_names, raw_results, adj_ps):
            per_l1_tests.append(
                {
                    "l1_language": l1,
                    "n": int(res["n_b"]),
                    "median_gap_pp": round(res["median_diff"], 2),
                    "rank_biserial": round(res["rank_biserial"], 3),
                    "p_raw": res["p_value"],
                    "p_holm": p_adj,
                }
            )

    phon_native = summarize_phonological_error_profile(
        [r["wrong_words"] for r in rows if r["is_native"]]  # type: ignore[misc]
    )
    phon_non_native = summarize_phonological_error_profile(
        [r["wrong_words"] for r in rows if not r["is_native"]]  # type: ignore[misc]
    )

    # Specifically inspect Pakistan's L1 heterogeneity (review comment c2).
    pakistan_rows = [r for r in rows if str(r["country"]).lower() == "pakistan"]
    pakistan_l1 = (
        summarize_by_l1(
            pakistan_rows,
            metric_key="accuracy_pct",
            l1_key="l1_language",
            n_resamples=cfg.bootstrap_resamples,
            seed=cfg.seed + 200,
        )
        if pakistan_rows
        else []
    )

    summary = {
        "recipe": cfg.recipe,
        "source_csv": str(csv_path.name),
        "total_speakers": len(rows),
        "num_native": len(native_accs),
        "num_non_native": len(non_native_accs),
        "num_l1_groups": len(l1_summary),
        "native_vs_non_native": native_vs_non,
        "kruskal_wallis_l1_n_ge_3": kw_l1,
        "per_l1_vs_native_holm": per_l1_tests,
        "l1_summary": l1_summary,
        "country_summary": country_summary,
        "pakistan_l1_breakdown": pakistan_l1,
        "phonological_error_profile": {
            "native": phon_native,
            "non_native": phon_non_native,
        },
        "headline_metrics": {
            "total_speakers": len(rows),
            "num_l1_groups": len(l1_summary),
            "native_mean_acc_pct": round(
                sum(native_accs) / max(1, len(native_accs)), 2
            ),
            "non_native_mean_acc_pct": round(
                sum(non_native_accs) / max(1, len(non_native_accs)), 2
            ),
            "kw_l1_h": round(float(kw_l1.get("h_stat", 0.0)), 2),
            "kw_l1_p": float(kw_l1.get("p_value", 1.0)),
        },
    }
    write_json_atomic(ctx.batch_dir / "l1_summary.json", l1_summary)
    return summary
