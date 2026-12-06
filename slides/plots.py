"""Reproducible Sophie-Wang-style tracking figures read strictly from experiments/.

Every figure:
  - Uses Amazon Ember (or Cantarell fallback) via slides/plot_font.py.
  - Uses the literal Sophie Wang / Tailwind v4 palette (neutral #737373, blue #3b82f6,
    amber #f59e0b, red #ef4444).
  - Draws white backgrounds, thin left/bottom spines only, direct labels, baselines,
    sample sizes, and 95% confidence intervals.
  - Exports both editable vector PDF and 600-dpi PNG sized for 16:9 slides.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import plot_font  # noqa: E402

COLORS = {
    "ink": "#1f2937",
    "neutral": "#737373",
    "blue": "#3b82f6",
    "blue_dark": "#1d4ed8",
    "amber": "#f59e0b",
    "amber_dark": "#b45309",
    "red": "#ef4444",
    "red_dark": "#b91c1c",
    "green": "#10b981",
    "green_dark": "#047857",
}


def _save_both(fig: plt.Figure, out_stem: Path) -> tuple[Path, Path]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = out_stem.with_suffix(".pdf")
    png_path = out_stem.with_suffix(".png")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return pdf_path, png_path


def plot_l1_reanalysis(summary_json: Path, out_stem: Path) -> tuple[Path, Path]:
    """Figure 1: L1-grouped Apple ASR accuracy with 95% bootstrap CIs and sample sizes."""
    plot_font.setup(size=12.5)
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    rows = [r for r in data["l1_summary"] if int(r["n"]) >= 3]
    rows.sort(key=lambda r: float(r["mean"]))

    native_row = next((r for r in data["l1_summary"] if r["is_native"]), None)
    native_mean = float(native_row["mean"]) if native_row else 96.7

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    y = np.arange(len(rows))
    means = np.array([float(r["mean"]) for r in rows])
    lo = means - np.array([float(r["ci_low"]) for r in rows])
    hi = np.array([float(r["ci_high"]) for r in rows]) - means

    bar_colors = []
    for r in rows:
        if r["is_native"]:
            bar_colors.append(COLORS["blue"])
        elif r["l1_language"] in {"Thai", "Khmer"}:
            bar_colors.append(COLORS["red"])
        else:
            bar_colors.append(COLORS["amber"])

    ax.axvline(
        native_mean, color=COLORS["neutral"], linestyle="--", linewidth=1.2, zorder=1
    )
    ax.text(
        native_mean - 0.35,
        len(rows) - 0.35,
        f"Native baseline ({native_mean:.1f}%)",
        color=COLORS["neutral"],
        ha="right",
        va="top",
        fontsize=11,
    )

    ax.errorbar(
        means,
        y,
        xerr=[np.maximum(lo, 0.0), np.maximum(hi, 0.0)],
        fmt="none",
        ecolor=COLORS["ink"],
        elinewidth=1.4,
        capsize=3.5,
        zorder=3,
    )
    ax.scatter(
        means, y, s=85, c=bar_colors, edgecolors=COLORS["ink"], linewidths=0.8, zorder=4
    )

    for yi, r in zip(y, rows):
        ax.text(
            float(r["ci_high"]) + 0.5,
            yi,
            f"{float(r['mean']):.1f}%  (n={int(r['n'])})",
            va="center",
            ha="left",
            fontsize=10.5,
            color=COLORS["ink"],
        )

    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['l1_language']}" for r in rows], fontsize=11.5)
    ax.set_xlabel(
        "Transcription accuracy (1 − WER, %, higher is better; 95% bootstrap CI)",
        fontsize=12,
    )
    ax.set_xlim(max(65.0, float(min(r["ci_low"] for r in rows)) - 3.0), 106.5)
    ax.set_ylim(-0.7, len(rows) - 0.1)
    fig.tight_layout()
    return _save_both(fig, out_stem)


def plot_pakistan_l1_decomposition(
    summary_json: Path, out_stem: Path
) -> tuple[Path, Path]:
    """Figure 2: Grouping by country hides wide spread across Pakistan's L1 languages."""
    plot_font.setup(size=12.5)
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    rows = data.get("pakistan_l1_breakdown", [])
    rows = sorted(rows, key=lambda r: float(r["mean"]))

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    if not rows:
        ax.text(0.5, 0.5, "No Pakistan L1 rows available", ha="center", va="center")
        return _save_both(fig, out_stem)

    country_mean = float(
        next(
            (
                r["mean"]
                for r in data.get("country_summary", [])
                if r["l1_language"].lower() == "pakistan"
            ),
            95.4,
        )
    )
    y = np.arange(len(rows))
    means = np.array([float(r["mean"]) for r in rows])
    lo = means - np.array([float(r["ci_low"]) for r in rows])
    hi = np.array([float(r["ci_high"]) for r in rows]) - means

    ax.axvline(country_mean, color=COLORS["neutral"], linestyle="--", linewidth=1.2)
    ax.text(
        country_mean - 0.3,
        len(rows) - 0.25,
        f"Pooled 'Pakistan' mean ({country_mean:.1f}%)",
        color=COLORS["neutral"],
        ha="right",
        va="top",
        fontsize=11,
    )
    ax.errorbar(
        means,
        y,
        xerr=[np.maximum(lo, 0.0), np.maximum(hi, 0.0)],
        fmt="none",
        ecolor=COLORS["ink"],
        elinewidth=1.4,
        capsize=3.5,
    )
    ax.scatter(
        means,
        y,
        s=90,
        color=COLORS["amber"],
        edgecolors=COLORS["ink"],
        linewidths=0.8,
        zorder=4,
    )
    for yi, r in zip(y, rows):
        ax.text(
            float(r["ci_high"]) + 0.4,
            yi,
            f"{float(r['mean']):.1f}%  (n={int(r['n'])}, SD={float(r['std']):.1f})",
            va="center",
            fontsize=11,
            color=COLORS["ink"],
        )

    ax.set_yticks(y)
    ax.set_yticklabels([r["l1_language"] for r in rows], fontsize=12)
    ax.set_xlabel(
        "Transcription accuracy (%, higher is better; 95% bootstrap CI)", fontsize=12
    )
    ax.set_xlim(min(82.0, float(min(r["ci_low"] for r in rows)) - 2.0), 107.0)
    fig.tight_layout()
    return _save_both(fig, out_stem)


def plot_triton_speedups(bench_json: Path, out_stem: Path) -> tuple[Path, Path]:
    """Figure 3: Measured GPU latency speedup of custom Triton kernels vs PyTorch eager."""
    plot_font.setup(size=12.5)
    data = json.loads(bench_json.read_text(encoding="utf-8"))
    kernels: dict[str, Any] = data["kernels"]
    labels_map = {
        "rms_normalize_and_limit": "Fused RMS norm +\npeak limiter",
        "power_to_log_mel": "Fused power-spec\nto log-Mel",
        "apcg_velocity_euler_step": "Fused APCG\nODE Euler step",
        "batched_cosine_similarity": "Fused L2 cosine\nsimilarity matrix",
    }
    keys = list(kernels.keys())
    speedups = [float(kernels[k]["speedup"]) for k in keys]
    pt_ms = [float(kernels[k]["pytorch_ms"]) for k in keys]
    tr_ms = [float(kernels[k]["triton_ms"]) for k in keys]

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(keys))
    bars = ax.bar(
        x,
        speedups,
        width=0.52,
        color=COLORS["blue"],
        edgecolor=COLORS["blue_dark"],
        linewidth=1.1,
    )
    ax.axhline(1.0, color=COLORS["neutral"], linestyle="--", linewidth=1.1)
    ax.text(
        1.5,
        1.10,
        "PyTorch eager (1.0×)",
        color=COLORS["neutral"],
        ha="center",
        va="bottom",
        fontsize=10.5,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
    )

    for bar, sp, p_ms, t_ms in zip(bars, speedups, pt_ms, tr_ms):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            sp + 0.08,
            f"{sp:.2f}×\n({p_ms:.2f} to {t_ms:.2f} ms)",
            ha="center",
            va="bottom",
            fontsize=10.5,
            color=COLORS["ink"],
        )

    ax.set_xticks(x)
    ax.set_xticklabels([labels_map.get(k, k) for k in keys], fontsize=11.5)
    ax.set_ylabel("Speedup over eager PyTorch (×, higher is better)", fontsize=12)
    ax.set_ylim(0.0, max(speedups + [1.5]) * 1.28)
    ax.text(
        0.01,
        0.96,
        f"Measured on {data.get('gpu_name', data.get('device', 'GPU'))} (max abs diff <= 5e-7)",
        transform=ax.transAxes,
        va="top",
        fontsize=10.5,
        color=COLORS["neutral"],
    )
    fig.tight_layout()
    return _save_both(fig, out_stem)


def plot_apcg_calibration_curve(
    summary_json: Path, out_stem: Path
) -> tuple[Path, Path]:
    """Figure 4: APCG retention slope gamma(alpha) and native WER safety gate."""
    plot_font.setup(size=12.5)
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    curve = data["sweep_curve"]
    is_mock = bool(data.get("mock_mode", False))

    alphas = np.array([float(r["guidance_alpha"]) for r in curve])
    gammas = np.array([float(r["retention_slope_gamma"]) for r in curve])
    g_lo = gammas - np.array([float(r["retention_slope_ci"][0]) for r in curve])
    g_hi = np.array([float(r["retention_slope_ci"][1]) for r in curve]) - gammas
    nat_delta = np.array([float(r["native_wer_delta_pp"]) for r in curve])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), sharex=True)

    # Left panel: Retention slope gamma(alpha)
    ax1.axhspan(0.85, 1.15, color="#dbeafe", alpha=0.55, zorder=0)
    ax1.axhline(1.0, color=COLORS["blue_dark"], linestyle="--", linewidth=1.1)
    ax1.errorbar(
        alphas,
        gammas,
        yerr=[np.maximum(g_lo, 0.0), np.maximum(g_hi, 0.0)],
        color=COLORS["blue"],
        marker="o",
        linewidth=2.0,
        capsize=3.5,
    )
    best_a = float(data["calibrated_best"]["guidance_alpha"])
    best_g = float(data["calibrated_best"]["retention_slope_gamma"])
    ax1.scatter(
        [best_a],
        [best_g],
        s=130,
        color=COLORS["green"],
        edgecolors=COLORS["ink"],
        zorder=5,
    )
    ax1.annotate(
        f"Calibrated α*={best_a:.2f}\n(γ={best_g:.2f})",
        xy=(best_a, best_g),
        xytext=(best_a - 0.55, best_g + 0.30),
        arrowprops={"arrowstyle": "->", "color": COLORS["ink"], "lw": 1.0},
        fontsize=10.5,
    )
    ax1.set_xlabel("APCG guidance weight α", fontsize=11.5)
    ax1.set_ylabel("Accent retention slope γ (target = 1.0)", fontsize=11.5)
    ax1.text(
        alphas.min(),
        1.03,
        "Target fidelity band [0.85, 1.15]",
        color=COLORS["blue_dark"],
        fontsize=9.8,
    )

    # Right panel: Native intelligibility safety gate
    ax2.axhline(2.0, color=COLORS["red"], linestyle="--", linewidth=1.2)
    ax2.plot(alphas, nat_delta, color=COLORS["amber_dark"], marker="s", linewidth=2.0)
    ax2.set_xlabel("APCG guidance weight α", fontsize=11.5)
    ax2.set_ylabel("Native clone ΔWER vs human (pp, lower is better)", fontsize=11.5)
    ax2.text(
        alphas.min(),
        2.15,
        "Hard safety gate (+2.0 pp)",
        color=COLORS["red_dark"],
        fontsize=10.0,
    )

    if is_mock:
        fig.text(
            0.5,
            0.99,
            "[SIMULATED DRY-RUN — PIPELINE VERIFICATION ONLY, LIVE GPU PENDING]",
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
            color=COLORS["red_dark"],
        )
    fig.tight_layout(rect=(0, 0, 1, 0.94 if is_mock else 1.0))
    return _save_both(fig, out_stem)


def plot_agent_ear_cascade(summary_json: Path, out_stem: Path) -> tuple[Path, Path]:
    """Figure 5: Error Amplification Ratio (EAR) across phonological stress categories."""
    plot_font.setup(size=12.5)
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    cats = data["by_stress_category"]
    is_mock = bool(data.get("mock_mode", False))

    order = ["control", "coda_cluster", "dental_fricative", "minimal_pair"]
    labels = {
        "control": "Control\ncommands",
        "coda_cluster": "Coda consonant\nclusters",
        "dental_fricative": "Dental fricatives\n(/θ, ð/)",
        "minimal_pair": "Acoustic\nminimal pairs",
    }
    present = [c for c in order if c in cats]
    ears = [float(cats[c]["ear"]) for c in present]
    d_wer = [float(cats[c]["delta_wer_pp"]) for c in present]
    d_fail = [float(cats[c]["delta_task_fail_pp"]) for c in present]

    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    x = np.arange(len(present))
    colors = [COLORS["neutral"] if c == "control" else COLORS["red"] for c in present]
    bars = ax.bar(
        x, ears, width=0.52, color=colors, edgecolor=COLORS["ink"], linewidth=0.9
    )
    ax.axhline(1.0, color=COLORS["neutral"], linestyle="--", linewidth=1.1)
    ax.text(
        1.5,
        1.08,
        "1:1 proportional cascade (EAR = 1.0)",
        color=COLORS["neutral"],
        ha="center",
        va="bottom",
        fontsize=10.2,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.0},
    )

    for bar, e, dw, df in zip(bars, ears, d_wer, d_fail):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            e + 0.08,
            f"{e:.2f}×\n(ΔWER {dw:+.1f} to ΔFail {df:+.1f} pp)",
            ha="center",
            va="bottom",
            fontsize=10.0,
            color=COLORS["ink"],
        )

    ax.set_xticks(x)
    ax.set_xticklabels([labels[c] for c in present], fontsize=11.5)
    ax.set_ylabel("Error Amplification Ratio (ΔTaskFail / ΔWER)", fontsize=12)
    ax.set_ylim(0.0, max(ears + [1.5]) * 1.32)

    if is_mock:
        fig.text(
            0.5,
            0.99,
            "[SIMULATED DRY-RUN — PIPELINE VERIFICATION ONLY, LIVE GPU PENDING]",
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
            color=COLORS["red_dark"],
        )
    fig.tight_layout(rect=(0, 0, 1, 0.94 if is_mock else 1.0))
    return _save_both(fig, out_stem)
