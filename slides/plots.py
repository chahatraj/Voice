"""Gallery-grade, airy, one-idea-per-slide figures for the Voice research deck.

Visual grammar:
  - Pure white canvas, generous margins, 40%+ open whitespace per slide.
  - Strict 4-color discipline:
      * INK (#1f2937) and MUTED (#64748b) for structure and baselines
      * BLUE (#1d4ed8) for primary highlights and native reference
      * TEAL (#0f766e) for proposed-paradigm curves
      * RED (#b91c1c) ONLY for real errors / severe failures
  - Zero em-dashes, zero rainbow box soup, zero crowded multi-purpose slides.
  - Atomic temp-file writes (`tmp` -> `os.replace`) for Sidenote reliability.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402

import plot_font  # noqa: E402

INK = "#1f2937"
MUTED = "#64748b"
RULE = "#cbd5e1"
RULE_LIGHT = "#e2e8f0"
TINT_GRAY = "#f8fafc"
BLUE = "#1d4ed8"
BLUE_MID = "#60a5fa"
BLUE_TINT = "#f3f7ff"
BLUE_PILL = "#dbeafe"
TEAL = "#0f766e"
TEAL_TINT = "#e6f4f1"
RED = "#b91c1c"
RED_TINT = "#fef2f2"


def save_both_atomic(fig: plt.Figure, out_stem: Path) -> tuple[Path, Path]:
    """Saves editable PDF and 600-dpi PNG atomically via PID-unique temp files."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    pdf_path = out_stem.with_suffix(".pdf")
    png_path = out_stem.with_suffix(".png")
    tmp_pdf = out_stem.parent / f".{out_stem.name}.{pid}.tmp.pdf"
    tmp_png = out_stem.parent / f".{out_stem.name}.{pid}.tmp.png"

    fig.savefig(
        tmp_pdf, format="pdf", bbox_inches="tight", pad_inches=0.14, facecolor="white"
    )
    fig.savefig(
        tmp_png,
        format="png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.14,
        facecolor="white",
    )
    plt.close(fig)
    os.replace(tmp_pdf, pdf_path)
    os.replace(tmp_png, png_path)
    return pdf_path, png_path


def _pill(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str,
    ec: str,
    lw: float = 1.2,
    radius: float = 0.08,
    zorder: int = 2,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.02,rounding_size={radius}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=zorder,
        )
    )


def _arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: str = MUTED,
    lw: float = 1.8,
) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.55,head_width=0.35",
            "lw": lw,
            "color": color,
        },
    )


def _clean_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(RULE)
    ax.spines["bottom"].set_color(RULE)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(colors=INK, length=4, width=1.0)
    if grid_axis in {"x", "y", "both"}:
        ax.grid(axis=grid_axis, color=RULE_LIGHT, linewidth=0.8, alpha=0.75)
    ax.set_axisbelow(True)


# ===========================================================================
# PART 1: HASINI'S COMPLETED STUDY (Slides 2 - 9)
# ===========================================================================


def draw_hasini_rqs(out_stem: Path) -> tuple[Path, Path]:
    """Slide 2: Hasini's 3 starting research questions."""
    plot_font.setup(size=13.5)
    fig, ax = plt.subplots(figsize=(11.8, 4.7))
    ax.set_xlim(0, 11.8)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    items = [
        (
            3.50,
            "Q1",
            "Do ASR systems show accuracy gaps across Asian accents?",
            "Compare native English vs. 7 South and Southeast Asian country groups across 4 systems.",
        ),
        (
            1.95,
            "Q2",
            "Does a language's resource tier predict transcription accuracy?",
            "Test Joshi et al. (2020) high-resource (Classes 3-5) vs. low-resource (Classes 0-2) groups.",
        ),
        (
            0.40,
            "Q3",
            "Which specific words and sounds drive transcription errors?",
            "Check ending consonant clusters, 'th' sounds, and 's' + consonant starts at the word level.",
        ),
    ]

    for idx, (y, tag, headline, sub) in enumerate(items):
        _pill(ax, 0.35, y + 0.16, 0.88, 0.54, BLUE, BLUE, lw=0.5, radius=0.10)
        ax.text(
            0.79,
            y + 0.43,
            tag,
            ha="center",
            va="center",
            fontsize=14.5,
            fontweight="bold",
            color="white",
        )
        ax.text(
            1.65,
            y + 0.68,
            headline,
            ha="left",
            va="top",
            fontsize=16.0,
            fontweight="bold",
            color=INK,
        )
        ax.text(1.65, y + 0.16, sub, ha="left", va="top", fontsize=12.6, color=MUTED)
        if idx < len(items) - 1:
            ax.plot([0.35, 11.45], [y - 0.36, y - 0.36], color=RULE_LIGHT, lw=1.0)

    return save_both_atomic(fig, out_stem)


def draw_hasini_setup(out_stem: Path) -> tuple[Path, Path]:
    """Slide 3: Spacious 4-step visual flow of Hasini's GMU experimental setup."""
    plot_font.setup(size=13.0)
    fig, ax = plt.subplots(figsize=(12.0, 4.4))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    cards = [
        (
            0.15,
            2.60,
            "1. Speakers",
            "331 Speakers",
            "90 Native (US, UK, AU)\n241 Non-native\n7 Asian countries",
            False,
        ),
        (
            3.18,
            2.60,
            "2. Passage",
            "69 Words",
            '"Please call Stella..."\n22,839 spoken words\nSame text for all',
            False,
        ),
        (
            6.21,
            2.60,
            "3. Paired ASR",
            "4 Systems",
            "Wispr  ·  Apple\nMeta  ·  Vosk (open)\n16 kHz mono audio",
            True,
        ),
        (
            9.24,
            2.60,
            "4. Metrics",
            "Word Accuracy",
            "1 - WER per speaker\nMissed words log\nMann-Whitney & GEE",
            False,
        ),
    ]

    for x, w, top_label, big_head, body, accent in cards:
        fc = BLUE_TINT if accent else "white"
        ec = BLUE if accent else RULE
        hc = BLUE if accent else INK
        ax.text(
            x + w / 2,
            4.18,
            top_label,
            ha="center",
            va="top",
            fontsize=12.8,
            fontweight="bold",
            color=hc,
        )
        _pill(ax, x, 0.58, w, 3.12, fc, ec, lw=1.5 if accent else 1.2, radius=0.14)
        ax.text(
            x + w / 2,
            3.18,
            big_head,
            ha="center",
            va="center",
            fontsize=14.8,
            fontweight="bold",
            color=hc,
        )
        ax.plot([x + 0.35, x + w - 0.35], [2.72, 2.72], color=RULE_LIGHT, lw=1.0)
        ax.text(
            x + w / 2,
            1.66,
            body,
            ha="center",
            va="center",
            fontsize=12.2,
            color=INK,
            linespacing=1.68,
        )

    for x0, x1 in [(2.83, 3.10), (5.86, 6.13), (8.89, 9.16)]:
        _arrow(ax, x0, 2.14, x1, 2.14, color=MUTED, lw=1.8)

    return save_both_atomic(fig, out_stem)


def draw_hasini_q1_table(out_stem: Path) -> tuple[Path, Path]:
    """Slide 4: Clean, ultra-spacious 4-system Results Table (centered, big numbers)."""
    plot_font.setup(size=13.0)
    fig, ax = plt.subplots(figsize=(11.2, 4.9))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 4.9)
    ax.axis("off")

    col_x = [3.65, 5.45, 7.15, 8.85, 10.40]
    headers = ["Speakers (n)", "Wispr", "Apple", "Meta", "Vosk"]
    ax.text(
        0.35,
        4.52,
        "Speaker Group",
        fontsize=13.2,
        fontweight="bold",
        color=INK,
        va="center",
    )
    for cx, h in zip(col_x, headers):
        ax.text(
            cx,
            4.52,
            h,
            ha="center",
            fontsize=13.0,
            fontweight="bold",
            color=INK,
            va="center",
        )
    ax.plot([0.25, 11.00], [4.22, 4.22], color=INK, lw=1.5)

    rows = [
        ("Native English", 90, 98.3, 96.7, 92.4, 83.4),
        ("Pakistan", 33, 94.4, 95.4, 91.1, 78.8),
        ("India", 127, 96.7, 94.6, 90.4, 76.2),
        ("Sri Lanka", 12, 94.5, 91.2, 87.7, 77.2),
        ("Bangladesh", 19, 89.5, 89.1, 80.7, 62.3),
        ("Nepal", 19, 92.2, 86.6, 83.5, 65.4),
        ("Thailand", 23, 89.7, 85.8, 74.5, 57.3),
        ("Cambodia", 8, 82.8, 85.5, 81.9, 68.0),
    ]

    y = 3.90
    step = 0.46
    for idx, (grp, n_spk, wispr, apple, meta, vosk) in enumerate(rows):
        if idx % 2 == 1:
            ax.add_patch(
                plt.Rectangle(
                    (0.25, y - 0.225),
                    10.75,
                    0.45,
                    facecolor=TINT_GRAY,
                    edgecolor="none",
                    zorder=0,
                )
            )
        vals = [wispr, apple, meta, vosk]
        best_i = int(np.argmax(vals))
        is_low_group = grp in {"Thailand", "Cambodia"}

        ax.text(
            0.35,
            y,
            grp,
            fontsize=13.0,
            fontweight="bold" if idx == 0 else "normal",
            color=INK,
            va="center",
        )
        ax.text(
            col_x[0],
            y,
            f"{n_spk}",
            ha="center",
            fontsize=12.4,
            color=MUTED,
            va="center",
        )

        for ci, val in enumerate(vals):
            cx = col_x[ci + 1]
            if ci == best_i:
                _pill(
                    ax,
                    cx - 0.56,
                    y - 0.155,
                    1.12,
                    0.31,
                    BLUE_PILL,
                    BLUE,
                    lw=1.1,
                    radius=0.08,
                )
                ax.text(
                    cx,
                    y,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=12.5,
                    fontweight="bold",
                    color=BLUE,
                    zorder=3,
                )
            elif (is_low_group and val < 86.0 and ci < 3) or val < 60.0:
                ax.text(
                    cx,
                    y,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=12.5,
                    fontweight="bold",
                    color=RED,
                )
            else:
                ax.text(
                    cx,
                    y,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=12.4,
                    color=INK,
                )

        if idx == 0:
            ax.plot([0.25, 11.00], [y - 0.23, y - 0.23], color=MUTED, lw=1.0)
        y -= step

    ax.plot([0.25, 11.00], [0.43, 0.43], color=INK, lw=1.5)
    ax.text(
        0.35,
        0.10,
        "Blue pill = highest system per group   ·   Red = lowest non-native accuracies   ·   All native gaps p < 0.0001",
        fontsize=11.0,
        color=MUTED,
        va="bottom",
    )
    return save_both_atomic(fig, out_stem)


def draw_hasini_q1_spread(out_stem: Path) -> tuple[Path, Path]:
    """Slide 5: Large, crisp Native vs. Non-Native dumbbell spread plot across 4 systems."""
    plot_font.setup(size=12.5)
    fig, ax = plt.subplots(figsize=(11.4, 4.7))
    _clean_axes(ax, grid_axis="x")

    systems = ["Wispr", "Apple", "Meta", "Vosk"]
    native_vals = [98.3, 96.7, 92.4, 83.4]
    # Countries ordered: Pakistan, India, Sri Lanka, Bangladesh, Nepal, Thailand, Cambodia
    non_native = [
        [94.4, 96.7, 94.5, 89.5, 92.2, 89.7, 82.8],
        [95.4, 94.6, 91.2, 89.1, 86.6, 85.8, 85.5],
        [91.1, 90.4, 87.7, 80.7, 83.5, 74.5, 81.9],
        [78.8, 76.2, 77.2, 62.3, 65.4, 57.3, 68.0],
    ]
    worst_labs = [
        "Cambodia 82.8%",
        "Cambodia 85.5%",
        "Thailand 74.5%",
        "Thailand 57.3%",
    ]
    best_nn_labs = ["India 96.7%", "Pakistan 95.4%", "Pakistan 91.1%", "Pakistan 78.8%"]

    y_pos = np.arange(len(systems))
    for i, (nv, nn_vals, wlab, blab) in enumerate(
        zip(native_vals, non_native, worst_labs, best_nn_labs)
    ):
        lo, hi = min(nn_vals), max(nn_vals)
        # Soft shaded range bar from lowest non-native to native
        ax.plot(
            [lo, nv],
            [i, i],
            color=RULE,
            lw=5.5,
            solid_capstyle="round",
            alpha=0.65,
            zorder=2,
        )
        ax.scatter(
            nn_vals,
            [i] * len(nn_vals),
            s=80,
            color="white",
            edgecolors=MUTED,
            linewidths=1.6,
            zorder=3,
        )
        ax.scatter(
            [lo], [i], s=115, color=RED, edgecolors="white", linewidths=1.0, zorder=4
        )
        ax.scatter(
            [nv],
            [i],
            s=135,
            marker="D",
            color=BLUE,
            edgecolors="white",
            linewidths=1.0,
            zorder=5,
        )

        ax.text(
            lo,
            i + 0.29,
            wlab,
            ha="center",
            va="top",
            fontsize=11.0,
            fontweight="bold",
            color=RED,
        )
        ax.text(
            nv + 0.8,
            i,
            f"{nv:.1f}%",
            ha="left",
            va="center",
            fontsize=11.8,
            fontweight="bold",
            color=BLUE,
        )
        ax.text(
            (lo + nv) / 2,
            i - 0.24,
            f"{nv - lo:.1f} pt gap",
            ha="center",
            va="bottom",
            fontsize=10.5,
            color=MUTED,
        )

    ax.scatter(
        [], [], s=110, marker="D", color=BLUE, label="Native English mean (n = 90)"
    )
    ax.scatter(
        [],
        [],
        s=80,
        color="white",
        edgecolors=MUTED,
        linewidths=1.6,
        label="Other non-native countries",
    )
    ax.scatter([], [], s=100, color=RED, label="Lowest country group")
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor=RULE_LIGHT,
        fontsize=11.2,
        borderpad=0.6,
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(systems, fontsize=13.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(52, 105)
    ax.set_ylim(3.65, -0.58)
    ax.set_xlabel("Mean Word Accuracy (%)", fontsize=12.5)

    return save_both_atomic(fig, out_stem)


def draw_hasini_q2_bars(out_stem: Path) -> tuple[Path, Path]:
    """Slide 6: Spacious High vs. Low Joshi Resource comparison across all 4 systems."""
    plot_font.setup(size=12.5)
    fig, ax = plt.subplots(figsize=(11.2, 4.6))
    _clean_axes(ax, grid_axis="x")

    systems = ["Wispr", "Apple", "Meta", "Vosk"]
    high_med = np.array([97.1, 95.7, 89.9, 75.4])
    low_med = np.array([97.1, 94.2, 89.9, 75.4])
    p_notes = [
        "0.0 pt gap (n.s.)",
        "1.5 pt gap (n.s.)",
        "0.0 pt gap (n.s.)",
        "0.0 pt gap (n.s.)",
    ]

    y = np.arange(len(systems))
    bar_h = 0.30

    ax.barh(
        y - bar_h / 2,
        high_med,
        height=bar_h,
        color=BLUE,
        label="High-resource languages (Joshi Classes 3-5, n = 117)",
        zorder=3,
    )
    ax.barh(
        y + bar_h / 2,
        low_med,
        height=bar_h,
        color=MUTED,
        alpha=0.65,
        label="Low-resource languages (Joshi Classes 0-2, n = 120)",
        zorder=3,
    )

    for yi, hv, lv, ptxt in zip(y, high_med, low_med, p_notes):
        ax.text(
            hv + 0.7,
            yi - bar_h / 2,
            f"{hv:.1f}%",
            va="center",
            fontsize=11.5,
            fontweight="bold",
            color=BLUE,
        )
        ax.text(
            lv + 0.7,
            yi + bar_h / 2,
            f"{lv:.1f}%",
            va="center",
            fontsize=11.5,
            color=INK,
        )
        ax.text(105.0, yi, ptxt, va="center", ha="left", fontsize=11.2, color=MUTED)

    ax.set_yticks(y)
    ax.set_yticklabels(systems, fontsize=13.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xticks([60, 70, 80, 90, 100])
    ax.set_xlim(60, 118)
    ax.set_ylim(4.45, -0.55)
    ax.set_xlabel("Median Word Accuracy (%)", fontsize=12.5)
    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor=RULE_LIGHT,
        fontsize=11.2,
    )

    return save_both_atomic(fig, out_stem)


def draw_hasini_q2_thai_effect(out_stem: Path) -> tuple[Path, Path]:
    """Slide 7: Spacious pooled GEE forest plot showing how high-resource Thai drives the Q2 null result."""
    plot_font.setup(size=12.5)
    fig, ax = plt.subplots(figsize=(11.2, 4.5))
    _clean_axes(ax, grid_axis="x")

    conds = [
        "All 26 L1 languages\n(main pooled test)",
        "Excluding Thai\n(exploratory check)",
        "Thai coded low-resource\n(sensitivity check)",
    ]
    gaps = np.array([-1.4, -3.9, -5.3])
    half_ci = np.array([2.6, 2.4, 2.2])
    cols = [MUTED, BLUE, RED]
    p_labs = [
        "-1.4 pts  (p = 0.28, not significant)",
        "-3.9 pts  (p = 0.001)",
        "-5.3 pts  (p < 0.0001)",
    ]

    yr = np.arange(len(conds))
    ax.axvline(0.0, color=INK, linestyle="--", lw=1.4, zorder=2)
    ax.text(
        0.18, -0.45, "No difference (0 pts)", fontsize=11.0, color=MUTED, va="center"
    )

    ax.errorbar(
        gaps,
        yr,
        xerr=half_ci,
        fmt="none",
        ecolor=INK,
        elinewidth=2.0,
        capsize=5.5,
        zorder=3,
    )
    ax.scatter(gaps, yr, s=140, c=cols, edgecolors="white", linewidths=1.2, zorder=4)

    for yi, g, plab, col in zip(yr, gaps, p_labs, cols):
        tx = g - 0.6 if yi == 0 else g
        ax.text(
            tx,
            yi - 0.27,
            plab,
            ha="center",
            va="bottom",
            fontsize=12.0,
            fontweight="bold" if col != MUTED else "normal",
            color=col if col != MUTED else INK,
        )

    ax.text(
        0.03,
        0.08,
        "Why no overall resource-tier gap?\nThai is classed as high-resource (Joshi Class 3), yet scored near the bottom (85.8% Apple, 57.3% Vosk).",
        transform=ax.transAxes,
        fontsize=11.4,
        color=RED,
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.45",
            "facecolor": RED_TINT,
            "edgecolor": RED,
            "linewidth": 1.0,
        },
    )

    ax.set_yticks(yr)
    ax.set_yticklabels(conds, fontsize=12.2, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(-8.5, 2.6)
    ax.set_ylim(2.95, -0.68)
    ax.set_xlabel(
        "Pooled Low-Resource vs. High-Resource Accuracy Gap (percentage points, 95% CI)",
        fontsize=12.0,
    )

    return save_both_atomic(fig, out_stem)


def draw_hasini_q3_examples(out_stem: Path) -> tuple[Path, Path]:
    """Slide 8: Clean, big-type real GMU missed-word passage spotlight (zero clutter)."""
    plot_font.setup(size=13.0)
    fig, ax = plt.subplots(figsize=(12.0, 4.7))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    ax.text(
        0.20,
        4.48,
        "Real GMU example: speaker khmer7 (73.9% accuracy on Apple)  ·  missed words in red",
        fontsize=13.2,
        fontweight="bold",
        color=INK,
        va="top",
    )
    _pill(ax, 0.20, 2.05, 11.60, 2.05, TINT_GRAY, RULE, lw=1.2, radius=0.12)

    line1 = [
        ("Ask her to bring", False),
        ("these things", True),
        ("with her from the store: six", False),
        ("spoons", True),
        ("of", False),
        ("fresh snow peas,", True),
    ]
    line2 = [
        ("five", True),
        ("thick slabs", True),
        ("of blue cheese... scoop", False),
        ("these things", True),
        ("into three", False),
        ("red bags.", True),
    ]

    def _draw_line(y_line: float, tokens: list[tuple[str, bool]]) -> None:
        x_cur = 0.52
        for text, is_err in tokens:
            if is_err:
                est_w = 0.112 * len(text) + 0.18
                _pill(
                    ax,
                    x_cur - 0.04,
                    y_line - 0.19,
                    est_w,
                    0.38,
                    RED_TINT,
                    RED,
                    lw=1.1,
                    radius=0.07,
                    zorder=3,
                )
                ax.text(
                    x_cur + est_w / 2 - 0.04,
                    y_line,
                    text,
                    ha="center",
                    va="center",
                    fontsize=13.0,
                    fontweight="bold",
                    color=RED,
                    zorder=4,
                )
                x_cur += est_w + 0.13
            else:
                ax.text(
                    x_cur,
                    y_line,
                    text,
                    ha="left",
                    va="center",
                    fontsize=13.0,
                    color=INK,
                    zorder=3,
                )
                x_cur += 0.102 * len(text) + 0.15

    _draw_line(3.42, line1)
    _draw_line(2.68, line2)

    # Three clean, airy typographic takeaways underneath (zero boxes!)
    cols = [
        (
            0.25,
            "Ending consonant clusters",
            "spoons, slabs, bags, kids, six",
            "6 of 8 Cambodian speakers\nmissed 'slabs'.",
        ),
        (
            4.35,
            '"th" sounds',
            "these, things, thick, three",
            "5 of 8 Cambodian speakers\nmissed 'these things'.",
        ),
        (
            8.45,
            "Group-specific patterns",
            '"she can" in Nepali speakers',
            "8 of 19 Nepali speakers missed it\n(0 of 90 native speakers).",
        ),
    ]
    for idx, (x, head, words, stat) in enumerate(cols):
        ax.plot([x, x + 3.25], [1.62, 1.62], color=RED if idx < 2 else BLUE, lw=2.0)
        ax.text(
            x,
            1.44,
            head,
            fontsize=12.8,
            fontweight="bold",
            color=RED if idx < 2 else BLUE,
            va="top",
        )
        ax.text(x, 1.00, words, fontsize=11.8, fontweight="bold", color=INK, va="top")
        ax.text(x, 0.56, stat, fontsize=11.0, color=MUTED, va="top", linespacing=1.35)

    return save_both_atomic(fig, out_stem)


def draw_hasini_q3_odds_ratios(out_stem: Path) -> tuple[Path, Path]:
    """Slide 9: Large, crisp GEE word-level odds-ratio forest plot."""
    plot_font.setup(size=12.5)
    fig, ax = plt.subplots(figsize=(11.4, 4.5))
    _clean_axes(ax, grid_axis="x")

    labels = [
        '"th" words\n(Thai & Khmer vs. other L1s)',
        "Ending consonant clusters\n(Non-native vs. Native, excl. Vosk)",
        "Ending consonant clusters\n(Non-native vs. Native, all 4 systems)",
        '"s" + consonant start\n(Non-native vs. Native)',
    ]
    ors = np.array([2.08, 2.01, 1.30, 0.93])
    lo = np.array([1.53, 1.30, 1.08, 0.80])
    hi = np.array([2.82, 3.12, 1.57, 1.08])
    notes = [
        "2.08x  (p < 0.0001)",
        "2.01x  (p = 0.005)",
        "1.30x  (p = 0.019)",
        "0.93x  (not significant)",
    ]
    colors = [RED, BLUE, BLUE_MID, MUTED]

    y = np.arange(len(labels))
    ax.axvline(1.0, color=INK, linestyle="--", linewidth=1.3, zorder=2)
    ax.text(
        1.04, 3.45, "No extra errors (1.0x)", fontsize=10.8, color=MUTED, va="center"
    )

    ax.errorbar(
        ors,
        y,
        xerr=[ors - lo, hi - ors],
        fmt="none",
        ecolor=INK,
        elinewidth=2.0,
        capsize=5.0,
        zorder=3,
    )
    ax.scatter(ors, y, s=140, c=colors, edgecolors="white", linewidths=1.2, zorder=4)

    for yi, h_val, ntxt, col in zip(y, hi, notes, colors):
        ax.text(
            h_val + 0.08,
            yi,
            ntxt,
            va="center",
            fontsize=12.2,
            fontweight="bold" if col in {RED, BLUE} else "normal",
            color=col if col != MUTED else MUTED,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=12.0, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0.65, 3.95)
    ax.set_ylim(3.70, -0.55)
    ax.set_xlabel(
        "Excess Word-Error Odds Ratio (95% CI, Holm-corrected)", fontsize=12.0
    )

    return save_both_atomic(fig, out_stem)


# ===========================================================================
# PART 2: BIGGER IDEA, ACTION FRAMEWORK, DATASETS & MODELS (Slides 10 - 14)
# ===========================================================================


def draw_bigger_idea_pipeline(out_stem: Path) -> tuple[Path, Path]:
    """Slide 10: Clean 5-step clinical example showing controlled speech -> broken action."""
    plot_font.setup(size=12.5)
    fig, ax = plt.subplots(figsize=(12.2, 4.4))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    steps = [
        (
            0.15,
            2.05,
            "1  Real Voice",
            TINT_GRAY,
            RULE,
            INK,
            "Khmer speaker\n5s real clip",
            "voice & accent",
        ),
        (
            2.60,
            2.05,
            "2  Target Task",
            "white",
            RULE,
            INK,
            '"Prescribe\nsixteen mg\ndaily"',
            "held constant",
        ),
        (
            5.05,
            2.15,
            "3  Controlled TTS",
            BLUE_TINT,
            BLUE,
            BLUE,
            "Speaks task\nin that accent",
            "human-calibrated",
        ),
        (
            7.60,
            2.05,
            "4  Local ASR",
            "white",
            RULE,
            INK,
            '"Prescribe\nsixty mg\ndaily"',
            "1 word misheard",
        ),
        (
            10.05,
            2.00,
            "5  Action",
            RED_TINT,
            RED,
            RED,
            "prescribe(\n  60 mg\n)\nWRONG DOSE",
            "action failed",
        ),
    ]

    for x, w, head, fc, ec, hc, body, foot in steps:
        ax.text(
            x + w / 2,
            4.20,
            head,
            ha="center",
            va="top",
            fontsize=12.5,
            fontweight="bold",
            color=hc,
        )
        _pill(
            ax, x, 1.00, w, 2.75, fc, ec, lw=1.5 if fc != "white" else 1.2, radius=0.14
        )
        ax.text(
            x + w / 2,
            2.38,
            body,
            ha="center",
            va="center",
            fontsize=12.2,
            fontweight="bold" if hc in {BLUE, RED} else "normal",
            color=RED if hc == RED else INK,
            linespacing=1.45,
        )
        ax.text(
            x + w / 2, 0.62, foot, ha="center", va="top", fontsize=11.0, color=MUTED
        )

    for x0, x1 in [(2.28, 2.52), (4.73, 4.97), (7.28, 7.52), (9.73, 9.97)]:
        _arrow(ax, x0, 2.38, x1, 2.38)

    return save_both_atomic(fig, out_stem)


def draw_action_framework(out_stem: Path) -> tuple[Path, Path]:
    """Slide 11: Clean minimal 2x2 white grid of 4 action domains (32 tasks total)."""
    plot_font.setup(size=12.5)
    fig, ax = plt.subplots(figsize=(12.2, 4.9))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.9)
    ax.axis("off")

    ax.plot([6.10, 6.10], [0.85, 4.75], color=RULE, lw=1.2)
    ax.plot([0.25, 11.95], [2.80, 2.80], color=RULE, lw=1.2)

    domains = [
        (
            0.35,
            4.65,
            "Clinical  (8 tasks)",
            "Motivated by clinical ASR bias (Kumar et al., 2025)",
            '"Prescribe sixteen milligrams for daily blood pressure"',
            '"Flag third allergy and check throat health"',
            BLUE,
        ),
        (
            6.45,
            4.65,
            "Legal  (8 tasks)",
            "Court filings, witness records, and contract clauses",
            '"Seal six witness drafts and export court logs"',
            '"Flag clause thirteen on Thursday for oath review"',
            BLUE,
        ),
        (
            0.35,
            2.52,
            "Financial  (8 tasks)",
            "Money transfers, billing receipts, and orders",
            '"Transfer sixteen dollars to savings"',
            '"Download all March receipts and ask billing"',
            INK,
        ),
        (
            6.45,
            2.52,
            "Daily Life & Browser  (8 tasks)",
            "Local tabs, calendars, scripts, and spreadsheets",
            '"Book the third room on Thursday at three"',
            '"Open the tasks dashboard for this week"',
            INK,
        ),
    ]

    for x, y, title, sub, ex1, ex2, col in domains:
        ax.text(x, y, title, fontsize=14.4, fontweight="bold", color=col, va="top")
        ax.text(x, y - 0.37, sub, fontsize=11.2, color=MUTED, va="top")
        ax.text(
            x, y - 0.86, f"•  {ex1}", fontsize=11.6, style="italic", color=INK, va="top"
        )
        ax.text(
            x, y - 1.26, f"•  {ex2}", fontsize=11.6, style="italic", color=INK, va="top"
        )

    ax.plot([0.25, 11.95], [0.68, 0.68], color=RULE_LIGHT, lw=1.0)
    ax.text(
        6.10,
        0.30,
        'Every domain tests 4 sound conditions (2 tasks each):   Control   ·   Ending clusters   ·   "th" sounds   ·   Minimal pairs',
        ha="center",
        va="center",
        fontsize=11.6,
        fontweight="bold",
        color=INK,
    )

    return save_both_atomic(fig, out_stem)


def draw_datasets_joshi_bars(
    gmu_json: Path | None, out_stem: Path
) -> tuple[Path, Path]:
    """Slide 12: Large, crisp horizontal bar chart of GMU speakers by Joshi resource tier."""
    plot_font.setup(size=12.5)
    tier_counts = {5: 94, 4: 33, 3: 83, 2: 23, 1: 81, 0: 15}
    if gmu_json and gmu_json.is_file():
        data = json.loads(gmu_json.read_text(encoding="utf-8"))
        tier_counts = {k: 0 for k in [5, 4, 3, 2, 1, 0]}
        for row in data.get("l1_summary", []):
            jc = int(row.get("joshi_class", -1))
            if jc in tier_counts:
                tier_counts[jc] += int(row["n"])

    fig, ax = plt.subplots(figsize=(11.4, 4.7))
    _clean_axes(ax, grid_axis="x")

    tiers = [
        (5, "Class 5  (English, contact English)", BLUE),
        (4, "Class 4  (Hindi)", BLUE_MID),
        (3, "Class 3  (Urdu, Thai, Bengali, Tamil)", BLUE_MID),
        (2, "Class 2  (Punjabi, Marathi)", MUTED),
        (1, "Class 1  (Nepali, Gujarati, Telugu, Khmer...)", MUTED),
        (0, "Class 0  (Sinhala, Pahari, Sylheti, Chittagonian)", RED),
    ]
    y_pos = np.arange(len(tiers))
    counts = [tier_counts[t[0]] for t in tiers]
    total = sum(counts)
    colors = [t[2] for t in tiers]
    labels = [t[1] for t in tiers]

    bars = ax.barh(y_pos, counts, height=0.56, color=colors, edgecolor="none", zorder=3)
    for bar, cnt in zip(bars, counts):
        pct = 100.0 * cnt / total
        ax.text(
            cnt + 2.0,
            bar.get_y() + bar.get_height() / 2,
            f"n = {cnt}  ({pct:.0f}%)",
            va="center",
            fontsize=12.0,
            fontweight="bold",
            color=INK,
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=11.8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 122)
    ax.set_xlabel(
        "Speakers in GMU Archive (n = 329 classified across 25 L1s; 2 unclassified)",
        fontsize=11.8,
    )

    return save_both_atomic(fig, out_stem)


def draw_datasets_corpora_table(out_stem: Path) -> tuple[Path, Path]:
    """Slide 13: Ultra-spacious table of our 3 human speech corpora and 32-task benchmark."""
    plot_font.setup(size=12.5)
    fig, ax = plt.subplots(figsize=(12.0, 4.7))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    headers = [
        (0.20, "Dataset / Suite"),
        (3.40, "Scale"),
        (6.00, "Joshi Tiers"),
        (7.50, "Role in Pipeline"),
    ]
    for hx, htxt in headers:
        ax.text(
            hx, 4.38, htxt, fontsize=12.8, fontweight="bold", color=INK, va="center"
        )
    ax.plot([0.15, 11.85], [4.08, 4.08], color=INK, lw=1.5)

    rows = [
        (
            "GMU Speech Accent Archive",
            "331 speakers · 27 L1s",
            "Classes 0-5",
            "Real voice anchors & shared baseline",
            False,
        ),
        (
            "AI4Bharat Svarah",
            "19 Indian L1s · ~9.6 hrs",
            "Classes 1-4",
            "Diverse held-out sentences for calibration",
            False,
        ),
        (
            "IWSLT Radio Speech",
            "Low-resource expansion",
            "Classes 0-1",
            "Adds small-group speakers (Khmer, Sylheti)",
            False,
        ),
        (
            "Action Benchmark (Ours)",
            "32 tasks (4 domains × 8)",
            "All L1s",
            "Clinical, Legal, Financial & Daily actions",
            True,
        ),
    ]

    y = 3.45
    for idx, (name, scale, joshi, role, hi) in enumerate(rows):
        if idx % 2 == 1:
            ax.add_patch(
                plt.Rectangle(
                    (0.15, y - 0.44),
                    11.70,
                    0.88,
                    facecolor=TINT_GRAY,
                    edgecolor="none",
                    zorder=0,
                )
            )
        ax.text(
            0.20,
            y,
            name,
            fontsize=12.6,
            fontweight="bold",
            color=BLUE if hi else INK,
            va="center",
        )
        ax.text(3.40, y, scale, fontsize=12.0, color=INK, va="center")
        ax.text(
            6.00,
            y,
            joshi,
            fontsize=11.8,
            fontweight="bold",
            color=BLUE if hi else MUTED,
            va="center",
        )
        ax.text(7.50, y, role, fontsize=11.6, color=MUTED, va="center")
        y -= 0.92

    ax.plot([0.15, 11.85], [0.22, 0.22], color=INK, lw=1.5)
    return save_both_atomic(fig, out_stem)


def draw_models_stack(out_stem: Path) -> tuple[Path, Path]:
    """Slide 14: Clean 4-column typographic open local model lineup."""
    plot_font.setup(size=12.8)
    fig, ax = plt.subplots(figsize=(12.2, 4.6))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    cols = [
        (
            0.15,
            "1. Speech Generation",
            "Speak any task",
            ["F5-TTS", "AI4Bharat IndicF5", "Qwen3-TTS (1.7B)", "NVIDIA Magpie"],
        ),
        (
            3.20,
            "2. Fidelity Check",
            "Keep voice & accent",
            ["ECAPA-TDNN", "CommonAccent", "Human-Paired Gate"],
        ),
        (
            6.25,
            "3. Speech-to-Text",
            "Transcribe audio",
            [
                "NVIDIA Parakeet v3",
                "NVIDIA Nemotron",
                "NVIDIA Canary-Qwen",
                "Whisper v3 Turbo",
                "Qwen3-ASR (1.7B)",
            ],
        ),
        (
            9.30,
            "4. Action Eval",
            "Run & score actions",
            [
                "Tool-Call Parser",
                "Clinical & Legal",
                "Finance & Daily",
                "Action Failure / EAR",
            ],
        ),
    ]

    for idx, (x, title, sub, models) in enumerate(cols):
        ax.plot(
            [x, x + 2.70], [4.32, 4.32], color=BLUE if idx in {0, 2} else MUTED, lw=2.2
        )
        ax.text(
            x,
            4.14,
            title,
            fontsize=13.5,
            fontweight="bold",
            color=BLUE if idx in {0, 2} else INK,
            va="top",
        )
        ax.text(x, 3.72, sub, fontsize=11.4, color=MUTED, va="top")

        y = 3.10
        for m in models:
            ax.text(x, y, f"•  {m}", fontsize=12.4, color=INK, va="top")
            y -= 0.54

        if idx < len(cols) - 1:
            ax.plot([x + 2.88, x + 2.88], [0.45, 4.32], color=RULE_LIGHT, lw=1.0)

    return save_both_atomic(fig, out_stem)


# ===========================================================================
# PART 3: PROPOSED RQs, PARADIGM FIGURES & RESULTS (Slides 15 - 19)
# ===========================================================================


def draw_proposed_rqs(out_stem: Path) -> tuple[Path, Path]:
    """Slide 15: Proposed 3 RQs + concise 1-line hypothesis for each."""
    plot_font.setup(size=13.0)
    fig, ax = plt.subplots(figsize=(12.2, 4.8))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    rqs = [
        (
            3.60,
            "RQ 1",
            "Do first-language sound gaps beat country & Joshi tier?",
            "Hypothesis: Missing L1 sounds pull even higher-resource languages (e.g., Thai) far below their Joshi tier.",
        ),
        (
            2.02,
            "RQ 2",
            "Do open voice cloners soften accents, and can we calibrate them?",
            "Hypothesis: Default cloning flattens real accent gaps (slope < 1); human-paired calibration restores 1:1 fidelity.",
        ),
        (
            0.44,
            "RQ 3",
            "When do modest transcription errors break high-stakes actions?",
            "Hypothesis: Critical slots (doses, clauses, numbers) amplify small ASR gaps into severe non-linear action failures.",
        ),
    ]

    for idx, (y, tag, q, hyp) in enumerate(rqs):
        _pill(ax, 0.30, y + 0.16, 1.00, 0.54, BLUE, BLUE, lw=0.5, radius=0.10)
        ax.text(
            0.80,
            y + 0.43,
            tag,
            ha="center",
            va="center",
            fontsize=14.0,
            fontweight="bold",
            color="white",
        )
        ax.text(
            1.65,
            y + 0.68,
            q,
            ha="left",
            va="top",
            fontsize=15.2,
            fontweight="bold",
            color=INK,
        )
        ax.text(1.65, y + 0.18, hyp, ha="left", va="top", fontsize=12.2, color=MUTED)
        if idx < len(rqs) - 1:
            ax.plot([0.30, 11.90], [y - 0.34, y - 0.34], color=RULE_LIGHT, lw=1.0)

    return save_both_atomic(fig, out_stem)


def draw_rq1_paradigm_and_observed(gmu_json: Path, out_stem: Path) -> tuple[Path, Path]:
    """Slide 16: Refined appx_paradigm_empirical style (Expected Pattern vs Observed Real GMU L1s)."""
    plot_font.setup(size=12.0)
    data = json.loads(gmu_json.read_text(encoding="utf-8"))

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.6, 5.0), sharey=True)
    fig.subplots_adjust(wspace=0.12)

    xs = np.linspace(0.0, 5.0, 120)
    resource_curve = 89.0 + 7.8 * (1.0 - np.exp(-0.55 * xs))

    # --- Panel A: Expected Pattern ---
    _clean_axes(ax_a, grid_axis="y")
    ax_a.plot(
        xs,
        resource_curve,
        color=INK,
        linestyle="--",
        lw=2.0,
        label="Expected resource trend",
    )
    ax_a.plot(
        xs,
        np.full_like(xs, 96.8),
        color=RULE,
        linestyle=":",
        lw=1.7,
        label="Native English ceiling",
    )

    # Hollow baseline dots -> solid red shifted dots with crisp arrows
    ax_a.scatter(
        [3.0, 1.0],
        [95.2, 92.3],
        s=70,
        facecolors="white",
        edgecolors=MUTED,
        linewidths=1.8,
        zorder=3,
    )
    ax_a.scatter(
        [3.0, 1.0],
        [86.0, 85.5],
        s=105,
        color=RED,
        edgecolors="white",
        linewidths=1.0,
        zorder=4,
    )
    for x_d, y_top, y_bot in [(3.0, 94.6, 86.7), (1.0, 91.7, 86.2)]:
        ax_a.annotate(
            "",
            xy=(x_d, y_bot),
            xytext=(x_d, y_top),
            arrowprops={
                "arrowstyle": "-|>,head_length=0.55,head_width=0.35",
                "lw": 2.0,
                "color": RED,
            },
        )
    ax_a.text(
        3.18,
        90.4,
        "Missing L1 sounds\n('th' + final clusters)\ndrop below tier",
        fontsize=11.2,
        fontweight="bold",
        color=RED,
        va="center",
    )
    ax_a.text(0.15, 97.3, "Native ceiling (~97%)", fontsize=10.8, color=MUTED)

    ax_a.set_title(
        "A. Expected Pattern (RQ1 Hypothesis)",
        fontsize=13.2,
        fontweight="bold",
        color=INK,
        pad=12,
        loc="left",
    )
    ax_a.set_xlabel(
        "Joshi Resource Tier (0 = Left-Behind  to  5 = Winner)", fontsize=11.5
    )
    ax_a.set_ylabel("ASR Word Accuracy (%)", fontsize=12.0)
    ax_a.set_xticks([0, 1, 2, 3, 4, 5])
    ax_a.set_xlim(-0.45, 5.45)
    ax_a.set_ylim(82.5, 99.5)
    ax_a.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor=RULE_LIGHT,
        fontsize=10.4,
    )

    # --- Panel B: Observed Real GMU L1 Data (n >= 7) ---
    _clean_axes(ax_b, grid_axis="y")
    ax_b.plot(xs, resource_curve, color=RULE, linestyle="--", lw=1.6, zorder=1)

    l1_rows = [r for r in data["l1_summary"] if r["n"] >= 7 and r["joshi_class"] >= 0]
    label_offsets = {
        "English": (-0.12, 0.95, "right"),
        "Hindi": (0.05, -0.82, "center"),
        "Tamil": (0.08, 0.78, "left"),
        "Urdu": (0.14, -0.32, "left"),
        "Bengali": (0.14, -0.42, "left"),
        "Thai": (0.16, 0.00, "left"),
        "Marathi": (0.14, 0.45, "left"),
        "Punjabi": (0.14, -0.35, "left"),
        "Malayalam": (-0.14, 0.65, "right"),
        "Kannada": (0.14, 0.15, "left"),
        "Telugu": (0.14, -0.20, "left"),
        "Gujarati": (-0.14, -0.58, "right"),
        "Nepali": (0.16, 0.05, "left"),
        "Khmer": (0.16, -0.10, "left"),
        "Sinhala": (0.16, 0.15, "left"),
    }

    for r in l1_rows:
        name = r["l1_language"]
        jc = float(r["joshi_class"])
        acc = float(r["mean"])
        if name == "English":
            col, sz = BLUE, 115
        elif name in {"Thai", "Khmer", "Nepali"}:
            col, sz = RED, 105
        else:
            col, sz = TEAL, 78

        ax_b.scatter(
            [jc], [acc], s=sz, color=col, edgecolors="white", linewidths=1.0, zorder=4
        )
        dx, dy, ha = label_offsets.get(name, (0.14, 0.0, "left"))
        txt = (
            f"{name} {acc:.1f}%"
            if name
            in {"English", "Thai", "Khmer", "Nepali", "Sinhala", "Hindi", "Tamil"}
            else f"{name}"
        )
        ax_b.text(
            jc + dx,
            acc + dy,
            txt,
            ha=ha,
            va="center",
            fontsize=10.8 if col != TEAL else 9.8,
            fontweight="bold" if col in {BLUE, RED} else "normal",
            color=col if col in {BLUE, RED} else INK,
        )

    ax_b.text(
        0.04,
        0.05,
        "Observed GMU Apple ASR (n = 331, 27 L1s)\nKW H = 54.6, p = 2.1e-6",
        transform=ax_b.transAxes,
        fontsize=10.4,
        color=INK,
        bbox={"boxstyle": "round,pad=0.38", "facecolor": TINT_GRAY, "edgecolor": RULE},
    )

    ax_b.set_title(
        "B. Observed GMU Results (Real Data)",
        fontsize=13.2,
        fontweight="bold",
        color=TEAL,
        pad=12,
        loc="left",
    )
    ax_b.set_xlabel(
        "Joshi Resource Tier (0 = Left-Behind  to  5 = Winner)", fontsize=11.5
    )
    ax_b.set_xticks([0, 1, 2, 3, 4, 5])
    ax_b.set_xlim(-0.45, 5.45)

    return save_both_atomic(fig, out_stem)


def draw_rq2_expected_pattern(out_stem: Path) -> tuple[Path, Path]:
    """Slide 17: Refined appx_paradigm_empirical style (RQ2 Accent Softening vs Calibration)."""
    plot_font.setup(size=12.0)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.6, 5.0), sharey=True)
    fig.subplots_adjust(wspace=0.12)

    accents = [
        ("English", 3.3, 3.2, 3.3, BLUE),
        ("Hindi", 4.1, 3.6, 4.2, MUTED),
        ("Urdu", 5.1, 4.0, 5.1, MUTED),
        ("Sinhala", 9.8, 5.6, 9.5, MUTED),
        ("Nepali", 12.0, 6.4, 11.7, RED),
        ("Thai", 14.2, 7.2, 13.8, RED),
        ("Khmer", 14.5, 7.6, 14.3, RED),
    ]
    x_line = np.linspace(1.5, 16.5, 80)
    y_default = 2.0 + 0.38 * x_line
    y_calib = 0.3 + 0.96 * x_line

    # --- Panel A ---
    _clean_axes(ax_a, grid_axis="y")
    ax_a.plot(
        x_line,
        x_line,
        color=MUTED,
        linestyle=":",
        lw=1.8,
        label="1:1 Ideal human fidelity (slope = 1.0)",
    )
    ax_a.plot(
        x_line,
        y_default,
        color=INK,
        linestyle="--",
        lw=2.2,
        label="Default voice cloning (slope < 1)",
    )
    ax_a.fill_between(
        x_line,
        y_default,
        x_line,
        where=(x_line > y_default),
        color=RED_TINT,
        alpha=0.72,
    )

    a_offsets = {
        "English": (0.15, -1.05, "left"),
        "Sinhala": (-0.25, 0.78, "right"),
        "Nepali": (-0.25, 0.85, "right"),
        "Thai": (0.25, -0.95, "left"),
        "Khmer": (-0.25, 0.90, "right"),
    }
    for name, hx, dy, _, col in accents:
        ax_a.scatter(
            [hx], [dy], s=92, color=col, edgecolors="white", linewidths=1.0, zorder=4
        )
        if name in a_offsets:
            dx, dy_t, ha = a_offsets[name]
            ax_a.text(
                hx + dx,
                dy + dy_t,
                name,
                fontsize=10.8,
                fontweight="bold" if col == RED else "normal",
                color=col if col != MUTED else INK,
                ha=ha,
            )

    ax_a.text(
        9.6,
        12.6,
        "Hidden real error\n(Accent Softening)",
        fontsize=11.4,
        fontweight="bold",
        color=RED,
        ha="center",
    )
    ax_a.set_title(
        "A. Default Voice Cloning (Expected)",
        fontsize=13.2,
        fontweight="bold",
        color=INK,
        pad=12,
        loc="left",
    )
    ax_a.set_xlabel("Real Human ASR Word Error Rate (%)", fontsize=11.5)
    ax_a.set_ylabel("Synthetic Speech ASR Word Error Rate (%)", fontsize=12.0)
    ax_a.set_xlim(1.5, 16.8)
    ax_a.set_ylim(1.5, 16.8)
    ax_a.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor=RULE_LIGHT,
        fontsize=10.2,
    )

    # --- Panel B ---
    _clean_axes(ax_b, grid_axis="y")
    ax_b.plot(
        x_line,
        x_line,
        color=MUTED,
        linestyle=":",
        lw=1.7,
        label="1:1 Ideal human fidelity",
    )
    ax_b.plot(
        x_line, y_default, color=RULE, linestyle="--", lw=1.6, label="Default cloning"
    )
    ax_b.plot(x_line, y_calib, color=TEAL, lw=2.5, label="Calibrated guidance (APCG)")
    ax_b.fill_between(
        x_line,
        y_default,
        y_calib,
        where=(y_calib > y_default),
        color=TEAL_TINT,
        alpha=0.82,
    )

    label_b_pos = {
        "English": (0.20, -1.10, "left"),
        "Sinhala": (-0.50, 0.70, "right"),
        "Nepali": (-0.50, 0.70, "right"),
        "Thai": (0.48, -0.70, "left"),
        "Khmer": (-0.50, 0.75, "right"),
    }
    for name, hx, dy, cy, col in accents:
        ax_b.scatter(
            [hx],
            [dy],
            s=60,
            facecolors="white",
            edgecolors=MUTED,
            linewidths=1.5,
            zorder=3,
        )
        ax_b.scatter(
            [hx],
            [cy],
            s=98,
            color=TEAL if col != BLUE else BLUE,
            edgecolors="white",
            linewidths=1.0,
            zorder=5,
        )
        if cy - dy > 2.2:
            ax_b.annotate(
                "",
                xy=(hx, cy - 0.50),
                xytext=(hx, dy + 0.45),
                arrowprops={
                    "arrowstyle": "-|>,head_length=0.50,head_width=0.32",
                    "lw": 1.8,
                    "color": TEAL,
                },
                zorder=4,
            )
        if name in label_b_pos:
            dx, dy_txt, ha = label_b_pos[name]
            ax_b.text(
                hx + dx,
                cy + dy_txt,
                name,
                fontsize=10.8,
                fontweight="bold",
                color=TEAL if col != BLUE else BLUE,
                ha=ha,
            )

    ax_b.text(
        0.96,
        0.06,
        "Expected Pattern · Live GPU Pending",
        transform=ax_b.transAxes,
        ha="right",
        fontsize=10.4,
        fontweight="bold",
        color=MUTED,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": TINT_GRAY, "edgecolor": RULE},
    )
    ax_b.set_title(
        "B. Calibrated Synthesis (Expected)",
        fontsize=13.2,
        fontweight="bold",
        color=TEAL,
        pad=12,
        loc="left",
    )
    ax_b.set_xlabel("Real Human ASR Word Error Rate (%)", fontsize=11.5)
    ax_b.set_xlim(1.5, 16.8)
    ax_b.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor=RULE_LIGHT,
        fontsize=10.2,
    )

    return save_both_atomic(fig, out_stem)


def draw_rq3_expected_pattern(out_stem: Path) -> tuple[Path, Path]:
    """Slide 18: Refined appx_paradigm_empirical style (RQ3 Word Errors to Broken Actions)."""
    plot_font.setup(size=12.0)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.6, 5.0), sharey=True)
    fig.subplots_adjust(wspace=0.12)

    wer = np.linspace(0.0, 20.0, 120)
    y_linear = wer
    y_daily = 0.85 * wer
    y_highstakes = np.minimum(78.0, 3.8 * wer * (1.0 + 0.03 * wer))

    # --- Panel A ---
    _clean_axes(ax_a, grid_axis="y")
    ax_a.plot(
        wer,
        y_linear,
        color=MUTED,
        linestyle=":",
        lw=1.7,
        label="1:1 Proportional line (EAR = 1x)",
    )
    ax_a.plot(
        wer, y_daily, color=INK, linestyle="--", lw=2.2, label="Everyday control tasks"
    )

    pts_a = [
        ("Native", 3.0, 2.5, BLUE),
        ("Hindi", 5.0, 4.2, MUTED),
        ("Nepali", 11.5, 9.8, MUTED),
        ("Khmer", 14.5, 12.4, MUTED),
    ]
    for name, x, y, col in pts_a:
        ax_a.scatter(
            [x], [y], s=92, color=col, edgecolors="white", linewidths=1.0, zorder=4
        )
        ax_a.text(
            x + 0.50, y - 2.4, name, fontsize=10.8, color=col if col != MUTED else INK
        )

    ax_a.text(
        10.5,
        38.0,
        "Filler word drops\nrarely break intent",
        fontsize=11.6,
        color=MUTED,
        ha="center",
    )
    ax_a.set_title(
        "A. Everyday Control Tasks (Expected)",
        fontsize=13.2,
        fontweight="bold",
        color=INK,
        pad=12,
        loc="left",
    )
    ax_a.set_xlabel("Speech-to-Text Word Error Rate (%)", fontsize=11.5)
    ax_a.set_ylabel("Downstream Action Failure Rate (%)", fontsize=12.0)
    ax_a.set_xlim(0, 20.5)
    ax_a.set_ylim(0, 75)
    ax_a.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor=RULE_LIGHT,
        fontsize=10.2,
    )

    # --- Panel B ---
    _clean_axes(ax_b, grid_axis="y")
    ax_b.plot(
        wer,
        y_linear,
        color=MUTED,
        linestyle=":",
        lw=1.7,
        label="1:1 Proportional line (EAR = 1x)",
    )
    ax_b.plot(
        wer,
        y_highstakes,
        color=RED,
        lw=2.5,
        label="Clinical / Legal / Finance slots (EAR > 2x)",
    )
    ax_b.fill_between(wer, y_linear, y_highstakes, color=RED_TINT, alpha=0.78)

    pts_b = [
        ("Native", 3.0, 12.0, BLUE, -0.35, 3.8, "right"),
        ("Hindi", 5.0, 21.0, TEAL, 0.55, 0.0, "left"),
        ("Nepali", 11.5, 52.0, RED, 0.55, 0.0, "left"),
        ("Khmer", 14.5, 65.0, RED, 0.55, 0.0, "left"),
    ]
    for name, x, y, col, dx, dy_txt, ha in pts_b:
        ax_b.scatter(
            [x],
            [x],
            s=60,
            facecolors="white",
            edgecolors=MUTED,
            linewidths=1.5,
            zorder=3,
        )
        ax_b.scatter(
            [x], [y], s=98, color=col, edgecolors="white", linewidths=1.0, zorder=5
        )
        if y - x > 12:
            ax_b.annotate(
                "",
                xy=(x, y - 2.6),
                xytext=(x, x + 2.0),
                arrowprops={
                    "arrowstyle": "-|>,head_length=0.50,head_width=0.32",
                    "lw": 1.8,
                    "color": RED,
                },
                zorder=4,
            )
        ax_b.text(
            x + dx,
            y + dy_txt,
            name,
            fontsize=10.8,
            fontweight="bold",
            color=col,
            ha=ha,
            va="center",
        )

    ax_b.text(
        4.7,
        46.5,
        "1 misheard slot\n('16' -> '60 mg')\n= wrong action",
        fontsize=11.2,
        fontweight="bold",
        color=RED,
        ha="center",
    )
    ax_b.text(
        0.96,
        0.06,
        "Expected Pattern · Live GPU Pending",
        transform=ax_b.transAxes,
        ha="right",
        fontsize=10.4,
        fontweight="bold",
        color=MUTED,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": TINT_GRAY, "edgecolor": RULE},
    )
    ax_b.set_title(
        "B. High-Stakes Critical Slots (Expected)",
        fontsize=13.2,
        fontweight="bold",
        color=RED,
        pad=12,
        loc="left",
    )
    ax_b.set_xlabel("Speech-to-Text Word Error Rate (%)", fontsize=11.5)
    ax_b.set_xlim(0, 20.5)
    ax_b.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor=RULE_LIGHT,
        fontsize=10.2,
    )

    return save_both_atomic(fig, out_stem)


def draw_results_summary_tracker(
    gmu_json: Path | None, out_stem: Path
) -> tuple[Path, Path]:
    """Slide 19: Clean, spacious Results Summary & Live Experiment Tracker."""
    plot_font.setup(size=12.5)
    fig, ax = plt.subplots(figsize=(12.2, 4.7))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    gmu_note = "KW H = 54.6 (p = 2.1e-6); 27 L1s"
    if gmu_json and gmu_json.is_file():
        d = json.loads(gmu_json.read_text(encoding="utf-8"))
        hm = d.get("headline_metrics", {})
        gmu_note = f"KW H = {hm.get('kw_l1_h', 54.6):.1f} (p = {hm.get('kw_l1_p', 2.1e-6):.1e}); 27 L1s"

    headers = [
        (0.15, "Stage"),
        (2.35, "Dataset & Scale"),
        (5.70, "Observed / Target Metric"),
        (11.10, "Status"),
    ]
    for hx, htxt in headers:
        ax.text(
            hx,
            4.35,
            htxt,
            ha="center" if hx > 10 else "left",
            fontsize=12.5,
            fontweight="bold",
            color=INK,
            va="center",
        )
    ax.plot([0.10, 12.10], [4.05, 4.05], color=INK, lw=1.5)

    rows = [
        (
            "Hasini Baseline",
            "GMU · 331 spk · 4 ASR",
            "Native +2.9 to +10.1 pts (all p < 0.0001)",
            "Done",
            True,
        ),
        ("RQ1  L1 & Joshi", "GMU · 331 spk · Joshi 0-5", gmu_note, "Done", True),
        (
            "RQ2  Calibration",
            "GMU + Svarah · 4 TTS × 5 ASR",
            "Paired human-to-synthetic slope & calibration",
            "Pending GPU",
            False,
        ),
        (
            "RQ3  Actions",
            "32 tasks (4 domains) × L1s",
            "Domain task failure & amplification ratio",
            "Pending GPU",
            False,
        ),
    ]

    y = 3.42
    for idx, (stage, data_str, metric, status, is_done) in enumerate(rows):
        if idx % 2 == 1:
            ax.add_patch(
                plt.Rectangle(
                    (0.10, y - 0.44),
                    12.00,
                    0.88,
                    facecolor=TINT_GRAY,
                    edgecolor="none",
                    zorder=0,
                )
            )
        ax.text(
            0.15,
            y,
            stage,
            fontsize=12.6,
            fontweight="bold",
            color=BLUE if is_done else INK,
            va="center",
        )
        ax.text(2.35, y, data_str, fontsize=11.8, color=INK, va="center")
        ax.text(
            5.70, y, metric, fontsize=11.4, color=INK if is_done else MUTED, va="center"
        )

        if is_done:
            _pill(ax, 10.45, y - 0.19, 1.30, 0.38, BLUE_PILL, BLUE, lw=1.1, radius=0.08)
            ax.text(
                11.10,
                y,
                status,
                ha="center",
                va="center",
                fontsize=11.2,
                fontweight="bold",
                color=BLUE,
                zorder=3,
            )
        else:
            _pill(ax, 10.32, y - 0.19, 1.56, 0.38, "white", RULE, lw=1.1, radius=0.08)
            ax.text(
                11.10,
                y,
                status,
                ha="center",
                va="center",
                fontsize=10.8,
                color=MUTED,
                zorder=3,
            )
        y -= 0.92

    ax.plot([0.10, 12.10], [0.22, 0.22], color=INK, lw=1.5)
    return save_both_atomic(fig, out_stem)
