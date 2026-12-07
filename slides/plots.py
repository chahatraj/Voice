"""Clean, minimal, high-readability figures for the Voice research deck.

Visual grammar (modeled on darpa/slides/sauce_architecture & appx_paradigm_empirical):
  - Pure white canvas; restrained 4-color discipline:
      * INK (#1f2937) and MUTED (#64748b) for structure and baselines
      * BLUE (#1d4ed8) for primary highlights / native reference
      * TEAL (#0f766e) for proposed-paradigm curves in 2-panel figures
      * RED (#b91c1c) ONLY for real errors / severe failures
  - Zero rainbow pastel box soup, zero tiny sub-captions, zero overflowing pills.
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

    fig.savefig(tmp_pdf, format="pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(tmp_png, format="png", dpi=600, bbox_inches="tight", facecolor="white")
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
    lw: float = 1.6,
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


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(RULE)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(colors=INK, length=4)
    ax.grid(axis="y", color=RULE_LIGHT, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


# ===========================================================================
# PART 1: WORK DONE BY HASINI SO FAR (Slides 2 - 5)
# ===========================================================================


def draw_hasini_rqs(out_stem: Path) -> tuple[Path, Path]:
    """Slide 2: Hasini's 3 starting research questions (clean, big type, pure white)."""
    plot_font.setup(size=13.0)
    fig, ax = plt.subplots(figsize=(12.0, 4.7))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    items = [
        (
            3.55,
            "Q1",
            "Do ASR systems show accuracy gaps across Asian accents?",
            "Compare native English vs. 7 South and Southeast Asian country groups across 4 systems.",
        ),
        (
            2.00,
            "Q2",
            "Does a language's resource tier predict transcription accuracy?",
            "Test Joshi et al. (2020) high-resource (Classes 3-5) vs. low-resource (Classes 0-2) groups.",
        ),
        (
            0.45,
            "Q3",
            "Which specific words and sounds drive transcription errors?",
            "Check ending consonant clusters, 'th' sounds, and 's' + consonant starts at the word level.",
        ),
    ]

    for idx, (y, tag, headline, sub) in enumerate(items):
        _pill(ax, 0.35, y + 0.16, 0.85, 0.52, BLUE, BLUE, lw=0.5, radius=0.09)
        ax.text(
            0.775,
            y + 0.42,
            tag,
            ha="center",
            va="center",
            fontsize=14.0,
            fontweight="bold",
            color="white",
        )
        ax.text(
            1.60,
            y + 0.66,
            headline,
            ha="left",
            va="top",
            fontsize=15.5,
            fontweight="bold",
            color=INK,
        )
        ax.text(
            1.60,
            y + 0.16,
            sub,
            ha="left",
            va="top",
            fontsize=12.5,
            color=MUTED,
        )
        if idx < len(items) - 1:
            ax.plot([0.35, 11.65], [y - 0.34, y - 0.34], color=RULE_LIGHT, lw=1.0)

    return save_both_atomic(fig, out_stem)


def draw_hasini_setup(out_stem: Path) -> tuple[Path, Path]:
    """Slide 3: Clean visual flow of Hasini's paired GMU experimental setup."""
    plot_font.setup(size=12.5)
    fig, ax = plt.subplots(figsize=(12.2, 4.5))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    cards = [
        (
            0.20,
            2.65,
            "1. Speakers",
            "331 GMU Speakers",
            "90 Native (US, UK, AU)\n241 Non-native\n7 Asian countries",
            False,
        ),
        (
            3.25,
            2.65,
            "2. Shared Passage",
            "69 Spoken Words",
            '"Please call Stella..."\n22,839 total words\nSame text for everyone',
            False,
        ),
        (
            6.30,
            2.65,
            "3. Paired ASR",
            "4 Speech Systems",
            "Wispr  ·  Apple\nMeta  ·  Vosk (offline)\n16 kHz mono audio",
            True,
        ),
        (
            9.35,
            2.65,
            "4. Evaluation",
            "Accuracy & Errors",
            "Word Accuracy (1 - WER)\nMissed words per speaker\nMann-Whitney & GEE",
            False,
        ),
    ]

    for x, w, top_label, big_head, body, accent in cards:
        fc = BLUE_TINT if accent else "white"
        ec = BLUE if accent else RULE
        hc = BLUE if accent else INK
        ax.text(
            x + w / 2,
            4.22,
            top_label,
            ha="center",
            va="top",
            fontsize=12.5,
            fontweight="bold",
            color=hc,
        )
        _pill(ax, x, 0.70, w, 3.05, fc, ec, lw=1.5 if accent else 1.2, radius=0.14)
        ax.text(
            x + w / 2,
            3.25,
            big_head,
            ha="center",
            va="center",
            fontsize=14.0,
            fontweight="bold",
            color=hc,
        )
        ax.plot([x + 0.30, x + w - 0.30], [2.82, 2.82], color=RULE_LIGHT, lw=1.0)
        ax.text(
            x + w / 2,
            1.75,
            body,
            ha="center",
            va="center",
            fontsize=12.0,
            color=INK,
            linespacing=1.65,
        )

    for x0, x1 in [(2.93, 3.18), (5.98, 6.23), (9.03, 9.28)]:
        _arrow(ax, x0, 2.22, x1, 2.22, color=MUTED, lw=1.8)

    return save_both_atomic(fig, out_stem)


def draw_hasini_results_table_and_plot(out_stem: Path) -> tuple[Path, Path]:
    """Slide 4: Spacious 4-system Results Table (left) + visual spread plot (right)."""
    plot_font.setup(size=11.5)
    fig = plt.figure(figsize=(12.4, 5.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.48, 1.0], wspace=0.16)

    # --- Left: Clean Results Table (no tiny sub-captions!) ---
    ax_t = fig.add_subplot(gs[0, 0])
    ax_t.set_xlim(0, 7.6)
    ax_t.set_ylim(0, 5.1)
    ax_t.axis("off")

    ax_t.text(
        0.10,
        4.78,
        "Q1 Answer: Yes, native leads on all 4 systems  (Mean Accuracy %)",
        fontsize=11.8,
        fontweight="bold",
        color=BLUE,
    )

    col_x = [2.45, 3.65, 4.85, 6.05, 7.15]
    headers = ["n", "Wispr", "Apple", "Meta", "Vosk"]
    ax_t.text(
        0.10,
        4.30,
        "Speaker Group",
        fontsize=11.5,
        fontweight="bold",
        color=INK,
        va="center",
    )
    for cx, h in zip(col_x, headers):
        ax_t.text(
            cx,
            4.30,
            h,
            ha="center",
            fontsize=11.5,
            fontweight="bold",
            color=INK,
            va="center",
        )
    ax_t.plot([0.08, 7.55], [4.02, 4.02], color=INK, lw=1.4)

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

    y = 3.72
    step = 0.45
    for idx, (grp, n_spk, wispr, apple, meta, vosk) in enumerate(rows):
        vals = [wispr, apple, meta, vosk]
        best_i = int(np.argmax(vals))
        is_low_group = grp in {"Thailand", "Cambodia"}

        ax_t.text(
            0.10,
            y,
            grp,
            fontsize=11.8,
            fontweight="bold" if idx == 0 else "normal",
            color=INK,
            va="center",
        )
        ax_t.text(
            col_x[0],
            y,
            f"{n_spk}",
            ha="center",
            fontsize=11.2,
            color=MUTED,
            va="center",
        )

        for ci, val in enumerate(vals):
            cx = col_x[ci + 1]
            if ci == best_i:
                _pill(
                    ax_t,
                    cx - 0.44,
                    y - 0.145,
                    0.88,
                    0.29,
                    BLUE_PILL,
                    BLUE,
                    lw=1.1,
                    radius=0.07,
                )
                ax_t.text(
                    cx,
                    y,
                    f"{val:.1f}",
                    ha="center",
                    va="center",
                    fontsize=11.4,
                    fontweight="bold",
                    color=BLUE,
                    zorder=3,
                )
            elif is_low_group and val < 86.0 and ci < 3:
                ax_t.text(
                    cx,
                    y,
                    f"{val:.1f}",
                    ha="center",
                    va="center",
                    fontsize=11.4,
                    fontweight="bold",
                    color=RED,
                )
            elif val < 60.0:
                ax_t.text(
                    cx,
                    y,
                    f"{val:.1f}",
                    ha="center",
                    va="center",
                    fontsize=11.4,
                    fontweight="bold",
                    color=RED,
                )
            else:
                ax_t.text(
                    cx,
                    y,
                    f"{val:.1f}",
                    ha="center",
                    va="center",
                    fontsize=11.2,
                    color=INK,
                )

        if idx == 0:
            ax_t.plot([0.08, 7.55], [y - 0.225, y - 0.225], color=MUTED, lw=0.9)
        elif idx < len(rows) - 1:
            ax_t.plot([0.08, 7.55], [y - 0.225, y - 0.225], color=RULE_LIGHT, lw=0.7)
        y -= step

    ax_t.plot([0.08, 7.55], [0.35, 0.35], color=INK, lw=1.4)
    ax_t.text(
        0.10,
        0.06,
        "Blue pill = best system per group  ·  All native gaps p < 0.0001",
        fontsize=10.2,
        color=MUTED,
        va="bottom",
    )

    # --- Right: Clean Spread Plot (Native vs Non-native range per system) ---
    ax_p = fig.add_subplot(gs[0, 1])
    _clean_axes(ax_p)
    ax_p.grid(axis="y", visible=False)
    ax_p.grid(axis="x", color=RULE_LIGHT, linewidth=0.7, alpha=0.8)

    systems = ["Wispr", "Apple", "Meta", "Vosk"]
    native_vals = [98.3, 96.7, 92.4, 83.4]
    non_native_lists = [
        [94.4, 96.7, 94.5, 89.5, 92.2, 89.7, 82.8],
        [95.4, 94.6, 91.2, 89.1, 86.6, 85.8, 85.5],
        [91.1, 90.4, 87.7, 80.7, 83.5, 74.5, 81.9],
        [78.8, 76.2, 77.2, 62.3, 65.4, 57.3, 68.0],
    ]
    worst_labels = ["Cambodia", "Cambodia", "Thailand", "Thailand"]

    y_pos = np.arange(len(systems))
    for i, (nv, nn_vals, wlab) in enumerate(
        zip(native_vals, non_native_lists, worst_labels)
    ):
        lo, hi = min(nn_vals), max(nn_vals)
        ax_p.plot([lo, nv], [i, i], color=RULE, lw=2.2, zorder=2)
        ax_p.scatter(
            nn_vals, [i] * len(nn_vals), s=48, color=MUTED, alpha=0.65, zorder=3
        )
        ax_p.scatter([lo], [i], s=72, color=RED, zorder=4)
        ax_p.scatter([nv], [i], s=92, marker="D", color=BLUE, zorder=5)
        ax_p.text(
            lo,
            i + 0.27,
            f"{wlab} {lo:.1f}%",
            ha="center",
            va="top",
            fontsize=9.8,
            color=RED,
        )
        ax_p.text(
            nv,
            i - 0.22,
            f"{nv:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10.2,
            fontweight="bold",
            color=BLUE,
        )

    # Legend dots (upper left sits in clean open space)
    ax_p.scatter([], [], s=75, marker="D", color=BLUE, label="Native mean (n=90)")
    ax_p.scatter([], [], s=50, color=MUTED, label="Non-native countries")
    ax_p.scatter([], [], s=65, color=RED, label="Lowest country")
    ax_p.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor=RULE_LIGHT,
        fontsize=9.8,
    )

    ax_p.set_yticks(y_pos)
    ax_p.set_yticklabels(systems, fontsize=12.0, fontweight="bold")
    ax_p.invert_yaxis()
    ax_p.set_xlim(50, 104)
    ax_p.set_ylim(3.65, -0.55)
    ax_p.set_xlabel("Mean Word Accuracy (%)", fontsize=11.5)
    ax_p.set_title(
        "Native vs. Non-Native Spread",
        fontsize=12.5,
        fontweight="bold",
        color=INK,
        pad=10,
    )

    return save_both_atomic(fig, out_stem)


def draw_hasini_q2_joshi(out_stem: Path) -> tuple[Path, Path]:
    """Slide 5: Clear visual answer to Hasini's Q2 (Joshi resource tier vs. Thai outlier)."""
    plot_font.setup(size=11.5)
    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(12.4, 4.8), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    fig.subplots_adjust(wspace=0.26)

    # --- Left panel: High vs. Low Resource Medians across 4 systems (Hasini Table 1.3) ---
    _clean_axes(ax_l)
    ax_l.grid(axis="y", visible=False)
    ax_l.grid(axis="x", color=RULE_LIGHT, linewidth=0.7, alpha=0.8)

    systems = ["Wispr", "Apple", "Meta", "Vosk"]
    high_med = np.array([97.1, 95.7, 89.9, 75.4])
    low_med = np.array([97.1, 94.2, 89.9, 75.4])
    y = np.arange(len(systems))
    bar_h = 0.32

    ax_l.barh(
        y - bar_h / 2,
        high_med,
        height=bar_h,
        color=BLUE,
        label="High-resource (Joshi 3-5, n=117)",
        zorder=3,
    )
    ax_l.barh(
        y + bar_h / 2,
        low_med,
        height=bar_h,
        color=MUTED,
        alpha=0.75,
        label="Low-resource (Joshi 0-2, n=120)",
        zorder=3,
    )

    for yi, hv, lv in zip(y, high_med, low_med):
        ax_l.text(
            hv + 0.9,
            yi - bar_h / 2,
            f"{hv:.1f}%",
            va="center",
            fontsize=10.2,
            fontweight="bold",
            color=BLUE,
        )
        ax_l.text(
            lv + 0.9,
            yi + bar_h / 2,
            f"{lv:.1f}%",
            va="center",
            fontsize=10.2,
            color=INK,
        )

    ax_l.set_yticks(y)
    ax_l.set_yticklabels(systems, fontsize=12.0, fontweight="bold")
    ax_l.invert_yaxis()
    ax_l.set_xlim(60, 108)
    ax_l.set_ylim(4.65, -0.55)
    ax_l.set_xlabel("Median Word Accuracy (%)", fontsize=11.2)
    ax_l.set_title(
        "A. High vs. Low Resource (All n.s.)",
        fontsize=12.5,
        fontweight="bold",
        color=INK,
        pad=10,
        loc="left",
    )
    ax_l.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor=RULE_LIGHT,
        fontsize=9.8,
    )

    # --- Right panel: Pooled GEE gap with vs. without Thai (Hasini Section 3.3) ---
    _clean_axes(ax_r)
    ax_r.grid(axis="y", visible=False)
    ax_r.grid(axis="x", color=RULE_LIGHT, linewidth=0.7, alpha=0.8)

    conds = [
        "All 26 L1s\n(main test)",
        "Excluding Thai\n(exploratory)",
        "Thai coded\nlow-resource",
    ]
    gaps = np.array([-1.4, -3.9, -5.3])
    err_lo = np.array([2.6, 2.4, 2.2])  # 95% CIs from Hasini Section 3.3
    err_hi = np.array([2.6, 2.4, 2.2])
    cols = [MUTED, BLUE, RED]
    p_labs = [
        "-1.4 pts  (p = 0.28, n.s.)",
        "-3.9 pts  (p = 0.001)",
        "-5.3 pts  (p < 0.0001)",
    ]

    yr = np.arange(len(conds))
    ax_r.axvline(0.0, color=INK, linestyle="--", lw=1.2)
    ax_r.errorbar(
        gaps,
        yr,
        xerr=[err_lo, err_hi],
        fmt="none",
        ecolor=INK,
        elinewidth=1.7,
        capsize=4.5,
        zorder=3,
    )
    ax_r.scatter(gaps, yr, s=110, c=cols, edgecolors=INK, linewidths=0.8, zorder=4)

    for yi, g, plab, col in zip(yr, gaps, p_labs, cols):
        tx = g - 1.1 if yi == 0 else g
        ax_r.text(
            tx,
            yi - 0.30,
            plab,
            ha="center",
            va="bottom",
            fontsize=10.6,
            fontweight="bold" if col != MUTED else "normal",
            color=col if col != MUTED else INK,
        )

    ax_r.text(
        0.04,
        0.06,
        "Why no overall gap?\nThai is high-resource (Class 3)\nyet scored near the bottom.",
        transform=ax_r.transAxes,
        fontsize=10.2,
        color=RED,
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": RED_TINT,
            "edgecolor": RED,
            "linewidth": 0.9,
        },
    )

    ax_r.set_yticks(yr)
    ax_r.set_yticklabels(conds, fontsize=11.0, fontweight="bold")
    ax_r.invert_yaxis()
    ax_r.set_xlim(-8.8, 2.2)
    ax_r.set_ylim(2.75, -0.65)
    ax_r.set_xlabel("Pooled Low vs. High-Resource Gap (pts, 95% CI)", fontsize=11.0)
    ax_r.set_title(
        "B. Why? High-Resource Thai Outlier",
        fontsize=12.5,
        fontweight="bold",
        color=RED,
        pad=10,
        loc="left",
    )

    return save_both_atomic(fig, out_stem)


def draw_hasini_error_examples(out_stem: Path) -> tuple[Path, Path]:
    """Slide 5: Real missed-word passage example (top, centered full width) + clean odds-ratio plot (bottom)."""
    plot_font.setup(size=12.0)
    fig = plt.figure(figsize=(12.2, 5.0))

    # --- Top: Real GMU example (khmer7, 73.9% accuracy on Apple), centered full width ---
    ax_ex = fig.add_axes([0.02, 0.56, 0.96, 0.42])
    ax_ex.set_xlim(0, 12.2)
    ax_ex.set_ylim(0, 2.35)
    ax_ex.axis("off")

    ax_ex.text(
        0.10,
        2.18,
        "Real example (GMU speaker khmer7, 73.9% accuracy): missed words in red",
        fontsize=12.4,
        fontweight="bold",
        color=INK,
    )
    _pill(ax_ex, 0.10, 0.58, 12.00, 1.38, TINT_GRAY, RULE, lw=1.1, radius=0.10)

    # Render exact words cleanly with inline red highlights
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

    def _draw_token_line(y_line: float, tokens: list[tuple[str, bool]]) -> None:
        x_cur = 0.45
        for text, is_err in tokens:
            if is_err:
                est_w = 0.108 * len(text) + 0.18
                _pill(
                    ax_ex,
                    x_cur - 0.04,
                    y_line - 0.16,
                    est_w,
                    0.34,
                    RED_TINT,
                    RED,
                    lw=1.0,
                    radius=0.06,
                    zorder=3,
                )
                ax_ex.text(
                    x_cur + est_w / 2 - 0.04,
                    y_line,
                    text,
                    ha="center",
                    va="center",
                    fontsize=12.4,
                    fontweight="bold",
                    color=RED,
                    zorder=4,
                )
                x_cur += est_w + 0.14
            else:
                ax_ex.text(
                    x_cur,
                    y_line,
                    text,
                    ha="left",
                    va="center",
                    fontsize=12.4,
                    color=INK,
                    zorder=3,
                )
                x_cur += 0.100 * len(text) + 0.15

    _draw_token_line(1.52, line1)
    _draw_token_line(0.96, line2)

    ax_ex.text(
        0.10,
        0.14,
        'Patterns:  ending consonant clusters (spoons, slabs, bags)  ·  "th" sounds (these, things, thick)  ·  8/19 Nepali missed "she can" (0/90 native)',
        fontsize=11.0,
        color=MUTED,
    )

    # --- Bottom: Real GEE Odds-Ratio Plot ---
    ax_or = fig.add_axes([0.33, 0.11, 0.64, 0.38])
    _clean_axes(ax_or)
    ax_or.grid(axis="y", visible=False)
    ax_or.grid(axis="x", color=RULE_LIGHT, linewidth=0.7, alpha=0.8)

    labels = [
        '"th" words (Thai & Khmer vs. other L1s)',
        "Ending clusters (Non-native vs. Native)",
        '"s" + consonant start (Non-native vs. Native)',
    ]
    ors = np.array([2.08, 2.01, 0.93])
    lo = np.array([1.53, 1.30, 0.80])
    hi = np.array([2.82, 3.12, 1.08])
    notes = ["2.08x  (p < 0.0001)", "2.01x  (p = 0.005)", "0.93x  (not significant)"]
    colors = [RED, BLUE, MUTED]

    y = np.arange(len(labels))
    ax_or.axvline(1.0, color=MUTED, linestyle="--", linewidth=1.3)
    ax_or.errorbar(
        ors,
        y,
        xerr=[ors - lo, hi - ors],
        fmt="none",
        ecolor=INK,
        elinewidth=1.7,
        capsize=4.5,
        zorder=3,
    )
    ax_or.scatter(ors, y, s=105, c=colors, edgecolors=INK, linewidths=0.8, zorder=4)

    for yi, h_val, ntxt, col in zip(y, hi, notes, colors):
        ax_or.text(
            h_val + 0.08,
            yi,
            ntxt,
            va="center",
            fontsize=11.8,
            fontweight="bold" if col != MUTED else "normal",
            color=col if col != MUTED else MUTED,
        )

    ax_or.set_yticks(y)
    ax_or.set_yticklabels(labels, fontsize=11.8)
    ax_or.invert_yaxis()
    ax_or.set_xlim(0.65, 3.95)
    ax_or.set_ylim(2.55, -0.55)
    ax_or.set_xlabel(
        "Excess Word-Error Odds Ratio (95% CI; dashed line = no difference)",
        fontsize=11.5,
    )

    return save_both_atomic(fig, out_stem)


# ===========================================================================
# PART 2: BIGGER IDEA, ACTION FRAMEWORK, DATASETS & MODELS (Slides 6 - 9)
# ===========================================================================


def draw_bigger_idea_pipeline(out_stem: Path) -> tuple[Path, Path]:
    """Slide 6: Clean 5-step clinical example showing controlled speech -> broken action."""
    plot_font.setup(size=12.0)
    fig, ax = plt.subplots(figsize=(12.2, 4.5))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.5)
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
            4.25,
            head,
            ha="center",
            va="top",
            fontsize=12.0,
            fontweight="bold",
            color=hc,
        )
        _pill(
            ax, x, 1.05, w, 2.75, fc, ec, lw=1.5 if fc != "white" else 1.2, radius=0.12
        )
        ax.text(
            x + w / 2,
            2.42,
            body,
            ha="center",
            va="center",
            fontsize=12.0,
            fontweight="bold" if hc in {BLUE, RED} else "normal",
            color=RED if hc == RED else INK,
            linespacing=1.42,
        )
        ax.text(
            x + w / 2, 0.68, foot, ha="center", va="top", fontsize=10.5, color=MUTED
        )

    for x0, x1 in [(2.28, 2.52), (4.73, 4.97), (7.28, 7.52), (9.73, 9.97)]:
        _arrow(ax, x0, 2.42, x1, 2.42)

    return save_both_atomic(fig, out_stem)


def draw_action_framework(out_stem: Path) -> tuple[Path, Path]:
    """Slide 7: Clean minimal 2x2 white grid of 4 action domains (32 tasks total)."""
    plot_font.setup(size=12.5)
    fig, ax = plt.subplots(figsize=(12.2, 4.9))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.9)
    ax.axis("off")

    # Clean crosshair dividers only (zero rainbow boxes!)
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
        ax.text(x, y, title, fontsize=14.2, fontweight="bold", color=col, va="top")
        ax.text(x, y - 0.36, sub, fontsize=11.0, color=MUTED, va="top")
        ax.text(
            x, y - 0.84, f"•  {ex1}", fontsize=11.5, style="italic", color=INK, va="top"
        )
        ax.text(
            x, y - 1.24, f"•  {ex2}", fontsize=11.5, style="italic", color=INK, va="top"
        )

    # Bottom concise design bar
    ax.plot([0.25, 11.95], [0.68, 0.68], color=RULE_LIGHT, lw=1.0)
    ax.text(
        6.10,
        0.30,
        'Every domain tests 4 sound conditions (2 tasks each):   Control   ·   Ending clusters   ·   "th" sounds   ·   Minimal pairs',
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=INK,
    )

    return save_both_atomic(fig, out_stem)


def draw_datasets_and_stats(gmu_json: Path | None, out_stem: Path) -> tuple[Path, Path]:
    """Slide 8: Visual Joshi-tier speaker breakdown (left) + clean corpora table (right)."""
    plot_font.setup(size=11.5)
    fig = plt.figure(figsize=(12.4, 4.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.05], wspace=0.22)

    # Compute exact Joshi-tier counts from real GMU summary.json
    tier_counts = {5: 94, 4: 33, 3: 83, 2: 23, 1: 81, 0: 15}
    if gmu_json and gmu_json.is_file():
        data = json.loads(gmu_json.read_text(encoding="utf-8"))
        tier_counts = {k: 0 for k in [5, 4, 3, 2, 1, 0]}
        for row in data.get("l1_summary", []):
            jc = int(row.get("joshi_class", -1))
            if jc in tier_counts:
                tier_counts[jc] += int(row["n"])

    # --- Left: Clean horizontal bar chart of GMU speakers by Joshi Class ---
    ax_b = fig.add_subplot(gs[0, 0])
    _clean_axes(ax_b)
    ax_b.grid(axis="y", visible=False)
    ax_b.grid(axis="x", color=RULE_LIGHT, linewidth=0.7, alpha=0.8)

    tiers = [
        (5, "Class 5  (English)", BLUE),
        (4, "Class 4  (Hindi)", "#60a5fa"),
        (3, "Class 3  (Urdu, Thai, Bengali, Tamil)", "#60a5fa"),
        (2, "Class 2  (Punjabi, Marathi)", MUTED),
        (1, "Class 1  (Nepali, Gujarati, Khmer...)", MUTED),
        (0, "Class 0  (Sinhala, Sylheti...)", RED),
    ]
    y_pos = np.arange(len(tiers))
    counts = [tier_counts[t[0]] for t in tiers]
    colors = [t[2] for t in tiers]
    labels = [t[1] for t in tiers]

    bars = ax_b.barh(
        y_pos, counts, height=0.58, color=colors, edgecolor="none", zorder=3
    )
    for bar, cnt in zip(bars, counts):
        ax_b.text(
            cnt + 2.0,
            bar.get_y() + bar.get_height() / 2,
            f"n = {cnt}",
            va="center",
            fontsize=11.0,
            fontweight="bold",
            color=INK,
        )

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(labels, fontsize=10.8)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 118)
    ax_b.set_xlabel(
        "Speakers in GMU Archive (n = 329 classified; 2 other)", fontsize=10.8
    )
    ax_b.set_title(
        "GMU Speakers by Joshi Resource Tier",
        fontsize=12.5,
        fontweight="bold",
        color=INK,
        pad=10,
    )

    # --- Right: Clean Corpora & Task Benchmark Summary ---
    ax_r = fig.add_subplot(gs[0, 1])
    ax_r.set_xlim(0, 6.2)
    ax_r.set_ylim(0, 4.9)
    ax_r.axis("off")

    ax_r.text(
        0.05, 4.65, "Datasets & Task Suite", fontsize=13.0, fontweight="bold", color=INK
    )
    ax_r.plot([0.05, 6.10], [4.32, 4.32], color=INK, lw=1.3)

    items = [
        (
            "GMU Speech Accent Archive",
            "331 speakers · 27 L1s · 22,839 words",
            "Voice anchors + shared human baseline (Joshi 0-5)",
        ),
        (
            "AI4Bharat Svarah",
            "19 Indian L1 accents · ~9.6 hours",
            "Diverse held-out sentences for calibration (Joshi 1-4)",
        ),
        (
            "IWSLT Radio Speech",
            "Low-resource speech expansion",
            "Adds speakers for small Joshi 0-1 groups",
        ),
        (
            "Action Benchmark (Ours)",
            "32 tasks · 4 domains × 8 tasks",
            "Clinical, Legal, Financial, and Daily Life commands",
        ),
    ]

    y = 3.92
    for idx, (name, stat, role) in enumerate(items):
        ax_r.text(
            0.05,
            y,
            name,
            fontsize=12.2,
            fontweight="bold",
            color=BLUE if idx == 3 else INK,
            va="top",
        )
        ax_r.text(
            0.05, y - 0.34, stat, fontsize=11.2, fontweight="bold", color=INK, va="top"
        )
        ax_r.text(0.05, y - 0.64, role, fontsize=10.4, color=MUTED, va="top")
        if idx < len(items) - 1:
            ax_r.plot([0.05, 6.10], [y - 0.96, y - 0.96], color=RULE_LIGHT, lw=0.8)
        y -= 1.06

    return save_both_atomic(fig, out_stem)


def draw_models_stack(out_stem: Path) -> tuple[Path, Path]:
    """Slide 9: Clean 4-column typographic model lineup (pure white, big text)."""
    plot_font.setup(size=12.5)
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
            fontsize=13.2,
            fontweight="bold",
            color=BLUE if idx in {0, 2} else INK,
            va="top",
        )
        ax.text(x, 3.74, sub, fontsize=11.0, color=MUTED, va="top")

        y = 3.12
        for m in models:
            ax.text(x, y, f"•  {m}", fontsize=12.0, color=INK, va="top")
            y -= 0.54

        if idx < len(cols) - 1:
            ax.plot([x + 2.88, x + 2.88], [0.45, 4.32], color=RULE_LIGHT, lw=1.0)

    return save_both_atomic(fig, out_stem)


# ===========================================================================
# PART 3: PROPOSED RQs, HYPOTHESES, PARADIGM FIGURES & RESULTS (Slides 10 - 14)
# ===========================================================================


def draw_proposed_rqs(out_stem: Path) -> tuple[Path, Path]:
    """Slide 10: Proposed 3 RQs + crisp 1-line hypothesis for each."""
    plot_font.setup(size=12.5)
    fig, ax = plt.subplots(figsize=(12.2, 4.8))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    rqs = [
        (
            3.62,
            "RQ 1",
            "Do first-language sound gaps beat country & Joshi tier?",
            "Hypothesis: Missing L1 sounds pull even higher-resource languages (e.g., Thai) far below their Joshi tier.",
        ),
        (
            2.04,
            "RQ 2",
            "Do open voice cloners soften accents, and can we calibrate them?",
            "Hypothesis: Default cloning flattens real accent gaps (slope < 1); human-paired calibration restores 1:1 fidelity.",
        ),
        (
            0.46,
            "RQ 3",
            "When do modest transcription errors break high-stakes actions?",
            "Hypothesis: Critical slots (doses, clauses, numbers) amplify small ASR gaps into severe non-linear action failures.",
        ),
    ]

    for idx, (y, tag, q, hyp) in enumerate(rqs):
        _pill(ax, 0.30, y + 0.16, 1.00, 0.52, BLUE, BLUE, lw=0.5, radius=0.09)
        ax.text(
            0.80,
            y + 0.42,
            tag,
            ha="center",
            va="center",
            fontsize=13.5,
            fontweight="bold",
            color="white",
        )
        ax.text(
            1.65,
            y + 0.68,
            q,
            ha="left",
            va="top",
            fontsize=14.8,
            fontweight="bold",
            color=INK,
        )
        ax.text(1.65, y + 0.18, hyp, ha="left", va="top", fontsize=12.0, color=MUTED)
        if idx < len(rqs) - 1:
            ax.plot([0.30, 11.90], [y - 0.34, y - 0.34], color=RULE_LIGHT, lw=1.0)

    return save_both_atomic(fig, out_stem)


def draw_rq1_paradigm_and_observed(gmu_json: Path, out_stem: Path) -> tuple[Path, Path]:
    """Slide 12: appx_paradigm_empirical style (A. Expected Pattern vs B. Observed Real GMU L1s)."""
    plot_font.setup(size=11.5)
    data = json.loads(gmu_json.read_text(encoding="utf-8"))

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.4, 4.9), sharey=True)
    fig.subplots_adjust(wspace=0.14)

    xs = np.linspace(0.0, 5.0, 100)
    resource_curve = 89.0 + 7.8 * (1.0 - np.exp(-0.55 * xs))

    # --- Panel A: Expected Pattern ---
    _clean_axes(ax_a)
    ax_a.plot(
        xs,
        resource_curve,
        color=MUTED,
        linestyle="--",
        lw=1.8,
        label="Expected resource trend",
    )
    ax_a.plot(
        xs,
        np.full_like(xs, 96.8),
        color=RULE,
        linestyle=":",
        lw=1.6,
        label="Native English ceiling",
    )

    # Hypothesized drop arrow for missing-sound L1s
    ax_a.scatter([3.0, 1.0], [95.2, 92.3], s=50, color=MUTED, alpha=0.5, zorder=3)
    ax_a.scatter([3.0, 1.0], [86.0, 85.5], s=85, color=RED, zorder=4)
    ax_a.annotate(
        "",
        xy=(3.0, 86.7),
        xytext=(3.0, 94.7),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.5,head_width=0.35",
            "lw": 2.0,
            "color": RED,
        },
    )
    ax_a.annotate(
        "",
        xy=(1.0, 86.2),
        xytext=(1.0, 91.8),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.5,head_width=0.35",
            "lw": 2.0,
            "color": RED,
        },
    )
    ax_a.text(
        3.15,
        90.5,
        "Missing L1 sounds\n('th' + final clusters)\ndrop below tier",
        fontsize=11.0,
        fontweight="bold",
        color=RED,
        va="center",
    )
    ax_a.text(0.20, 97.2, "Native ceiling (~97%)", fontsize=10.5, color=MUTED)

    ax_a.set_title(
        "A. Expected Pattern (RQ1 Hypothesis)",
        fontsize=13.0,
        fontweight="bold",
        color=INK,
        pad=10,
        loc="left",
    )
    ax_a.set_xlabel(
        "Joshi Resource Tier (0 = Left-Behind  to  5 = Winner)", fontsize=11.2
    )
    ax_a.set_ylabel("ASR Word Accuracy (%)", fontsize=11.5)
    ax_a.set_xticks([0, 1, 2, 3, 4, 5])
    ax_a.set_xlim(-0.4, 5.45)
    ax_a.set_ylim(82.5, 99.5)
    ax_a.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor=RULE_LIGHT,
        fontsize=10.0,
    )

    # --- Panel B: Observed Real GMU L1 Data (n >= 7) ---
    _clean_axes(ax_b)
    ax_b.plot(xs, resource_curve, color=RULE, linestyle="--", lw=1.4, zorder=1)

    l1_rows = [r for r in data["l1_summary"] if r["n"] >= 7 and r["joshi_class"] >= 0]

    # Hand-tuned clean direct-label offsets (dx, dy, ha) so zero labels ever collide
    label_offsets = {
        "English": (-0.12, 0.90, "right"),
        "Hindi": (0.05, -0.78, "center"),
        "Tamil": (0.08, 0.72, "left"),
        "Urdu": (0.14, -0.30, "left"),
        "Bengali": (0.14, -0.40, "left"),
        "Thai": (0.14, 0.00, "left"),
        "Marathi": (0.14, 0.45, "left"),
        "Punjabi": (0.14, -0.35, "left"),
        "Malayalam": (-0.14, 0.65, "right"),
        "Kannada": (0.14, 0.15, "left"),
        "Telugu": (0.14, -0.20, "left"),
        "Gujarati": (-0.14, -0.55, "right"),
        "Nepali": (0.14, 0.05, "left"),
        "Khmer": (0.14, -0.10, "left"),
        "Sinhala": (0.14, 0.15, "left"),
    }

    for r in l1_rows:
        name = r["l1_language"]
        jc = float(r["joshi_class"])
        acc = float(r["mean"])
        n = int(r["n"])
        if name == "English":
            col, sz = BLUE, 95
        elif name in {"Thai", "Khmer", "Nepali"}:
            col, sz = RED, 85
        else:
            col, sz = TEAL, 65

        ax_b.scatter(
            [jc], [acc], s=sz, color=col, edgecolors="white", linewidths=0.8, zorder=4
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
            fontsize=10.4 if col != TEAL else 9.6,
            fontweight="bold" if col in {BLUE, RED} else "normal",
            color=col if col in {BLUE, RED} else INK,
        )

    ax_b.text(
        0.04,
        0.05,
        "Observed GMU Apple ASR (n = 331, 27 L1s)\nKW H = 54.6, p = 2.1e-6",
        transform=ax_b.transAxes,
        fontsize=10.2,
        color=INK,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": TINT_GRAY, "edgecolor": RULE},
    )

    ax_b.set_title(
        "B. Observed GMU Results (Real Data)",
        fontsize=13.0,
        fontweight="bold",
        color=TEAL,
        pad=10,
        loc="left",
    )
    ax_b.set_xlabel(
        "Joshi Resource Tier (0 = Left-Behind  to  5 = Winner)", fontsize=11.2
    )
    ax_b.set_xticks([0, 1, 2, 3, 4, 5])
    ax_b.set_xlim(-0.4, 5.45)

    return save_both_atomic(fig, out_stem)


def draw_rq2_expected_pattern(out_stem: Path) -> tuple[Path, Path]:
    """Slide 13: appx_paradigm_empirical style (RQ2 Expected Pattern: Accent Softening vs Calibration)."""
    plot_font.setup(size=11.5)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.4, 4.9), sharey=True)
    fig.subplots_adjust(wspace=0.14)

    # Illustrative accent points anchored on real GMU Apple WERs (100 - mean_acc)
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

    # --- Panel A: Default Voice Cloning (Accent Laundering) ---
    _clean_axes(ax_a)
    ax_a.plot(
        x_line,
        x_line,
        color=MUTED,
        linestyle=":",
        lw=1.7,
        label="1:1 Ideal human fidelity (slope = 1.0)",
    )
    ax_a.plot(
        x_line,
        y_default,
        color=INK,
        linestyle="--",
        lw=2.0,
        label="Default voice cloning (slope < 1)",
    )
    ax_a.fill_between(
        x_line,
        y_default,
        x_line,
        where=(x_line > y_default),
        color=RED_TINT,
        alpha=0.75,
    )

    for name, hx, dy, _, col in accents:
        ax_a.scatter(
            [hx], [dy], s=78, color=col, edgecolors="white", linewidths=0.8, zorder=4
        )
        offset_y = -0.95 if name in {"English", "Urdu", "Thai"} else 0.75
        offset_x = -0.25 if name == "Khmer" else 0.15
        ha = "right" if name == "Khmer" else "left"
        if name in {"English", "Sinhala", "Nepali", "Thai", "Khmer"}:
            ax_a.text(
                hx + offset_x,
                dy + offset_y,
                name,
                fontsize=10.4,
                fontweight="bold" if col == RED else "normal",
                color=col if col != MUTED else INK,
                ha=ha,
            )

    ax_a.text(
        9.8,
        12.6,
        "Hidden real error\n(Accent Softening)",
        fontsize=11.0,
        fontweight="bold",
        color=RED,
        ha="center",
    )
    ax_a.set_title(
        "A. Default Voice Cloning (Expected)",
        fontsize=13.0,
        fontweight="bold",
        color=INK,
        pad=10,
        loc="left",
    )
    ax_a.set_xlabel("Real Human ASR Word Error Rate (%)", fontsize=11.2)
    ax_a.set_ylabel("Synthetic Speech ASR Word Error Rate (%)", fontsize=11.5)
    ax_a.set_xlim(1.5, 16.8)
    ax_a.set_ylim(1.5, 16.8)
    ax_a.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor=RULE_LIGHT,
        fontsize=9.8,
    )

    # --- Panel B: Human-Paired Calibration (APCG) ---
    _clean_axes(ax_b)
    ax_b.plot(
        x_line,
        x_line,
        color=MUTED,
        linestyle=":",
        lw=1.6,
        label="1:1 Ideal human fidelity",
    )
    ax_b.plot(
        x_line, y_default, color=RULE, linestyle="--", lw=1.5, label="Default cloning"
    )
    ax_b.plot(x_line, y_calib, color=TEAL, lw=2.3, label="Calibrated guidance (APCG)")
    ax_b.fill_between(
        x_line,
        y_default,
        y_calib,
        where=(y_calib > y_default),
        color=TEAL_TINT,
        alpha=0.85,
    )

    label_b_pos = {
        "English": (0.15, -1.05, "left"),
        "Sinhala": (-0.45, 0.65, "right"),
        "Nepali": (-0.45, 0.65, "right"),
        "Thai": (0.45, -0.65, "left"),
        "Khmer": (-0.45, 0.70, "right"),
    }
    for name, hx, dy, cy, col in accents:
        ax_b.scatter([hx], [dy], s=42, color=RULE, zorder=3)
        ax_b.scatter(
            [hx],
            [cy],
            s=82,
            color=TEAL if col != BLUE else BLUE,
            edgecolors="white",
            linewidths=0.8,
            zorder=5,
        )
        if cy - dy > 2.2:
            ax_b.annotate(
                "",
                xy=(hx, cy - 0.45),
                xytext=(hx, dy + 0.35),
                arrowprops={
                    "arrowstyle": "-|>,head_length=0.45,head_width=0.30",
                    "lw": 1.6,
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
                fontsize=10.4,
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
        fontsize=10.2,
        fontweight="bold",
        color=MUTED,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": TINT_GRAY, "edgecolor": RULE},
    )
    ax_b.set_title(
        "B. Calibrated Synthesis (Expected)",
        fontsize=13.0,
        fontweight="bold",
        color=TEAL,
        pad=10,
        loc="left",
    )
    ax_b.set_xlabel("Real Human ASR Word Error Rate (%)", fontsize=11.2)
    ax_b.set_xlim(1.5, 16.8)
    ax_b.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor=RULE_LIGHT,
        fontsize=9.8,
    )

    return save_both_atomic(fig, out_stem)


def draw_rq3_expected_pattern(out_stem: Path) -> tuple[Path, Path]:
    """Slide 14: appx_paradigm_empirical style (RQ3 Expected Pattern: Word Errors to Broken Actions)."""
    plot_font.setup(size=11.5)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.4, 4.9), sharey=True)
    fig.subplots_adjust(wspace=0.14)

    wer = np.linspace(0.0, 20.0, 120)
    y_linear = wer
    y_daily = 0.85 * wer
    y_highstakes = np.minimum(78.0, 3.8 * wer * (1.0 + 0.03 * wer))

    # --- Panel A: Everyday / Filler Errors (Robust) ---
    _clean_axes(ax_a)
    ax_a.plot(
        wer,
        y_linear,
        color=MUTED,
        linestyle=":",
        lw=1.6,
        label="1:1 Proportional line (EAR = 1x)",
    )
    ax_a.plot(
        wer, y_daily, color=INK, linestyle="--", lw=2.0, label="Everyday control tasks"
    )

    pts_a = [
        ("Native", 3.0, 2.5, BLUE),
        ("Hindi", 5.0, 4.2, MUTED),
        ("Nepali", 11.5, 9.8, MUTED),
        ("Khmer", 14.5, 12.4, MUTED),
    ]
    for name, x, y, col in pts_a:
        ax_a.scatter(
            [x], [y], s=78, color=col, edgecolors="white", linewidths=0.8, zorder=4
        )
        ax_a.text(
            x + 0.45, y - 2.2, name, fontsize=10.4, color=col if col != MUTED else INK
        )

    ax_a.text(
        10.5,
        36.0,
        "Filler word drops\nrarely break intent",
        fontsize=11.2,
        color=MUTED,
        ha="center",
    )
    ax_a.set_title(
        "A. Everyday Control Tasks (Expected)",
        fontsize=13.0,
        fontweight="bold",
        color=INK,
        pad=10,
        loc="left",
    )
    ax_a.set_xlabel("Speech-to-Text Word Error Rate (%)", fontsize=11.2)
    ax_a.set_ylabel("Downstream Action Failure Rate (%)", fontsize=11.5)
    ax_a.set_xlim(0, 20.5)
    ax_a.set_ylim(0, 75)
    ax_a.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor=RULE_LIGHT,
        fontsize=9.8,
    )

    # --- Panel B: High-Stakes Critical Slots (Clinical, Legal, Financial) ---
    _clean_axes(ax_b)
    ax_b.plot(
        wer,
        y_linear,
        color=MUTED,
        linestyle=":",
        lw=1.6,
        label="1:1 Proportional line (EAR = 1x)",
    )
    ax_b.plot(
        wer,
        y_highstakes,
        color=RED,
        lw=2.3,
        label="Clinical / Legal / Finance slots (EAR > 2x)",
    )
    ax_b.fill_between(wer, y_linear, y_highstakes, color=RED_TINT, alpha=0.80)

    pts_b = [
        ("Native", 3.0, 12.0, BLUE, -0.30, 3.6, "right"),
        ("Hindi", 5.0, 21.0, TEAL, 0.55, 0.0, "left"),
        ("Nepali", 11.5, 52.0, RED, 0.55, 0.0, "left"),
        ("Khmer", 14.5, 65.0, RED, 0.55, 0.0, "left"),
    ]
    for name, x, y, col, dx, dy_txt, ha in pts_b:
        ax_b.scatter([x], [x], s=42, color=RULE, zorder=3)
        ax_b.scatter(
            [x], [y], s=85, color=col, edgecolors="white", linewidths=0.8, zorder=5
        )
        if y - x > 12:
            ax_b.annotate(
                "",
                xy=(x, y - 2.4),
                xytext=(x, x + 1.8),
                arrowprops={
                    "arrowstyle": "-|>,head_length=0.45,head_width=0.30",
                    "lw": 1.6,
                    "color": RED,
                },
                zorder=4,
            )
        ax_b.text(
            x + dx,
            y + dy_txt,
            name,
            fontsize=10.5,
            fontweight="bold",
            color=col,
            ha=ha,
            va="center",
        )

    ax_b.text(
        4.6,
        46.5,
        "1 misheard slot\n('16' -> '60 mg')\n= wrong action",
        fontsize=10.8,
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
        fontsize=10.2,
        fontweight="bold",
        color=MUTED,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": TINT_GRAY, "edgecolor": RULE},
    )
    ax_b.set_title(
        "B. High-Stakes Critical Slots (Expected)",
        fontsize=13.0,
        fontweight="bold",
        color=RED,
        pad=10,
        loc="left",
    )
    ax_b.set_xlabel("Speech-to-Text Word Error Rate (%)", fontsize=11.2)
    ax_b.set_xlim(0, 20.5)
    ax_b.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor=RULE_LIGHT,
        fontsize=9.8,
    )

    return save_both_atomic(fig, out_stem)


def draw_results_summary_tracker(
    gmu_json: Path | None, out_stem: Path
) -> tuple[Path, Path]:
    """Slide 14: Clean, spacious Results Summary & Live Experiment Tracker."""
    plot_font.setup(size=12.0)
    fig, ax = plt.subplots(figsize=(12.2, 4.7))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    gmu_note = "KW H = 54.6 (p = 2.1e-6); Thai -10.9 pts, Khmer -11.2 pts"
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
            fontsize=12.2,
            fontweight="bold",
            color=INK,
            va="center",
        )
    ax.plot([0.10, 12.10], [4.05, 4.05], color=INK, lw=1.4)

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
        ax.text(
            0.15,
            y,
            stage,
            fontsize=12.4,
            fontweight="bold",
            color=BLUE if is_done else INK,
            va="center",
        )
        ax.text(2.35, y, data_str, fontsize=11.6, color=INK, va="center")
        ax.text(
            5.70, y, metric, fontsize=11.2, color=INK if is_done else MUTED, va="center"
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
            _pill(ax, 10.32, y - 0.19, 1.56, 0.38, TINT_GRAY, RULE, lw=1.1, radius=0.08)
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

        if idx < len(rows) - 1:
            ax.plot([0.10, 12.10], [y - 0.46, y - 0.46], color=RULE_LIGHT, lw=0.9)
        y -= 0.92

    ax.plot([0.10, 12.10], [0.22, 0.22], color=INK, lw=1.4)
    return save_both_atomic(fig, out_stem)
