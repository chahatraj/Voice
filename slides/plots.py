"""Clean, restrained, sauce_architecture-inspired figures and DARPA Model Cards.

Design discipline:
  - Pure white canvas; restrained palette: dark ink (#1f2937), muted slate (#64748b),
    one primary accent blue (#1d4ed8 / #eff6ff), and red (#b91c1c) ONLY for failures.
  - Large, readable type (11.5–15 pt) and generous whitespace; never tiny text inside
    rainbow boxes.
  - Atomic PNG/PDF writes (`tmp` -> `os.replace`) so Sidenote never reads a partial file.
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
BLUE_MID = "#3b82f6"
BLUE_TINT = "#f3f7ff"
BLUE_PILL = "#dbeafe"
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
    ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, color: str = MUTED
) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.55,head_width=0.35",
            "lw": 1.6,
            "color": color,
        },
    )


# ---------------------------------------------------------------------------
# SECTION 1: WORK DONE BY HASINI SO FAR
# ---------------------------------------------------------------------------


def draw_hasini_model_card(out_stem: Path) -> tuple[Path, Path]:
    """Slide 2: Clean DARPA-style Model Card of Hasini's 4-system GMU study."""
    plot_font.setup(size=12.0)
    fig, ax = plt.subplots(figsize=(12.0, 5.2))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # Subtle column bands (2 bands only: Commercial vs Offline Open)
    ax.add_patch(
        plt.Rectangle(
            (5.35, 0.35), 4.50, 4.70, facecolor=BLUE_TINT, edgecolor="none", zorder=0
        )
    )
    ax.add_patch(
        plt.Rectangle(
            (10.00, 0.35), 1.80, 4.70, facecolor=TINT_GRAY, edgecolor="none", zorder=0
        )
    )

    ax.text(
        7.60,
        4.86,
        "Commercial ASR",
        ha="center",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color=BLUE,
    )
    ax.text(
        10.90,
        4.86,
        "Offline Open",
        ha="center",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color=INK,
    )
    ax.plot([5.45, 9.75], [4.66, 4.66], color=RULE, lw=0.9)
    ax.plot([10.10, 11.70], [4.66, 4.66], color=RULE, lw=0.9)

    ax.text(
        0.20,
        4.44,
        "Speaker Group",
        fontsize=11.5,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax.text(
        0.20,
        4.18,
        "GMU 'Please call Stella' (69 words each)",
        fontsize=9.8,
        color=MUTED,
        va="center",
    )
    ax.text(
        4.25,
        4.34,
        "Speakers",
        ha="center",
        fontsize=11.0,
        fontweight="bold",
        color=INK,
        va="center",
    )

    col_x = [6.10, 7.60, 9.10, 10.90]
    for cx, name in zip(col_x, ["Wispr", "Apple", "Meta", "Vosk"]):
        ax.text(
            cx,
            4.34,
            name,
            ha="center",
            fontsize=11.5,
            fontweight="bold",
            color=INK,
            va="center",
        )

    ax.plot([0.15, 11.85], [3.98, 3.98], color=INK, lw=1.4)

    rows = [
        ("Native English", "US / UK / Australia", 90, 98.3, 96.7, 92.4, 83.4),
        ("Pakistan", "Urdu, Punjabi, Pashto, Sindhi...", 33, 94.4, 95.4, 91.1, 78.8),
        ("India", "Hindi, Telugu, Gujarati, Tamil...", 127, 96.7, 94.6, 90.4, 76.2),
        ("Sri Lanka", "Sinhala, Tamil", 12, 94.5, 91.2, 87.7, 77.2),
        ("Bangladesh", "Bengali, Sylheti, Chittagonian", 19, 89.5, 89.1, 80.7, 62.3),
        ("Nepal", "Nepali, Newar", 19, 92.2, 86.6, 83.5, 65.4),
        ("Thailand", "Thai (Joshi 3)", 23, 89.7, 85.8, 74.5, 57.3),
        ("Cambodia", "Khmer (Joshi 1)", 8, 82.8, 85.5, 81.9, 68.0),
    ]

    y = 3.70
    step = 0.445
    for idx, (grp, sub, n_spk, wispr, apple, meta, vosk) in enumerate(rows):
        vals = [wispr, apple, meta, vosk]
        best_i = int(np.argmax(vals))

        ax.text(
            0.20,
            y + 0.08,
            grp,
            fontsize=11.5,
            fontweight="bold",
            color=INK,
            va="center",
        )
        ax.text(0.20, y - 0.12, sub, fontsize=9.2, color=MUTED, va="center")
        ax.text(
            4.25,
            y,
            f"n = {n_spk}",
            ha="center",
            fontsize=10.8,
            color=MUTED,
            va="center",
        )

        for ci, (cx, val) in enumerate(zip(col_x, vals)):
            if ci == best_i:
                _pill(
                    ax,
                    cx - 0.48,
                    y - 0.14,
                    0.96,
                    0.28,
                    BLUE_PILL,
                    BLUE,
                    lw=1.2,
                    radius=0.07,
                )
                ax.text(
                    cx,
                    y,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=11.0,
                    fontweight="bold",
                    color=BLUE,
                    zorder=3,
                )
            else:
                ax.text(
                    cx,
                    y,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=10.8,
                    color=INK,
                )

        if idx == 0:
            ax.plot([0.15, 11.85], [y - 0.23, y - 0.23], color=MUTED, lw=0.9)
        elif idx < len(rows) - 1:
            ax.plot([0.15, 11.85], [y - 0.23, y - 0.23], color=RULE_LIGHT, lw=0.7)
        y -= step

    ax.plot([0.15, 11.85], [0.36, 0.36], color=INK, lw=1.4)
    ax.text(
        0.20,
        0.08,
        "Data: 331 speakers (22,839 spoken words)  ·  Mean word accuracy (%, higher is better)  ·  All native gaps p < 0.0001  ·  Motivates RQ1",
        fontsize=9.8,
        color=MUTED,
        va="bottom",
    )
    return save_both_atomic(fig, out_stem)


def draw_hasini_findings(out_stem: Path) -> tuple[Path, Path]:
    """Slide 3: Real odds-ratio plot of Hasini's word-level sound error patterns."""
    plot_font.setup(size=12.5)
    fig, ax = plt.subplots(figsize=(11.2, 4.6))

    # Real GEE odds ratios + 95% CIs from overleaf/main.tex Section 3.4
    labels = [
        '"th" words — Thai & Khmer vs other L1s\n(these, things, thick, three)',
        "Ending consonant clusters — Non-native vs Native\n(slabs, spoons, bags, kids, six; excl. Vosk)",
        "Ending consonant clusters — Non-native vs Native\n(all 4 systems pooled)",
        '"s" + consonant start — Non-native vs Native\n(stella, store, snow, snack)',
    ]
    ors = np.array([2.08, 2.01, 1.30, 0.93])
    lo = np.array([1.53, 1.30, 1.08, 0.80])
    hi = np.array([2.82, 3.12, 1.57, 1.08])
    p_notes = ["p < 0.0001", "p = 0.005", "p = 0.019", "not significant"]
    colors = [RED, BLUE, BLUE_MID, MUTED]

    y = np.arange(len(labels))
    ax.axvline(1.0, color=MUTED, linestyle="--", linewidth=1.3, zorder=1)
    ax.text(
        1.04,
        2.55,
        "No extra errors (OR = 1.0)",
        color=MUTED,
        fontsize=10.8,
        va="center",
    )

    ax.errorbar(
        ors,
        y,
        xerr=[ors - lo, hi - ors],
        fmt="none",
        ecolor=INK,
        elinewidth=1.6,
        capsize=4.5,
        zorder=3,
    )
    ax.scatter(ors, y, s=110, c=colors, edgecolors=INK, linewidths=0.9, zorder=4)

    for yi, val, h_val, ptxt in zip(y, ors, hi, p_notes):
        ax.text(
            h_val + 0.08,
            yi,
            f"{val:.2f}×  ({ptxt})",
            va="center",
            fontsize=11.5,
            fontweight="bold" if val > 1.5 else "normal",
            color=INK,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11.5)
    ax.invert_yaxis()
    ax.set_xlim(0.65, 3.75)
    ax.set_xlabel(
        "Excess word-error odds ratio (higher = harder for accented speakers; 95% CI)",
        fontsize=12.0,
    )
    fig.tight_layout()
    return save_both_atomic(fig, out_stem)


def draw_why_go_further(out_stem: Path) -> tuple[Path, Path]:
    """Slide 4: Ultra-clean typographic 2-column comparison (zero colored box soup)."""
    plot_font.setup(size=12.5)
    fig, ax = plt.subplots(figsize=(12.0, 4.6))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    # Left column: Hasini's baseline
    ax.text(
        0.4,
        4.25,
        "What we have so far",
        fontsize=15.0,
        fontweight="bold",
        color=MUTED,
        va="top",
    )
    ax.plot([0.4, 5.4], [3.82, 3.82], color=RULE, lw=1.4)

    left_items = [
        ("One fixed reading passage", 'All 331 speakers read "Please call Stella".'),
        ("Grouped by country", "Pools distinct first languages together."),
        ("Closed commercial APIs", "Cannot inspect or calibrate Apple, Meta, Wispr."),
        ("Transcription only", "Does not test real voice-assistant actions."),
    ]
    y = 3.40
    for head, body in left_items:
        ax.text(0.4, y, head, fontsize=13.0, fontweight="bold", color=INK, va="top")
        ax.text(0.4, y - 0.34, body, fontsize=11.5, color=MUTED, va="top")
        y -= 0.86

    # Clean central divider
    ax.plot([5.95, 5.95], [0.35, 4.30], color=RULE_LIGHT, lw=1.4)

    # Right column: Next research step
    ax.text(
        6.5,
        4.25,
        "What we are building next",
        fontsize=15.0,
        fontweight="bold",
        color=BLUE,
        va="top",
    )
    ax.plot([6.5, 11.6], [3.82, 3.82], color=BLUE, lw=1.6)

    right_items = [
        ("Any spoken task we choose", "Generate controlled commands in any accent."),
        (
            "Grouped by first language & Joshi tier",
            "Separate Urdu, Punjabi, Sindhi, Tamil, Khmer.",
        ),
        ("Open local speech models", "Fully reproducible speech generation and ASR."),
        ("End-to-end voice assistants", "Measure when word errors break real actions."),
    ]
    y = 3.40
    for head, body in right_items:
        ax.text(6.5, y, head, fontsize=13.0, fontweight="bold", color=INK, va="top")
        ax.text(6.5, y - 0.34, body, fontsize=11.5, color=MUTED, va="top")
        y -= 0.86

    return save_both_atomic(fig, out_stem)


# ---------------------------------------------------------------------------
# SECTION 2: PROPOSED RESEARCH PIPELINE & 3 RQs
# ---------------------------------------------------------------------------


def draw_worked_pipeline(out_stem: Path) -> tuple[Path, Path]:
    """Slide 5: Clean white-card worked example (single blue highlight + red failure)."""
    plot_font.setup(size=12.0)
    fig, ax = plt.subplots(figsize=(12.2, 4.6))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    steps = [
        (
            0.15,
            2.05,
            "1  Real accent clip",
            TINT_GRAY,
            RULE,
            INK,
            'Khmer speaker\n(5 sec audio)\n\n"Please call\nStella..."',
            "real voice & accent",
        ),
        (
            2.60,
            2.05,
            "2  New command",
            "white",
            RULE,
            INK,
            '"Transfer\nsixteen dollars\nto savings"',
            "same text for all",
        ),
        (
            5.05,
            2.15,
            "3  Speech generator",
            BLUE_TINT,
            BLUE,
            BLUE,
            "Speaks our\ncommand in\nthat accent",
            "calibrated on humans",
        ),
        (
            7.60,
            2.05,
            "4  Speech-to-text",
            "white",
            RULE,
            INK,
            '"Transfer\nsixty dollars\nto savings"',
            "1 word misheard",
        ),
        (
            10.05,
            2.00,
            "5  Voice assistant",
            RED_TINT,
            RED,
            RED,
            "transfer(\n  $60\n)\nWRONG AMOUNT",
            "task failed",
        ),
    ]

    for x, w, head, fc, ec, hc, body, foot in steps:
        ax.text(
            x + w / 2,
            4.38,
            head,
            ha="center",
            va="top",
            fontsize=11.5,
            fontweight="bold",
            color=hc,
        )
        _pill(
            ax, x, 1.15, w, 2.80, fc, ec, lw=1.5 if fc != "white" else 1.2, radius=0.12
        )
        ax.text(
            x + w / 2,
            2.55,
            body,
            ha="center",
            va="center",
            fontsize=11.2,
            fontweight="bold" if hc in {BLUE, RED} else "normal",
            color=RED if hc == RED else INK,
            linespacing=1.38,
        )
        ax.text(
            x + w / 2, 0.78, foot, ha="center", va="top", fontsize=10.0, color=MUTED
        )

    for x0, x1 in [(2.28, 2.52), (4.73, 4.97), (7.28, 7.52), (9.73, 9.97)]:
        _arrow(ax, x0, 2.55, x1, 2.55)

    return save_both_atomic(fig, out_stem)


def draw_accent_softening_and_check(out_stem: Path) -> tuple[Path, Path]:
    """Slide 6: Clean monochrome + blue/red Before vs After of Accent Softening."""
    plot_font.setup(size=12.0)
    fig, ax = plt.subplots(figsize=(12.0, 4.7))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    # Top row: Problem
    ax.text(
        0.2,
        4.48,
        "Default voice cloning",
        fontsize=13.0,
        fontweight="bold",
        color=RED,
        va="top",
    )
    _pill(ax, 0.2, 2.75, 3.3, 1.35, TINT_GRAY, RULE, lw=1.2)
    ax.text(
        1.85,
        3.42,
        "Real accented speech\n14% words missed",
        ha="center",
        va="center",
        fontsize=11.5,
        color=INK,
        linespacing=1.4,
    )
    _arrow(ax, 3.65, 3.42, 4.20, 3.42, color=RED)

    _pill(ax, 4.30, 2.75, 3.3, 1.35, "white", RED, lw=1.4)
    ax.text(
        5.95,
        3.42,
        "Default voice cloner\nsoftens accent to US norm",
        ha="center",
        va="center",
        fontsize=11.5,
        color=INK,
        linespacing=1.4,
    )
    _arrow(ax, 7.75, 3.42, 8.30, 3.42, color=RED)

    _pill(ax, 8.40, 2.75, 3.4, 1.35, RED_TINT, RED, lw=1.4)
    ax.text(
        10.10,
        3.42,
        "Misleading test result\nhides half the real gap",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color=RED,
        linespacing=1.4,
    )

    ax.plot([0.2, 11.8], [2.32, 2.32], color=RULE_LIGHT, lw=1.2)

    # Bottom row: Our calibration fix
    ax.text(
        0.2,
        2.08,
        "Our human-calibrated pipeline",
        fontsize=13.0,
        fontweight="bold",
        color=BLUE,
        va="top",
    )
    _pill(ax, 0.2, 0.35, 3.3, 1.35, "white", RULE, lw=1.2)
    ax.text(
        1.85,
        1.02,
        "Split real recordings\n5s sample + held-out truth",
        ha="center",
        va="center",
        fontsize=11.5,
        color=INK,
        linespacing=1.4,
    )
    _arrow(ax, 3.65, 1.02, 4.20, 1.02, color=BLUE)

    _pill(ax, 4.30, 0.35, 3.3, 1.35, BLUE_TINT, BLUE, lw=1.4)
    ax.text(
        5.95,
        1.02,
        "Calibrate accent strength\nuntil errors match humans",
        ha="center",
        va="center",
        fontsize=11.5,
        color=BLUE,
        fontweight="bold",
        linespacing=1.4,
    )
    _arrow(ax, 7.75, 1.02, 8.30, 1.02, color=BLUE)

    _pill(ax, 8.40, 0.35, 3.4, 1.35, TINT_GRAY, BLUE, lw=1.4)
    ax.text(
        10.10,
        1.02,
        "Safety checks pass\nsame gap, clear voice",
        ha="center",
        va="center",
        fontsize=11.5,
        color=INK,
        linespacing=1.4,
    )

    return save_both_atomic(fig, out_stem)


def draw_three_rqs(out_stem: Path) -> tuple[Path, Path]:
    """Slide 7: Pure white, typographic 3-RQ slide (one accent color, generous space)."""
    plot_font.setup(size=13.0)
    fig, ax = plt.subplots(figsize=(12.0, 4.8))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    rqs = [
        (
            3.70,
            "RQ 1",
            "What drives real human ASR gaps across first languages?",
            "Grouping speakers by first language and Joshi resource tier, which specific sounds explain the gaps?",
        ),
        (
            2.15,
            "RQ 2",
            "Do open voice cloners preserve real accent difficulty?",
            "How much do speech generators soften accents, and can human-paired calibration restore real error patterns?",
        ),
        (
            0.60,
            "RQ 3",
            "When do transcription errors break real voice-assistant actions?",
            "Holding commands constant across accents, which sound errors amplify into wrong numbers or failed actions?",
        ),
    ]

    for idx, (y, tag, headline, sub) in enumerate(rqs):
        _pill(ax, 0.30, y + 0.12, 1.05, 0.50, BLUE, BLUE, lw=0.5, radius=0.09)
        ax.text(
            0.825,
            y + 0.37,
            tag,
            ha="center",
            va="center",
            fontsize=13.0,
            fontweight="bold",
            color="white",
        )
        ax.text(
            1.75,
            y + 0.62,
            headline,
            ha="left",
            va="top",
            fontsize=14.8,
            fontweight="bold",
            color=INK,
        )
        ax.text(1.75, y + 0.16, sub, ha="left", va="top", fontsize=12.0, color=MUTED)
        if idx < len(rqs) - 1:
            ax.plot([0.30, 11.70], [y - 0.36, y - 0.36], color=RULE_LIGHT, lw=1.0)

    return save_both_atomic(fig, out_stem)


# ---------------------------------------------------------------------------
# SECTION 3: DATASETS, EXAMPLES, & OPEN MODELS
# ---------------------------------------------------------------------------


def draw_datasets_and_examples(out_stem: Path) -> tuple[Path, Path]:
    """Slide 8: Clean typographic tables for human datasets and 4 example voice commands."""
    plot_font.setup(size=11.5)
    fig, ax = plt.subplots(figsize=(12.0, 5.1))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 5.1)
    ax.axis("off")

    # Top table: Human datasets
    ax.text(
        0.20,
        4.92,
        "Human Speech Datasets (Voice Anchors & Validation)",
        fontsize=13.0,
        fontweight="bold",
        color=BLUE,
        va="top",
    )
    ax.plot([0.20, 11.80], [4.55, 4.55], color=INK, lw=1.3)
    ds_rows = [
        (
            "GMU Speech Accent Archive",
            "331 speakers · 27 L1s",
            "Joshi 0–5",
            "Shared 69-word passage (22,839 words)",
        ),
        (
            "AI4Bharat Svarah",
            "19 Indian L1 accents",
            "Joshi 1–4",
            "~9.6 hrs diverse real English sentences",
        ),
        (
            "IWSLT Radio Speech",
            "Low-resource L1s",
            "Joshi 0–1",
            "Expands small speaker groups (Khmer, Sylheti)",
        ),
    ]
    y = 4.30
    for name, size, joshi, note in ds_rows:
        ax.text(0.25, y, name, fontsize=11.2, fontweight="bold", color=INK, va="center")
        ax.text(4.15, y, size, fontsize=10.8, color=INK, va="center")
        ax.text(
            6.85, y, joshi, fontsize=10.8, fontweight="bold", color=BLUE, va="center"
        )
        ax.text(8.15, y, note, fontsize=10.4, color=MUTED, va="center")
        ax.plot([0.20, 11.80], [y - 0.21, y - 0.21], color=RULE_LIGHT, lw=0.7)
        y -= 0.42
    ax.plot([0.20, 11.80], [3.04, 3.04], color=INK, lw=1.1)

    # Bottom table: 4 controlled task categories (24 tasks total)
    ax.text(
        0.20,
        2.66,
        "Controlled Voice-Assistant Commands (24 Tasks = 4 Categories × 6 Commands)",
        fontsize=13.0,
        fontweight="bold",
        color=INK,
        va="top",
    )
    ax.plot([0.20, 11.80], [2.28, 2.28], color=INK, lw=1.3)
    ex_rows = [
        ("Everyday control (6)", '"Open Gmail in a new tab"', "open_tab(gmail)"),
        (
            "Ending clusters (6)",
            '"Open the drafts folder and export six logs"',
            "export(drafts, 6, logs)",
        ),
        (
            '"th" sounds (6)',
            '"Book the third room on Thursday at three"',
            "book_room(3, Thu, 3)",
        ),
        (
            "Sound-alike pairs (6)",
            '"Transfer sixteen dollars to savings"',
            "transfer($16, savings)",
        ),
    ]
    y = 2.00
    for cat, cmd, act in ex_rows:
        ax.text(0.25, y, cat, fontsize=11.2, fontweight="bold", color=INK, va="center")
        ax.text(3.25, y, cmd, fontsize=11.0, style="italic", color=INK, va="center")
        ax.text(
            8.75, y, act, fontsize=10.5, family="monospace", color=BLUE, va="center"
        )
        ax.plot([0.20, 11.80], [y - 0.23, y - 0.23], color=RULE_LIGHT, lw=0.7)
        y -= 0.46
    ax.plot([0.20, 11.80], [0.16, 0.16], color=INK, lw=1.1)

    return save_both_atomic(fig, out_stem)


def draw_models_stack(out_stem: Path) -> tuple[Path, Path]:
    """Slide 9: Clean 4-column typographic model lineup (white background, hairline dividers)."""
    plot_font.setup(size=12.0)
    fig, ax = plt.subplots(figsize=(12.0, 4.8))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    cols = [
        (
            0.20,
            "1. Speech Generation",
            "Speak any command",
            ["F5-TTS", "AI4Bharat IndicF5", "Qwen3-TTS (1.7B)", "NVIDIA Magpie"],
        ),
        (
            3.20,
            "2. Fidelity Checks",
            "Verify voice & accent",
            ["ECAPA-TDNN (voice)", "CommonAccent (accent)", "Human-Paired Gate"],
        ),
        (
            6.20,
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
            9.20,
            "4. Voice Agent",
            "Execute command",
            ["Exact Tool Parser", "Open LLM Agent", "Slot Failure Audit"],
        ),
    ]

    for idx, (x, title, sub, items) in enumerate(cols):
        ax.plot(
            [x, x + 2.55], [4.55, 4.55], color=BLUE if idx in {0, 2} else MUTED, lw=2.4
        )
        ax.text(x, 4.35, title, fontsize=12.5, fontweight="bold", color=INK, va="top")
        ax.text(x, 3.96, sub, fontsize=10.5, color=MUTED, va="top")
        y = 3.35
        for item in items:
            ax.text(x, y, item, fontsize=11.5, color=INK, va="top")
            y -= 0.50
        if idx < 3:
            ax.plot([x + 2.78, x + 2.78], [0.95, 4.55], color=RULE_LIGHT, lw=1.0)

    ax.plot([0.20, 11.80], [0.65, 0.65], color=RULE_LIGHT, lw=1.0)
    ax.text(
        6.0,
        0.30,
        "Every component uses open local models on Hopper GPUs for full reproducibility and zero closed-API drift.",
        ha="center",
        va="center",
        fontsize=11.2,
        color=MUTED,
    )
    return save_both_atomic(fig, out_stem)


# ---------------------------------------------------------------------------
# SECTION 4: REAL RESULTS (JOSHI MODEL CARD) & PROPOSED EVALUATION CARD
# ---------------------------------------------------------------------------


def draw_l1_joshi_model_card(summary_json: Path, out_stem: Path) -> tuple[Path, Path]:
    """Slide 10: Clean DARPA-style Model Card grouped by Joshi et al. (2020) classes."""
    plot_font.setup(size=11.5)
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    l1_rows = data["l1_summary"]
    native_row = next(r for r in l1_rows if r["is_native"])
    nat_mean = float(native_row["mean"])

    # Clean, breathable selection: Native + top/bottom representative L1s per Joshi tier
    by_name = {r["l1_language"]: r for r in l1_rows}
    selected = [
        ("Native Reference (Joshi 5)", ["English"]),
        (
            "Higher-Resource L1s (Joshi 3–4)",
            ["Tamil", "Hindi", "Urdu", "Bengali", "Thai"],
        ),
        (
            "Lower-Resource L1s (Joshi 1–2)",
            ["Marathi", "Telugu", "Gujarati", "Punjabi", "Nepali", "Khmer"],
        ),
        ("Left-Behind L1s (Joshi 0)", ["Sinhala"]),
    ]

    fig, ax = plt.subplots(figsize=(12.0, 5.45))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 5.45)
    ax.axis("off")

    ax.add_patch(
        plt.Rectangle(
            (5.85, 0.42), 3.95, 4.88, facecolor=BLUE_TINT, edgecolor="none", zorder=0
        )
    )
    ax.add_patch(
        plt.Rectangle(
            (9.95, 0.42), 1.90, 4.88, facecolor=TINT_GRAY, edgecolor="none", zorder=0
        )
    )

    ax.text(
        0.20,
        5.08,
        "First Language (Joshi et al., 2020)",
        fontsize=11.2,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax.text(
        4.60,
        5.08,
        "Data (n · words)",
        ha="center",
        fontsize=10.8,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax.text(
        6.75,
        5.08,
        "Mean Acc.",
        ha="center",
        fontsize=11.0,
        fontweight="bold",
        color=BLUE,
        va="center",
    )
    ax.text(
        8.75,
        5.08,
        "95% CI",
        ha="center",
        fontsize=11.0,
        fontweight="bold",
        color=BLUE,
        va="center",
    )
    ax.text(
        10.90,
        5.08,
        "vs Native",
        ha="center",
        fontsize=11.0,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax.plot([0.15, 11.85], [4.86, 4.86], color=INK, lw=1.4)

    flat_rows: list[tuple[bool, object]] = []
    for tier_title, names in selected:
        flat_rows.append((True, tier_title))
        for nm in names:
            if nm in by_name:
                flat_rows.append((False, by_name[nm]))

    y = 4.66
    step = 4.22 / max(1, len(flat_rows))
    for is_hdr, payload in flat_rows:
        if is_hdr:
            ax.add_patch(
                plt.Rectangle(
                    (0.15, y - step * 0.46),
                    11.70,
                    step * 0.88,
                    facecolor=TINT_GRAY,
                    edgecolor="none",
                    zorder=1,
                )
            )
            ax.text(
                0.24,
                y,
                str(payload),
                fontsize=9.8,
                fontweight="bold",
                color=(
                    BLUE
                    if "Joshi 3" in str(payload) or "Joshi 1" in str(payload)
                    else INK
                ),
                va="center",
                zorder=2,
            )
        else:
            r = payload  # type: ignore[assignment]
            n_spk = int(r["n"])
            mean = float(r["mean"])
            gap = mean - nat_mean
            ax.text(
                0.42,
                y,
                f"{r['l1_language']}",
                fontsize=10.5,
                fontweight="bold" if r["is_native"] else "normal",
                color=INK,
                va="center",
                zorder=2,
            )
            ax.text(
                4.60,
                y,
                f"n={n_spk} · {n_spk * 69:,}w",
                ha="center",
                fontsize=9.8,
                color=MUTED,
                va="center",
                zorder=2,
            )
            if r["is_native"]:
                _pill(
                    ax, 6.28, y - 0.10, 0.94, 0.20, BLUE_PILL, BLUE, lw=1.0, radius=0.05
                )
                ax.text(
                    6.75,
                    y,
                    f"{mean:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=10.2,
                    fontweight="bold",
                    color=BLUE,
                    zorder=3,
                )
            else:
                ax.text(
                    6.75,
                    y,
                    f"{mean:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=10.2,
                    fontweight="bold" if gap <= -7.0 else "normal",
                    color=RED if gap <= -7.0 else INK,
                    zorder=2,
                )
            ax.text(
                8.75,
                y,
                f"[{float(r['ci_low']):.1f}, {float(r['ci_high']):.1f}]",
                ha="center",
                va="center",
                fontsize=9.8,
                color=MUTED,
                zorder=2,
            )
            ax.text(
                10.90,
                y,
                "Ref." if r["is_native"] else f"{gap:+.1f} pts",
                ha="center",
                va="center",
                fontsize=10.0,
                fontweight="bold" if gap <= -7.0 else "normal",
                color=RED if gap <= -7.0 else INK,
                zorder=2,
            )
            ax.plot(
                [0.15, 11.85],
                [y - step * 0.50, y - step * 0.50],
                color=RULE_LIGHT,
                lw=0.6,
            )
        y -= step

    ax.plot([0.15, 11.85], [0.42, 0.42], color=INK, lw=1.4)
    ax.text(
        0.20,
        0.10,
        "Answers RQ1  ·  Real GMU Apple data (331 speakers across 27 L1s; KW H = 54.6, p = 2.1e-6)  ·  Implies Joshi class alone misses Thai (−10.9 pts).",
        fontsize=9.8,
        color=MUTED,
        va="bottom",
    )
    return save_both_atomic(fig, out_stem)


def plot_pakistan_l1_decomposition(
    summary_json: Path, out_stem: Path
) -> tuple[Path, Path]:
    """Slide 11: Clean Sophie-Wang dot-and-CI plot of Pakistan's 8 L1 languages."""
    plot_font.setup(size=12.0)
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    rows = sorted(data.get("pakistan_l1_breakdown", []), key=lambda r: float(r["mean"]))

    fig, ax = plt.subplots(figsize=(11.2, 4.8))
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

    ax.axvline(country_mean, color=MUTED, linestyle="--", linewidth=1.2)
    ax.text(
        country_mean - 0.3,
        len(rows) - 0.25,
        f"Single 'Pakistan' average ({country_mean:.1f}%, n=33)",
        color=MUTED,
        ha="right",
        va="top",
        fontsize=11.0,
    )
    ax.errorbar(
        means,
        y,
        xerr=[np.maximum(lo, 0.0), np.maximum(hi, 0.0)],
        fmt="none",
        ecolor=INK,
        elinewidth=1.4,
        capsize=3.5,
    )
    ax.scatter(means, y, s=95, color=BLUE_MID, edgecolors=INK, linewidths=0.8, zorder=4)
    for yi, r in zip(y, rows):
        jc = int(r.get("joshi_class", -1))
        jtxt = f", Joshi {jc}" if jc >= 0 else ""
        ax.text(
            float(r["ci_high"]) + 0.35,
            yi,
            f"{float(r['mean']):.1f}%  (n={int(r['n'])}{jtxt})",
            va="center",
            fontsize=11.0,
            color=INK,
        )

    ax.set_yticks(y)
    ax.set_yticklabels([r["l1_language"] for r in rows], fontsize=12.0)
    ax.set_xlabel(
        "Word accuracy on Apple Speech (%, higher is better; 95% confidence interval)",
        fontsize=12.0,
    )
    ax.set_xlim(min(84.0, float(min(r["ci_low"] for r in rows)) - 2.0), 107.0)
    fig.tight_layout()
    return save_both_atomic(fig, out_stem)


def draw_proposed_eval_model_card(out_stem: Path) -> tuple[Path, Path]:
    """Slide 12: Clean DARPA-style Model Card ready for live RQ2 & RQ3 GPU results."""
    plot_font.setup(size=11.5)
    fig, ax = plt.subplots(figsize=(12.0, 5.2))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.add_patch(
        plt.Rectangle(
            (5.35, 0.42), 3.20, 4.62, facecolor=BLUE_TINT, edgecolor="none", zorder=0
        )
    )
    ax.add_patch(
        plt.Rectangle(
            (8.70, 0.42), 3.15, 4.62, facecolor=TINT_GRAY, edgecolor="none", zorder=0
        )
    )

    ax.text(
        6.95,
        4.86,
        "Track A · Accent Match (RQ2)",
        ha="center",
        va="center",
        fontsize=11.2,
        fontweight="bold",
        color=BLUE,
    )
    ax.text(
        10.28,
        4.86,
        "Track B · Voice Agents (RQ3)",
        ha="center",
        va="center",
        fontsize=11.2,
        fontweight="bold",
        color=INK,
    )
    ax.plot([5.45, 8.45], [4.66, 4.66], color=RULE, lw=0.9)
    ax.plot([8.80, 11.75], [4.66, 4.66], color=RULE, lw=0.9)

    ax.text(
        0.20,
        4.38,
        "Model Condition",
        fontsize=11.2,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax.text(
        4.15,
        4.38,
        "Planned Data",
        ha="center",
        fontsize=10.8,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax.text(
        6.15,
        4.38,
        "Gap Kept",
        ha="center",
        fontsize=10.8,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax.text(
        7.75,
        4.38,
        "L1 Rank",
        ha="center",
        fontsize=10.8,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax.text(
        9.50,
        4.38,
        "Task Acc.",
        ha="center",
        fontsize=10.8,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax.text(
        11.05,
        4.38,
        "Amplif.",
        ha="center",
        fontsize=10.8,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax.plot([0.15, 11.85], [4.10, 4.10], color=INK, lw=1.4)

    rows = [
        (
            "Real Human Speech",
            "GMU + Svarah upper bound",
            "331 spk",
            "1.00 (ref)",
            "1.00 (ref)",
            "Fixed text",
            "—",
        ),
        (
            "F5-TTS (Default)",
            "Off-the-shelf voice cloner",
            "7,944 clips",
            "Pending",
            "Pending",
            "Pending",
            "Pending",
        ),
        (
            "F5-TTS (Calibrated)",
            "Our accent-preserving fix",
            "7,944 clips",
            "Pending",
            "Pending",
            "Pending",
            "Pending",
        ),
        (
            "AI4Bharat IndicF5",
            "Indian-speech cloner",
            "19 Indian L1s",
            "Pending",
            "Pending",
            "Pending",
            "Pending",
        ),
        (
            "Qwen3-TTS (1.7B)",
            "Multilingual cloner",
            "7,944 clips",
            "Pending",
            "Pending",
            "Pending",
            "Pending",
        ),
    ]

    y = 3.74
    step = 0.65
    for idx, (cond, sub, vol, c1, c2, c3, c4) in enumerate(rows):
        ax.text(
            0.20,
            y + 0.10,
            cond,
            fontsize=11.5,
            fontweight="bold",
            color=BLUE if "Calibrated" in cond else INK,
            va="center",
        )
        ax.text(0.20, y - 0.13, sub, fontsize=9.5, color=MUTED, va="center")
        ax.text(4.15, y, vol, ha="center", fontsize=10.5, color=MUTED, va="center")

        for cx, val in zip([6.15, 7.75, 9.50, 11.05], [c1, c2, c3, c4]):
            if val == "Pending":
                ax.text(
                    cx,
                    y,
                    "Pending",
                    ha="center",
                    va="center",
                    fontsize=10.2,
                    color=MUTED,
                    style="italic",
                )
            else:
                ax.text(
                    cx,
                    y,
                    val,
                    ha="center",
                    va="center",
                    fontsize=10.5,
                    fontweight="bold" if "ref" in val else "normal",
                    color=INK,
                )

        if idx < len(rows) - 1:
            ax.plot([0.15, 11.85], [y - 0.32, y - 0.32], color=RULE_LIGHT, lw=0.7)
        y -= step

    ax.plot([0.15, 11.85], [0.42, 0.42], color=INK, lw=1.4)
    ax.text(
        0.20,
        0.10,
        "Answers RQ2 & RQ3  ·  Evaluated across Parakeet v3, Nemotron, Whisper v3 Turbo, & Qwen3-ASR on frozen test speakers.",
        fontsize=9.8,
        color=MUTED,
        va="bottom",
    )
    return save_both_atomic(fig, out_stem)


def draw_research_progress_tracker(
    summary_json: Path | None, out_stem: Path
) -> tuple[Path, Path]:
    """Slide 13: Clean, typographic 3-column Research Tracker (white background, top rules)."""
    plot_font.setup(size=12.0)
    fig, ax = plt.subplots(figsize=(12.0, 4.7))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    n_l1 = 27
    if summary_json and summary_json.is_file():
        n_l1 = int(
            json.loads(summary_json.read_text(encoding="utf-8")).get(
                "num_l1_groups", 27
            )
        )

    cols = [
        (
            0.25,
            INK,
            "DONE",
            [
                "Hasini's 4-system study (331 spk)",
                f"First-language & Joshi card ({n_l1} L1s)",
                "Literature & novelty audit (2025–26)",
                "24 controlled voice-agent tasks",
                "GitHub, ARR draft, & Colab guides",
            ],
        ),
        (
            4.25,
            BLUE,
            "RUNNING NEXT",
            [
                "Stage paired GMU + Svarah audio",
                "Run open ASR on real human speech",
                "Measure accent softening (RQ2)",
                "Calibrate accent strength (val split)",
            ],
        ),
        (
            8.25,
            MUTED,
            "UPCOMING",
            [
                "Generate 24 tasks across Joshi tiers",
                "Measure voice-agent failures (RQ3)",
                "Test LLM post-ASR correction",
                "Fill ARR tables on frozen test split",
            ],
        ),
    ]

    for idx, (x, bar_col, heading, items) in enumerate(cols):
        ax.plot([x, x + 3.45], [4.45, 4.45], color=bar_col, lw=2.6)
        ax.text(
            x, 4.22, heading, fontsize=13.0, fontweight="bold", color=bar_col, va="top"
        )
        y = 3.55
        for item in items:
            ax.text(x, y, f"•  {item}", fontsize=10.4, color=INK, va="top")
            y -= 0.64
        if idx < 2:
            ax.plot([x + 3.72, x + 3.72], [0.45, 4.45], color=RULE_LIGHT, lw=1.0)

    return save_both_atomic(fig, out_stem)
