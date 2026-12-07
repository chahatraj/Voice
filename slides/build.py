#!/usr/bin/env python3
"""Single Sidenote-ready builder for slides/voice_update.pptx and slides/voice_update.pdf.

Airy, one-idea-per-slide 19-slide story arc (zero em-dashes, zero crowded slides):
  - Slide 1: Cover
  - Part 1: Hasini's Completed Study (Slides 2-9):
      2. Hasini's 3 RQs
      3. Experimental Setup
      4. Q1 Result (Table): Mean accuracy across 4 systems
      5. Q1 Result (Figure): Native vs. non-native spread across 4 systems
      6. Q2 Result: High vs. low Joshi resource tiers show no gap
      7. Q2 Follow-Up: High-resource Thai breaks the tier pattern
      8. Q3 Example: Real missed words from GMU speakers
      9. Q3 Statistics: Excess word-error odds by sound pattern
  - Part 2: Bigger Idea, Action Framework, Data & Models (Slides 10-14):
      10. Bigger Idea: Controlled Accented Speech -> Downstream Actions
      11. Action Framework: 4 Real-World Domains (32 tasks)
      12. Datasets: GMU Speakers by Joshi Resource Tier
      13. Datasets: Human Speech Corpora & Action Benchmark
      14. Open Local Models Across Every Stage
  - Part 3: Proposed RQs, Expected Patterns & Results (Slides 15-19):
      15. Proposed 3 RQs & Hypotheses
      16. RQ1: Expected Pattern vs. Observed Real GMU Results
      17. RQ2 Expected Pattern: Accent Softening vs. Calibration
      18. RQ3 Expected Pattern: Word Errors to Broken Actions
      19. Results Summary & Live Experiment Status
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.text import PP_ALIGN  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

SLIDES_DIR = Path(__file__).resolve().parent
REPO_ROOT = SLIDES_DIR.parent
sys.path.insert(0, str(SLIDES_DIR))

import plot_font  # noqa: E402
import plots  # noqa: E402

BODY_FONT, TITLE_FONT = plot_font.setup(size=12.0)
INK_RGB = RGBColor(0x1F, 0x29, 0x37)
MUTED_RGB = RGBColor(0x64, 0x74, 0x8B)
GMU_LOGO = SLIDES_DIR / "assets" / "gmu_logo.png"


def _find_latest_batch(pattern: str, filename: str) -> Path | None:
    batches_dir = REPO_ROOT / "experiments" / "batches"
    matches = sorted(batches_dir.glob(f"*{pattern}*/{filename}"))
    return matches[-1] if matches else None


def _needs_rebuild(out_png: Path, deps: list[Path], force: bool) -> bool:
    if force or not out_png.is_file() or out_png.stat().st_size == 0:
        return True
    out_mtime = out_png.stat().st_mtime
    return any(dep.is_file() and dep.stat().st_mtime > out_mtime for dep in deps)


def _add_slide_to_pptx(
    prs: Presentation, spec: dict[str, object], page_num: int
) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    img_path: Path | None = spec["image"]  # type: ignore[assignment]

    if img_path is None:
        tb = slide.shapes.add_textbox(
            Inches(0.85), Inches(1.85), Inches(9.6), Inches(1.9)
        )
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = str(spec["title"])
        p.alignment = PP_ALIGN.LEFT
        p.font.name = TITLE_FONT
        p.font.size = Pt(38)
        p.font.color.rgb = INK_RGB

        sb = slide.shapes.add_textbox(
            Inches(0.85), Inches(3.80), Inches(9.8), Inches(0.85)
        )
        stf = sb.text_frame
        stf.word_wrap = True
        sp = stf.paragraphs[0]
        sp.text = str(spec.get("subtitle", ""))
        sp.alignment = PP_ALIGN.LEFT
        sp.font.name = BODY_FONT
        sp.font.size = Pt(17.5)
        sp.font.color.rgb = MUTED_RGB

        ab = slide.shapes.add_textbox(
            Inches(0.85), Inches(5.65), Inches(7.5), Inches(1.1)
        )
        atf = ab.text_frame
        atf.word_wrap = True
        ap = atf.paragraphs[0]
        ap.text = str(spec.get("authors", ""))
        ap.alignment = PP_ALIGN.LEFT
        ap.font.name = BODY_FONT
        ap.font.size = Pt(15)
        ap.font.color.rgb = MUTED_RGB

        if GMU_LOGO.is_file():
            pic = slide.shapes.add_picture(
                str(GMU_LOGO), Inches(9.9), Inches(5.75), width=Inches(2.5)
            )
            pic._element.nvPicPr.cNvPr.set("descr", "")
    else:
        tb = slide.shapes.add_textbox(
            Inches(0.55), Inches(0.32), Inches(12.2), Inches(0.75)
        )
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = str(spec["title"])
        p.alignment = PP_ALIGN.CENTER
        p.font.name = TITLE_FONT
        p.font.size = Pt(24)
        p.font.color.rgb = INK_RGB

        pic = slide.shapes.add_picture(
            str(img_path), Inches(0.70), Inches(1.18), width=Inches(11.9)
        )
        pic.name = img_path.stem
        pic._element.nvPicPr.cNvPr.set("descr", "")

        takeaway = str(spec.get("takeaway", ""))
        if takeaway:
            kb = slide.shapes.add_textbox(
                Inches(0.75), Inches(6.62), Inches(11.8), Inches(0.50)
            )
            ktf = kb.text_frame
            ktf.word_wrap = True
            kp = ktf.paragraphs[0]
            kp.text = takeaway
            kp.alignment = PP_ALIGN.CENTER
            kp.font.name = BODY_FONT
            kp.font.size = Pt(14.0)
            kp.font.color.rgb = INK_RGB

        nb = slide.shapes.add_textbox(
            Inches(12.55), Inches(7.05), Inches(0.55), Inches(0.32)
        )
        np_p = nb.text_frame.paragraphs[0]
        np_p.text = str(page_num)
        np_p.alignment = PP_ALIGN.RIGHT
        np_p.font.name = BODY_FONT
        np_p.font.size = Pt(11)
        np_p.font.color.rgb = MUTED_RGB

    slide.notes_slide.notes_text_frame.text = str(spec.get("notes", ""))


def _render_pdf_deck(slide_specs: list[dict[str, object]], out_pdf: Path) -> None:
    plot_font.setup(size=12.0)
    tmp_pdf = out_pdf.parent / f".{out_pdf.stem}.{os.getpid()}.tmp.pdf"
    with PdfPages(tmp_pdf) as pdf:
        meta = pdf.infodict()
        meta["Title"] = "From Accent Bias to Broken Voice Actions"
        meta["Keywords"] = "fs-skill:visuals:anjishnu-slides"
        meta["Creator"] = "voice/slides/build.py"

        for page_num, spec in enumerate(slide_specs, start=1):
            fig = plt.figure(figsize=(13.333, 7.5), dpi=150)
            fig.patch.set_facecolor("white")
            img_path: Path | None = spec["image"]  # type: ignore[assignment]

            if img_path is None:
                fig.text(
                    0.065,
                    0.68,
                    str(spec["title"]),
                    ha="left",
                    va="top",
                    fontsize=34,
                    fontfamily=TITLE_FONT,
                    fontweight=300,
                    color="#1f2937",
                )
                fig.text(
                    0.065,
                    0.46,
                    str(spec.get("subtitle", "")),
                    ha="left",
                    va="top",
                    fontsize=16,
                    fontfamily=BODY_FONT,
                    color="#64748b",
                )
                fig.text(
                    0.065,
                    0.22,
                    str(spec.get("authors", "")),
                    ha="left",
                    va="top",
                    fontsize=14,
                    fontfamily=BODY_FONT,
                    color="#64748b",
                    linespacing=1.4,
                )
                if GMU_LOGO.is_file():
                    ax_logo = fig.add_axes([0.74, 0.10, 0.20, 0.14])
                    ax_logo.axis("off")
                    ax_logo.imshow(mpimg.imread(GMU_LOGO))
            else:
                fig.text(
                    0.5,
                    0.948,
                    str(spec["title"]),
                    ha="center",
                    va="top",
                    fontsize=21.5,
                    fontfamily=TITLE_FONT,
                    fontweight=300,
                    color="#1f2937",
                )
                ax = fig.add_axes([0.045, 0.130, 0.91, 0.75])
                ax.axis("off")
                ax.imshow(mpimg.imread(img_path))
                takeaway = str(spec.get("takeaway", ""))
                if takeaway:
                    fig.text(
                        0.5,
                        0.048,
                        takeaway,
                        ha="center",
                        va="bottom",
                        fontsize=13.0,
                        fontfamily=BODY_FONT,
                        color="#1f2937",
                    )
                fig.text(
                    0.975,
                    0.024,
                    str(page_num),
                    ha="right",
                    va="bottom",
                    fontsize=10.5,
                    fontfamily=BODY_FONT,
                    color="#64748b",
                )

            pdf.savefig(fig, facecolor="white")
            plt.close(fig)
    os.replace(tmp_pdf, out_pdf)


def build_deck(force_figs: bool = False) -> tuple[Path, Path]:
    fig_dir = SLIDES_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    updated_str = datetime.now(timezone.utc).strftime("%B %d, %Y")
    plots_py = SLIDES_DIR / "plots.py"
    gmu_json = _find_latest_batch("gmu-l1-reanalysis", "summary.json")

    def _ensure(stem_name: str, draw_fn, deps: list[Path]) -> Path:
        stem = fig_dir / stem_name
        png = stem.with_suffix(".png")
        if _needs_rebuild(png, deps, force_figs):
            draw_fn(stem)
        return png

    slide_specs: list[dict[str, object]] = [
        {
            "title": "From Accent Bias to\nBroken Voice Actions",
            "subtitle": f"Controlled speech evaluation across accents and real-world domains  ·  {updated_str}",
            "authors": "Hasini Jasthi (TJHSST)\nChahat Raj, Anjishnu Mukherjee, Ziwei Zhu\nGeorge Mason University",
            "image": None,
            "takeaway": "",
            "notes": "[30s] Cover slide.",
            "source_file": "build.py",
            "source_line": 235,
        },
        # --- PART 1: HASINI'S COMPLETED STUDY ---
        {
            "title": "Hasini's study: three starting research questions",
            "image": _ensure("s02_hasini_rqs", plots.draw_hasini_rqs, [plots_py]),
            "takeaway": "Completed study across 331 GMU speakers and 4 speech-to-text systems.",
            "notes": "[35s] Start with Hasini's 3 core RQs.",
            "source_file": "plots.py",
            "source_line": 115,
        },
        {
            "title": "Hasini's experimental setup",
            "image": _ensure("s03_hasini_setup", plots.draw_hasini_setup, [plots_py]),
            "takeaway": "All 331 speakers read the same 69 words, isolating accent effects from content.",
            "notes": "[35s] Clean visual flow of the paired GMU evaluation setup.",
            "source_file": "plots.py",
            "source_line": 160,
        },
        {
            "title": "Q1 result (table): native speakers lead on all 4 systems",
            "image": _ensure(
                "s04_hasini_q1_table", plots.draw_hasini_q1_table, [plots_py]
            ),
            "takeaway": "Q1 answer: Yes. Native speakers score highest on every system (2.9-10.1 pt median gap, p < 0.0001).",
            "notes": "[40s] Real 4-system mean word accuracy table from overleaf/main.tex Table 1.1.",
            "source_file": "plots.py",
            "source_line": 195,
        },
        {
            "title": "Q1 result (spread): non-native accuracy drops 10-21 points",
            "image": _ensure(
                "s05_hasini_q1_spread", plots.draw_hasini_q1_spread, [plots_py]
            ),
            "takeaway": "Q1 answer: Accuracy varies sharply across countries, and which group scores lowest shifts by system.",
            "notes": "[40s] Visual spread plot of native vs non-native accuracy across Wispr, Apple, Meta, Vosk.",
            "source_file": "plots.py",
            "source_line": 258,
        },
        {
            "title": "Q2 result: high vs. low Joshi tiers show no overall gap",
            "image": _ensure(
                "s06_hasini_q2_bars", plots.draw_hasini_q2_bars, [plots_py]
            ),
            "takeaway": "Q2 answer: No. Medians differ by 0 to 1.5 points across all 4 systems (none significant).",
            "notes": "[35s] Direct answer to Hasini Q2 from Table 1.3 of overleaf/main.tex.",
            "source_file": "plots.py",
            "source_line": 308,
        },
        {
            "title": "Q2 follow-up: high-resource Thai breaks the resource pattern",
            "image": _ensure(
                "s07_hasini_q2_thai", plots.draw_hasini_q2_thai_effect, [plots_py]
            ),
            "takeaway": "Setting high-resource Thai (Class 3) aside reveals a 3.9 pt resource gap (p = 0.001).",
            "notes": "[40s] Pooled GEE check from Section 3.3 of overleaf/main.tex.",
            "source_file": "plots.py",
            "source_line": 343,
        },
        {
            "title": "Q3 example: real missed words from GMU speakers",
            "image": _ensure(
                "s08_hasini_q3_examples", plots.draw_hasini_q3_examples, [plots_py]
            ),
            "takeaway": 'Q3 answer: Errors cluster on ending consonant clusters and "th" words, plus L1-specific phrases.',
            "notes": "[45s] Real missed words from khmer7 and Nepali speakers in GMU Archive.",
            "source_file": "plots.py",
            "source_line": 398,
        },
        {
            "title": "Q3 statistics: which English sounds carry excess error odds?",
            "image": _ensure(
                "s09_hasini_q3_odds", plots.draw_hasini_q3_odds_ratios, [plots_py]
            ),
            "takeaway": 'Missing L1 sounds drive 2.0x higher error odds on "th" words (Thai/Khmer) and ending clusters.',
            "notes": "[40s] GEE odds ratios from Section 3.4 of overleaf/main.tex.",
            "source_file": "plots.py",
            "source_line": 456,
        },
        # --- PART 2: BIGGER IDEA, ACTION FRAMEWORK, DATA & MODELS ---
        {
            "title": "Bigger idea: controlled accented speech for real voice actions",
            "image": _ensure(
                "s10_bigger_idea", plots.draw_bigger_idea_pipeline, [plots_py]
            ),
            "takeaway": "Generating identical commands in any accent lets us trace word errors straight into broken actions.",
            "notes": "[45s] Connects Hasini's findings to controlled generation and downstream action failure.",
            "source_file": "plots.py",
            "source_line": 506,
        },
        {
            "title": "Action framework: 4 real-world domains (32 structured tasks)",
            "image": _ensure(
                "s11_action_framework", plots.draw_action_framework, [plots_py]
            ),
            "takeaway": "Spans clinical (Kumar et al., 2025), legal, and financial tasks alongside daily-life browser actions.",
            "notes": "[45s] Formulates our 32-task multi-domain benchmark across 4 sound stress types.",
            "source_file": "plots.py",
            "source_line": 546,
        },
        {
            "title": "Datasets: GMU speakers across Joshi resource tiers",
            "image": _ensure(
                "s12_datasets_joshi",
                lambda stem: plots.draw_datasets_joshi_bars(gmu_json, stem),
                [plots_py] + ([gmu_json] if gmu_json else []),
            ),
            "takeaway": "GMU covers 27 L1s across Joshi tiers 0-5, with only 15 speakers (5%) in Class 0.",
            "notes": "[35s] Visual speaker breakdown across Joshi resource classes.",
            "source_file": "plots.py",
            "source_line": 615,
        },
        {
            "title": "Datasets: human speech corpora and 32-task benchmark",
            "image": _ensure(
                "s13_datasets_corpora", plots.draw_datasets_corpora_table, [plots_py]
            ),
            "takeaway": "Svarah and IWSLT Radio add held-out sentences and expand small Joshi 0-1 speaker groups.",
            "notes": "[35s] Clean summary table of corpora and task suite.",
            "source_file": "plots.py",
            "source_line": 665,
        },
        {
            "title": "Open local models across every pipeline stage",
            "image": _ensure("s14_models_stack", plots.draw_models_stack, [plots_py]),
            "takeaway": "Every generation, verification, ASR, and action stage runs locally with open models.",
            "notes": "[35s] Clean 4-column model lineup.",
            "source_file": "plots.py",
            "source_line": 702,
        },
        # --- PART 3: PROPOSED RQs, EXPECTED PATTERNS & RESULTS ---
        {
            "title": "Proposed research: three RQs and hypotheses",
            "image": _ensure("s15_proposed_rqs", plots.draw_proposed_rqs, [plots_py]),
            "takeaway": "Each RQ pairs a clear expected-pattern curve with real empirical verification.",
            "notes": "[40s] Clean overview of Proposed RQ1, RQ2, and RQ3.",
            "source_file": "plots.py",
            "source_line": 738,
        },
    ]

    if gmu_json and gmu_json.is_file():
        slide_specs.append(
            {
                "title": "RQ1: expected pattern vs. observed real GMU results",
                "image": _ensure(
                    "s16_rq1_paradigm",
                    lambda stem: plots.draw_rq1_paradigm_and_observed(gmu_json, stem),
                    [gmu_json, plots_py],
                ),
                "takeaway": "Observed GMU data confirms RQ1: Thai (-10.9 pts) and Khmer (-11.2 pts) drop far below their Joshi tier.",
                "notes": f"[50s] Expected pattern vs real observed L1 points from {gmu_json}.",
                "source_file": "plots.py",
                "source_line": 776,
            }
        )

    slide_specs.extend(
        [
            {
                "title": "RQ2 expected pattern: accent softening vs. calibration",
                "image": _ensure(
                    "s17_rq2_paradigm", plots.draw_rq2_expected_pattern, [plots_py]
                ),
                "takeaway": "We expect default cloning to hide half of real accent gaps, and calibration to restore the 1:1 line.",
                "notes": "[45s] Paradigm figure for RQ2 (Expected Pattern, Live GPU Pending).",
                "source_file": "plots.py",
                "source_line": 874,
            },
            {
                "title": "RQ3 expected pattern: word errors to broken actions",
                "image": _ensure(
                    "s18_rq3_paradigm", plots.draw_rq3_expected_pattern, [plots_py]
                ),
                "takeaway": "We expect modest ASR errors on critical slots to trigger severe clinical, legal, and financial failures.",
                "notes": "[45s] Paradigm figure for RQ3 (Expected Pattern, Live GPU Pending).",
                "source_file": "plots.py",
                "source_line": 962,
            },
            {
                "title": "Results summary and live experiment status",
                "image": _ensure(
                    "s19_results_tracker",
                    lambda stem: plots.draw_results_summary_tracker(gmu_json, stem),
                    [plots_py] + ([gmu_json] if gmu_json else []),
                ),
                "takeaway": "Hasini's baseline and RQ1 are complete; live Hopper GPU runs will populate RQ2 and RQ3 next.",
                "notes": "[35s] Clean summary table linking real completed results and pending GPU runs.",
                "source_file": "plots.py",
                "source_line": 1036,
            },
        ]
    )

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    prs.core_properties.keywords = "fs-skill:visuals:anjishnu-slides"

    figure_map: list[dict[str, object]] = []
    for slide_num, spec in enumerate(slide_specs, start=1):
        _add_slide_to_pptx(prs, spec, slide_num)
        img_path: Path | None = spec["image"]  # type: ignore[assignment]
        if img_path is not None:
            figure_map.append(
                {
                    "slide": slide_num,
                    "name": img_path.stem,
                    "file": str(img_path.relative_to(SLIDES_DIR)),
                    "source": str(spec["source_file"]),
                    "line": int(spec["source_line"]),
                }
            )

    # Literal filenames kept here so Sidenote discovers voice_update.pptx beside voice_update.pdf.
    out_pptx = SLIDES_DIR / "voice_update.pptx"
    out_pdf = SLIDES_DIR / "voice_update.pdf"
    out_figmap = SLIDES_DIR / "voice_update.figures.json"

    tmp_pptx = SLIDES_DIR / f".voice_update.{os.getpid()}.tmp.pptx"
    prs.save(str(tmp_pptx))
    os.replace(tmp_pptx, out_pptx)
    _render_pdf_deck(slide_specs, out_pdf)

    tmp_map = SLIDES_DIR / f".voice_update.{os.getpid()}.tmp.json"
    tmp_map.write_text(
        json.dumps({"version": 1, "figures": figure_map}, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_map, out_figmap)
    print(f"Built Sidenote deck ({len(slide_specs)} slides): {out_pptx} and {out_pdf}")
    return out_pptx, out_pdf


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Sidenote-ready Voice research deck."
    )
    parser.add_argument(
        "--force-figs",
        action="store_true",
        default=os.environ.get("FORCE_FIGS") == "1",
        help="Force redrawing all figures even when cached PNGs are up to date.",
    )
    args = parser.parse_args()
    build_deck(force_figs=args.force_figs)


if __name__ == "__main__":
    main()
