#!/usr/bin/env python3
"""Single Sidenote-ready builder for slides/voice_update.pptx and slides/voice_update.pdf.

Modeled on darpa/slides/sauce_architecture:
  - Plain, intuitive language understandable with zero extra background.
  - Amazon Ember Display Light titles, soft rounded pastel cards, DARPA-style Model Cards,
    Joshi et al. language grouping, speaker & word counts, and explicit RQ links.
  - 4 clear sections:
      1. Work done by Hasini so far (Slides 2-4)
      2. Proposed research pipeline & 3 RQs (Slides 5-7)
      3. Datasets, concrete examples, & open models (Slides 8-9)
      4. Real results so far (Joshi L1 Model Card) & Proposed Scorecard / Tracker (Slides 10-13)
  - Fast incremental rebuilds with atomic PNG/PDF writes so Sidenote never reads a partial file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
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
MUTED_RGB = RGBColor(0x6B, 0x72, 0x80)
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
            Inches(0.85), Inches(1.85), Inches(9.5), Inches(1.9)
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
            Inches(0.85), Inches(3.75), Inches(9.8), Inches(0.9)
        )
        stf = sb.text_frame
        stf.word_wrap = True
        sp = stf.paragraphs[0]
        sp.text = str(spec.get("subtitle", ""))
        sp.alignment = PP_ALIGN.LEFT
        sp.font.name = BODY_FONT
        sp.font.size = Pt(18)
        sp.font.color.rgb = MUTED_RGB

        ab = slide.shapes.add_textbox(
            Inches(0.85), Inches(5.65), Inches(7.2), Inches(1.1)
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
            Inches(0.55), Inches(0.32), Inches(12.2), Inches(0.80)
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
            str(img_path), Inches(0.65), Inches(1.14), width=Inches(12.0)
        )
        pic.name = img_path.stem
        pic._element.nvPicPr.cNvPr.set("descr", "")

        takeaway = str(spec.get("takeaway", ""))
        if takeaway:
            kb = slide.shapes.add_textbox(
                Inches(0.75), Inches(6.60), Inches(11.8), Inches(0.55)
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
        meta["Title"] = "Testing Voice Assistants Across Accents with Controlled Speech"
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
                    fontsize=33,
                    fontfamily=TITLE_FONT,
                    fontweight="light",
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
                    color="#6b7280",
                )
                fig.text(
                    0.065,
                    0.22,
                    str(spec.get("authors", "")),
                    ha="left",
                    va="top",
                    fontsize=14,
                    fontfamily=BODY_FONT,
                    color="#6b7280",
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
                    fontsize=21.0,
                    fontfamily=TITLE_FONT,
                    fontweight="light",
                    color="#1f2937",
                )
                ax = fig.add_axes([0.04, 0.125, 0.92, 0.76])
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
                        fontsize=12.8,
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
                    color="#6b7280",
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
            "title": "Testing Voice Assistants Across\nAccents with Controlled Speech",
            "subtitle": f"From Hasini's accent-bias study to controlled voice-agent testing  ·  Updated {updated_str}",
            "authors": "Hasini Jasthi (TJHSST)\nChahat Raj, Anjishnu Mukherjee, Ziwei Zhu\nGeorge Mason University",
            "image": None,
            "takeaway": "",
            "notes": "[30s] Audience: Mentors, collaborators, and Hasini.",
            "source_file": "build.py",
            "source_line": 175,
        },
        # --- SECTION 1: WORK DONE BY HASINI SO FAR ---
        {
            "title": "Work so far: Hasini's 4-system model card (331 speakers, 22,839 words)",
            "image": _ensure(
                "s02_hasini_model_card", plots.draw_hasini_model_card, [plots_py]
            ),
            "takeaway": "Native speakers scored highest on all 4 systems; non-native accuracy varied by 10–21 points across countries.",
            "notes": "[50s] Real numbers from overleaf/main.tex Table 1.1. Bordered pill highlights the single best system per row.",
            "source_file": "plots.py",
            "source_line": 107,
        },
        {
            "title": 'Work so far: Errors cluster on ending consonant clusters and "th" sounds',
            "image": _ensure(
                "s03_hasini_findings", plots.draw_hasini_findings, [plots_py]
            ),
            "takeaway": "Specific missing L1 sounds explain word failures better than language resource class alone.",
            "notes": "[45s] Real GEE and Joshi resource-class results from overleaf/main.tex.",
            "source_file": "plots.py",
            "source_line": 182,
        },
        {
            "title": "Why we need the next step: one reading passage cannot test voice assistants",
            "image": _ensure("s04_why_next", plots.draw_why_go_further, [plots_py]),
            "takeaway": "To test real voice-assistant commands across accents, we need full control over what each speaker says.",
            "notes": "[35s] Bridges Hasini's completed study to our proposed research pipeline.",
            "source_file": "plots.py",
            "source_line": 236,
        },
        # --- SECTION 2: PROPOSED RESEARCH PIPELINE & 3 RQs ---
        {
            "title": "Our idea: generate accented speech for any voice command we want",
            "image": _ensure(
                "s05_worked_pipeline", plots.draw_worked_pipeline, [plots_py]
            ),
            "takeaway": "Conditioning speech generation on real accented voices lets us test identical assistant commands across accents.",
            "notes": "[50s] Concrete worked example mirroring sauce_architecture p.2.",
            "source_file": "plots.py",
            "source_line": 276,
        },
        {
            "title": "The catch: default voice cloners quietly soften accents, hiding real errors",
            "image": _ensure(
                "s06_accent_softening",
                plots.draw_accent_softening_and_check,
                [plots_py],
            ),
            "takeaway": "We check and calibrate accent strength on real human recordings before generating downstream tasks.",
            "notes": "[50s] Plain explanation of Accent Laundering and our Human-Paired Calibration fix.",
            "source_file": "plots.py",
            "source_line": 333,
        },
        {
            "title": "Three research questions guiding this project",
            "image": _ensure("s07_three_rqs", plots.draw_three_rqs, [plots_py]),
            "takeaway": "RQ1 explains human disparities, RQ2 validates faithful accent synthesis, and RQ3 measures real voice-agent failures.",
            "notes": "[40s] One clean slide with our three core research questions.",
            "source_file": "plots.py",
            "source_line": 382,
        },
        # --- SECTION 3: DATASETS, EXAMPLES, & OPEN MODELS ---
        {
            "title": "Datasets across Joshi tiers and concrete voice commands we test",
            "image": _ensure(
                "s08_datasets_examples", plots.draw_datasets_and_examples, [plots_py]
            ),
            "takeaway": "Real human corpora anchor each accent; 24 structured tasks hold exact commands constant across all groups.",
            "notes": "[45s] Shows GMU Archive, Svarah, IWSLT Radio and 4 concrete task categories.",
            "source_file": "plots.py",
            "source_line": 428,
        },
        {
            "title": "Open local models across every stage of the pipeline",
            "image": _ensure("s09_models_stack", plots.draw_models_stack, [plots_py]),
            "takeaway": "Using open local models (NVIDIA Nemotron/Parakeet, F5-TTS, IndicF5, Whisper, Qwen3) keeps every result reproducible.",
            "notes": "[45s] Clean 4-column model lineup covering TTS, voice/accent check, ASR, and voice agent.",
            "source_file": "plots.py",
            "source_line": 465,
        },
    ]

    # --- SECTION 4: REAL RESULTS (JOSHI MODEL CARD) & PROPOSED EVALUATION CARD ---
    if gmu_json and gmu_json.is_file():
        slide_specs.append(
            {
                "title": "Results: First-language model card grouped by Joshi resource class",
                "image": _ensure(
                    "s10_l1_joshi_card",
                    lambda stem: plots.draw_l1_joshi_model_card(gmu_json, stem),
                    [gmu_json, plots_py],
                ),
                "takeaway": "Accuracy varies by 11+ points across first languages even within higher-resource Joshi classes.",
                "notes": f"[55s] Real GMU reanalysis ({gmu_json}) grouped by Joshi et al. (2020) classes 0-5.",
                "source_file": "plots.py",
                "source_line": 537,
            }
        )
        slide_specs.append(
            {
                "title": "Results: Pakistan's single average hides 8 different first languages",
                "image": _ensure(
                    "s11_pakistan_l1",
                    lambda stem: plots.plot_pakistan_l1_decomposition(gmu_json, stem),
                    [gmu_json, plots_py],
                ),
                "takeaway": "Separating Urdu, Punjabi, Pashto, and Sindhi shows why country averages mask minority language gaps.",
                "notes": f"[40s] Real breakdown of Pakistan (n=33) from {gmu_json}.",
                "source_file": "plots.py",
                "source_line": 635,
            }
        )

    slide_specs.append(
        {
            "title": "Proposed evaluation model card: consistent tracking for RQ2 and RQ3",
            "image": _ensure(
                "s12_proposed_card", plots.draw_proposed_eval_model_card, [plots_py]
            ),
            "takeaway": "Every proposed speech generator and ASR model is evaluated on the same speakers, Joshi tiers, and 24 commands.",
            "notes": "[45s] Consistent DARPA-style model card ready to receive live GPU results.",
            "source_file": "plots.py",
            "source_line": 686,
        }
    )

    tracker_deps = [plots_py] + ([gmu_json] if gmu_json else [])
    slide_specs.append(
        {
            "title": "Research progress and next milestones",
            "image": _ensure(
                "s13_progress_tracker",
                lambda stem: plots.draw_research_progress_tracker(gmu_json, stem),
                tracker_deps,
            ),
            "takeaway": "Hasini's baseline and our Joshi first-language analysis are complete; live paired audio and TTS/ASR runs are next.",
            "notes": "[35s] Plain research progress tracker.",
            "source_file": "plots.py",
            "source_line": 747,
        }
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
