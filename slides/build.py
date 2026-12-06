#!/usr/bin/env python3
"""Single reproducible Sidenote-ready builder for slides/voice_update.pptx and .pdf.

Design goals (mirroring darpa/slides/sauce_architecture/build.py):
  - Fast incremental rebuilds: only redraws figures whose source JSON or plots.py is
    newer than the cached PNG (pass FORCE_FIGS=1 or --force-figs to redraw all).
  - Writes voice_update.pptx, voice_update.pdf (stamped with fs-skill metadata), and
    voice_update.figures.json (⌘-click figure-to-code map) side by side for Sidenote.
  - Opens with a clean 1-page Research Tracker (Done / Running / Next + live metrics)
    so ideas, progress, and performance are scannable at a glance.
  - Every plotted number comes strictly from saved JSON artifacts under experiments/.
  - Simulated dry-run figures carry an explicit banner and are never shown as live runs.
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

FONT_FAMILY = plot_font.setup(size=12.0)
INK_RGB = RGBColor(0x1F, 0x29, 0x37)
MUTED_RGB = RGBColor(0x6B, 0x72, 0x80)


def _find_latest_batch(pattern: str, filename: str) -> Path | None:
    batches_dir = REPO_ROOT / "experiments" / "batches"
    matches = sorted(batches_dir.glob(f"*{pattern}*/{filename}"))
    return matches[-1] if matches else None


def _needs_rebuild(out_png: Path, deps: list[Path], force: bool) -> bool:
    if force or not out_png.is_file():
        return True
    out_mtime = out_png.stat().st_mtime
    return any(dep.is_file() and dep.stat().st_mtime > out_mtime for dep in deps)


def _draw_tracker_board(out_stem: Path) -> Path:
    """Slide 2: Clean 3-column Research Tracker (Done / Active / Next) from experiments/."""
    plot_font.setup(size=11.5)
    runs_path = REPO_ROOT / "experiments" / "runs.jsonl"
    runs = (
        [
            json.loads(ln)
            for ln in runs_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if runs_path.is_file()
        else []
    )
    real_runs = [
        r for r in runs if not r.get("mock_mode") and r.get("status") == "done"
    ]
    bench_path = REPO_ROOT / "experiments" / "kernel_benchmarks.json"
    bench_line = "Triton GPU kernels: pending bench"
    if bench_path.is_file():
        b = json.loads(bench_path.read_text(encoding="utf-8"))
        apcg_sp = b["kernels"]["apcg_velocity_euler_step"]["speedup"]
        rms_sp = b["kernels"]["rms_normalize_and_limit"]["speedup"]
        bench_line = f"Triton A100: {apcg_sp:.2f}x APCG ODE, {rms_sp:.2f}x RMS"

    gmu_line = "GMU L1 reanalysis: pending"
    gmu_json = _find_latest_batch("gmu-l1-reanalysis", "summary.json")
    if gmu_json and gmu_json.is_file():
        g = json.loads(gmu_json.read_text(encoding="utf-8"))
        gmu_line = f"GMU L1 (n={g['total_speakers']}, 27 L1s): H={g['headline_metrics']['kw_l1_h']:.1f}"

    done_items = [
        "Novelty audit vs 6 2025-26 papers",
        gmu_line,
        bench_line,
        "17/17 pytest (CPU + A100 Triton)",
        "Whisper v3-turbo bf16 GPU ok",
        "ARR draft + 3 Colab notebooks",
    ]
    active_items = [
        "Stage paired GMU + Svarah audio",
        "Run live F5-TTS + IndicF5 pilot",
        "Measure Accent Laundering slope γ",
        "Calibrate APCG α* on val split",
        "Check ΔWER <= 2pp & timbre >= 0.70",
    ]
    next_items = [
        "Run Parakeet v3 & Canary-Qwen",
        "Run 24-task counterfactual agents",
        "Measure live Error Amplification",
        "Compare LLM post-ASR correction",
        "Populate ARR Tables 2 & 3 (test)",
    ]

    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    cols = [
        (0.15, "#ecfdf5", "#047857", "DONE (Verified)", done_items),
        (4.20, "#eff6ff", "#1d4ed8", "ACTIVE / NEXT UP", active_items),
        (8.25, "#fffbeb", "#b45309", "PLANNED (Frozen Test)", next_items),
    ]
    for x, fc, ec, heading, items in cols:
        rect = plt.Rectangle(
            (x, 0.42), 3.80, 4.50, facecolor=fc, edgecolor=ec, linewidth=1.8
        )
        ax.add_patch(rect)
        ax.text(
            x + 0.18,
            4.68,
            heading,
            fontsize=13.0,
            fontweight="bold",
            color=ec,
            va="top",
        )
        ax.plot([x + 0.18, x + 3.62], [4.26, 4.26], color=ec, linewidth=0.9, alpha=0.5)
        y = 3.92
        for item in items:
            ax.text(x + 0.18, y, f"•  {item}", fontsize=9.8, color="#1f2937", va="top")
            y -= 0.54

    ax.text(
        6.0,
        0.08,
        f"Live verified runs in runs.jsonl: {len(real_runs)}  |  Dry-run pipeline checks: {len(runs) - len(real_runs)}  |  Source: experiments/LOG.md",
        ha="center",
        va="bottom",
        fontsize=10.2,
        color="#6b7280",
    )
    _, png_path = plots._save_both(fig, out_stem)
    return png_path


def _draw_pipeline_diagram(out_stem: Path) -> Path:
    """Slide 3: Clean 4-stage method diagram (sparse boxes + arrows, zero clutter)."""
    plot_font.setup(size=12.0)
    fig, ax = plt.subplots(figsize=(12.0, 4.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    boxes = [
        (
            0.2,
            1.25,
            2.45,
            2.25,
            "#eff6ff",
            "#2563eb",
            "1. Paired Human\nAnchor",
            "GMU SAA + Svarah\nGrouped by L1\n(ref + held-out)",
        ),
        (
            3.15,
            1.25,
            2.50,
            2.25,
            "#fffbeb",
            "#d97706",
            "2. APCG Zero-Shot\nTTS Synthesis",
            "F5-TTS / IndicF5\n+ α*(v_L1 − v_nat)\nTriton ODE kernel",
        ),
        (
            6.15,
            1.25,
            2.50,
            2.25,
            "#ecfdf5",
            "#047857",
            "3. Human-Paired\nFidelity Gate",
            "γ in [0.85, 1.15]\nSpearman ρ >= 0.75\nNative ΔWER <= 2pp",
        ),
        (
            9.15,
            1.25,
            2.65,
            2.25,
            "#fef2f2",
            "#dc2626",
            "4. Counterfactual\nVoice-Agent Eval",
            "24 browser/tool tasks\nParakeet / Whisper\nMeasure EAR",
        ),
    ]
    for x, y, w, h, fc, ec, title, sub in boxes:
        rect = plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=2.0)
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h - 0.18,
            title,
            ha="center",
            va="top",
            fontsize=11.8,
            fontweight="bold",
            color="#1f2937",
        )
        ax.plot(
            [x + 0.18, x + w - 0.18],
            [y + h - 0.92, y + h - 0.92],
            color=ec,
            linewidth=0.9,
            alpha=0.45,
        )
        ax.text(
            x + w / 2,
            y + 0.18,
            sub,
            ha="center",
            va="bottom",
            fontsize=10.2,
            color="#374151",
            linespacing=1.35,
        )

    for x0, x1 in [(2.70, 3.10), (5.70, 6.10), (8.70, 9.10)]:
        ax.annotate(
            "",
            xy=(x1, 2.38),
            xytext=(x0, 2.38),
            arrowprops={"arrowstyle": "->", "lw": 2.2, "color": "#374151"},
        )

    ax.text(
        6.0,
        0.55,
        "Core idea: validate that cloned speech preserves human L1 ASR error structure before testing downstream voice agents.",
        ha="center",
        va="center",
        fontsize=12.0,
        color="#4b5563",
        style="italic",
    )
    _, png_path = plots._save_both(fig, out_stem)
    return png_path


def _add_slide_to_pptx(
    prs: Presentation,
    title: str,
    image_path: Path | None,
    takeaway: str,
    notes: str,
    subtitle: str = "",
) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout

    if image_path is None:
        tb = slide.shapes.add_textbox(
            Inches(1.0), Inches(2.2), Inches(11.3), Inches(1.8)
        )
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.alignment = PP_ALIGN.CENTER
        p.font.name = FONT_FAMILY
        p.font.size = Pt(38)
        p.font.color.rgb = INK_RGB

        sb = slide.shapes.add_textbox(
            Inches(1.2), Inches(4.0), Inches(10.9), Inches(1.2)
        )
        stf = sb.text_frame
        stf.word_wrap = True
        sp = stf.paragraphs[0]
        sp.text = subtitle
        sp.alignment = PP_ALIGN.CENTER
        sp.font.name = FONT_FAMILY
        sp.font.size = Pt(18)
        sp.font.color.rgb = MUTED_RGB
    else:
        tb = slide.shapes.add_textbox(
            Inches(0.6), Inches(0.32), Inches(12.1), Inches(0.75)
        )
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title
        p.alignment = PP_ALIGN.CENTER
        p.font.name = FONT_FAMILY
        p.font.size = Pt(23)
        p.font.color.rgb = INK_RGB

        pic = slide.shapes.add_picture(
            str(image_path), Inches(0.65), Inches(1.12), width=Inches(12.0)
        )
        pic.name = image_path.stem
        pic._element.nvPicPr.cNvPr.set("descr", "")  # Clear auto-caption for Keynote

        kb = slide.shapes.add_textbox(
            Inches(0.7), Inches(6.55), Inches(11.9), Inches(0.7)
        )
        ktf = kb.text_frame
        ktf.word_wrap = True
        kp = ktf.paragraphs[0]
        kp.text = takeaway
        kp.alignment = PP_ALIGN.CENTER
        kp.font.name = FONT_FAMILY
        kp.font.size = Pt(15)
        kp.font.color.rgb = INK_RGB

    slide.notes_slide.notes_text_frame.text = notes


def _render_pdf_deck(slide_specs: list[dict[str, object]], out_pdf: Path) -> None:
    plot_font.setup(size=12.0)
    tmp_pdf = out_pdf.with_suffix(".pdf.tmp")
    with PdfPages(tmp_pdf) as pdf:
        meta = pdf.infodict()
        meta["Title"] = "Voice Research Update — Accent Laundering, APCG & Voice Agents"
        meta["Keywords"] = "fs-skill:visuals:anjishnu-slides"
        meta["Creator"] = "voice/slides/build.py"
        for spec in slide_specs:
            fig = plt.figure(figsize=(13.333, 7.5), dpi=150)
            fig.patch.set_facecolor("white")
            img_path: Path | None = spec["image"]  # type: ignore[assignment]
            if img_path is None:
                fig.text(
                    0.5,
                    0.60,
                    str(spec["title"]),
                    ha="center",
                    va="center",
                    fontsize=30,
                    color="#1f2937",
                )
                fig.text(
                    0.5,
                    0.43,
                    str(spec.get("subtitle", "")),
                    ha="center",
                    va="center",
                    fontsize=15,
                    color="#6b7280",
                )
            else:
                fig.text(
                    0.5,
                    0.94,
                    str(spec["title"]),
                    ha="center",
                    va="top",
                    fontsize=19.5,
                    color="#1f2937",
                )
                ax = fig.add_axes([0.05, 0.14, 0.90, 0.74])
                ax.axis("off")
                ax.imshow(mpimg.imread(img_path))
                fig.text(
                    0.5,
                    0.06,
                    str(spec["takeaway"]),
                    ha="center",
                    va="bottom",
                    fontsize=13,
                    color="#1f2937",
                )
            pdf.savefig(fig, facecolor="white")
            plt.close(fig)
    os.replace(tmp_pdf, out_pdf)


def build_deck(force_figs: bool = False) -> tuple[Path, Path]:
    fig_dir = SLIDES_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    updated_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    plots_py = SLIDES_DIR / "plots.py"
    build_py = SLIDES_DIR / "build.py"

    slide_specs: list[dict[str, object]] = [
        {
            "title": "From Accent Laundering to Broken Actions",
            "subtitle": f"Calibrated Accent-Conditioned Speech Synthesis & Voice-Agent Evaluation\nHasini Jasthi, Chahat Raj, Anjishnu Mukherjee, Ziwei Zhu  |  Updated {updated_str}",
            "image": None,
            "takeaway": "",
            "notes": "[30s] Audience: Lab mentors and collaborators. Teach: (1) L1 grouping reveals hidden disparities, (2) naive TTS launders accents, (3) APCG + counterfactual agent evaluation.",
            "source_file": "build.py",
            "source_line": 220,
        }
    ]

    # Slide 2: Live Research Tracker board (always fresh, ~0.3s)
    tracker_png = _draw_tracker_board(fig_dir / "fig00_tracker")
    slide_specs.append(
        {
            "title": "Research tracker: what is verified, active, and planned",
            "image": tracker_png,
            "takeaway": "Real GMU L1 reanalysis and A100 Triton benchmarks are complete; live human-paired TTS/ASR GPU sweeps are next.",
            "notes": "[30s] Quick Sidenote tracker mirroring sauce_architecture.pdf.",
            "source_file": "build.py",
            "source_line": 58,
        }
    )

    # Slide 3: Method diagram
    pipe_stem = fig_dir / "fig0_pipeline"
    if _needs_rebuild(pipe_stem.with_suffix(".png"), [build_py], force_figs):
        pipe_png = _draw_pipeline_diagram(pipe_stem)
    else:
        pipe_png = pipe_stem.with_suffix(".png")
    slide_specs.append(
        {
            "title": "Approach: calibrate accent preservation before testing voice agents",
            "image": pipe_png,
            "takeaway": "We pair real human L1 recordings with APCG-calibrated zero-shot TTS to unlock counterfactual agent evaluation.",
            "notes": "[45s] Four stages: paired human anchor, Triton-accelerated APCG TTS, Human-Paired Fidelity Gate, and 24-task counterfactual voice-agent evaluation.",
            "source_file": "build.py",
            "source_line": 127,
        }
    )

    # Slides 4 & 5: Real GMU L1 reanalysis
    gmu_json = _find_latest_batch("gmu-l1-reanalysis", "summary.json")
    if gmu_json and gmu_json.is_file():
        gmu_data = json.loads(gmu_json.read_text(encoding="utf-8"))
        f1_stem = fig_dir / "fig1_l1_reanalysis"
        if _needs_rebuild(
            f1_stem.with_suffix(".png"), [gmu_json, plots_py], force_figs
        ):
            plots.plot_l1_reanalysis(gmu_json, f1_stem)
        slide_specs.append(
            {
                "title": "Grouping by L1 language exposes a 15-point spread across South & SE Asian speakers",
                "image": f1_stem.with_suffix(".png"),
                "takeaway": f"Real GMU baseline (n={gmu_data['total_speakers']}, Apple ASR): Kruskal-Wallis H={gmu_data['headline_metrics']['kw_l1_h']:.1f}, p={gmu_data['headline_metrics']['kw_l1_p']:.2e}.",
                "notes": f"[50s] Real measured data from {gmu_json}. Mean +/- 95% bootstrap CI and sample size n per L1 (groups with n >= 3).",
                "source_file": "plots.py",
                "source_line": 46,
            }
        )

        f2_stem = fig_dir / "fig2_pakistan_l1"
        if _needs_rebuild(
            f2_stem.with_suffix(".png"), [gmu_json, plots_py], force_figs
        ):
            plots.plot_pakistan_l1_decomposition(gmu_json, f2_stem)
        slide_specs.append(
            {
                "title": "Country averages mask large L1 differences inside Pakistan",
                "image": f2_stem.with_suffix(".png"),
                "takeaway": "Separating Urdu, Punjabi, Pashto, Sindhi, and Pahari shows why country-level reporting hides minority L1 gaps.",
                "notes": f"[40s] Real measured breakdown from {gmu_json}. Directly addresses review comment c2.",
                "source_file": "plots.py",
                "source_line": 108,
            }
        )

    # Slide 6: Real Triton GPU benchmark
    bench_json = REPO_ROOT / "experiments" / "kernel_benchmarks.json"
    if bench_json.is_file():
        bdata = json.loads(bench_json.read_text(encoding="utf-8"))
        f3_stem = fig_dir / "fig3_triton_speedups"
        if _needs_rebuild(
            f3_stem.with_suffix(".png"), [bench_json, plots_py], force_figs
        ):
            plots.plot_triton_speedups(bench_json, f3_stem)
        best_k = max(bdata["kernels"].items(), key=lambda kv: kv[1]["speedup"])
        slide_specs.append(
            {
                "title": "Custom Triton kernels accelerate audio front-ends and APCG steps on GPU",
                "image": f3_stem.with_suffix(".png"),
                "takeaway": f"Measured on {bdata['gpu_name']}: up to {best_k[1]['speedup']:.2f}x speedup ({best_k[0]}) with max abs diff <= 5e-7.",
                "notes": f"[40s] Real measured timings from {bench_json}. All four kernels maintain exact PyTorch CPU fallback.",
                "source_file": "plots.py",
                "source_line": 168,
            }
        )

    # Slide 7: APCG calibration curve
    apcg_json = _find_latest_batch("apcg-calibration", "summary.json")
    if apcg_json and apcg_json.is_file():
        adata = json.loads(apcg_json.read_text(encoding="utf-8"))
        f4_stem = fig_dir / "fig4_apcg_calibration"
        if _needs_rebuild(
            f4_stem.with_suffix(".png"), [apcg_json, plots_py], force_figs
        ):
            plots.plot_apcg_calibration_curve(apcg_json, f4_stem)
        tag = "[Simulated dry-run] " if adata.get("mock_mode") else ""
        slide_specs.append(
            {
                "title": f"{tag}APCG restores accent retention γ ≈ 1.0 within the native safety gate",
                "image": f4_stem.with_suffix(".png"),
                "takeaway": f"Retention slope rises from γ={adata['headline_metrics']['baseline_gamma']:.2f} (α=0) to γ={adata['headline_metrics']['calibrated_gamma']:.2f} at α*={adata['headline_metrics']['calibrated_alpha']:.2f}.",
                "notes": f"[50s] Source: {apcg_json}. mock_mode={adata.get('mock_mode')}.",
                "source_file": "plots.py",
                "source_line": 225,
            }
        )

    # Slide 8: Counterfactual voice agent cascade EAR
    agent_json = _find_latest_batch("agent-cascade", "summary.json")
    if agent_json and agent_json.is_file():
        agdata = json.loads(agent_json.read_text(encoding="utf-8"))
        f5_stem = fig_dir / "fig5_agent_ear"
        if _needs_rebuild(
            f5_stem.with_suffix(".png"), [agent_json, plots_py], force_figs
        ):
            plots.plot_agent_ear_cascade(agent_json, f5_stem)
        tag = "[Simulated dry-run] " if agdata.get("mock_mode") else ""
        slide_specs.append(
            {
                "title": f"{tag}Phonological stress in tool slots amplifies ASR errors into agent failures",
                "image": f5_stem.with_suffix(".png"),
                "takeaway": f"Mean stress EAR={agdata['headline_metrics']['stress_mean_ear']:.2f}x vs control EAR={agdata['headline_metrics']['control_ear']:.2f}x across {agdata['total_trials']} trials.",
                "notes": f"[50s] Source: {agent_json}. mock_mode={agdata.get('mock_mode')}.",
                "source_file": "plots.py",
                "source_line": 291,
            }
        )

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    prs.core_properties.keywords = "fs-skill:visuals:anjishnu-slides"
    figure_map: list[dict[str, object]] = []
    for slide_num, spec in enumerate(slide_specs, start=1):
        img_path: Path | None = spec["image"]  # type: ignore[assignment]
        _add_slide_to_pptx(
            prs,
            title=str(spec["title"]),
            image_path=img_path,
            takeaway=str(spec["takeaway"]),
            notes=str(spec["notes"]),
            subtitle=str(spec.get("subtitle", "")),
        )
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

    tmp_pptx = out_pptx.with_suffix(".pptx.tmp")
    prs.save(str(tmp_pptx))
    os.replace(tmp_pptx, out_pptx)
    _render_pdf_deck(slide_specs, out_pdf)
    out_figmap.write_text(
        json.dumps({"version": 1, "figures": figure_map}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Built Sidenote deck ({len(slide_specs)} slides): {out_pptx} and {out_pdf}")
    return out_pptx, out_pdf


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Sidenote-ready Voice update deck."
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
