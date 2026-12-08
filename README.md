# Voice: Controlled Accent-Conditioned Speech Synthesis & Voice-Agent Evaluation

A modular, Triton-accelerated research library, recipe framework, Sidenote-ready slide tracker, Marin open research log, and ACL ARR paper scaffold studying **Accent Laundering** in zero-shot speech synthesis, **Calibrated Accent-Preserving Contrastive Guidance (APCG)**, and **Counterfactual Downstream Voice-Agent Evaluation** across South and Southeast Asian L1 English accents.

- **Editable FigJam Architecture Diagram:** [Voice Research Pipeline — Accent Laundering, APCG Calibration & Agent Cascade](https://www.figma.com/board/lEDuSQKZjshxlf1G1boZ1L)
- **Live Sidenote Research Deck:** `slides/voice_update.pdf` (auto-rebuilds via `bash slides/build_fast.sh`)
- **Presentable Open Research Log:** `experiments/report.html` (generated from `experiments/LOG.md` & `experiments/runs.jsonl`)
- **Novelty Audit & Formulation:** [docs/NOVELTY_AND_RESEARCH_PLAN.md](docs/NOVELTY_AND_RESEARCH_PLAN.md)
- **Hopper & Collaboration Setup:** [SETUP.md](SETUP.md)

## Core Research Question

1. **Accent Laundering ($\gamma < 1$):** Do zero-shot TTS models conditioned on accented human speech preserve real L1 ASR failure rates and phonological error profiles, or do they normalize non-native accents toward standard English while keeping speaker timbre high?
2. **Calibrated Preservation (APCG):** Can inference-time contrastive accent guidance calibrated on paired human recordings ($\gamma(\alpha^*) \approx 1.0$) restore L1 phonological fidelity under hard native-intelligibility and timbre gates?
3. **Phoneme-to-Action Error Amplification ($\text{EAR}$):** Holding task content constant across L1 accents, when do small ASR word-error gaps amplify into catastrophic downstream browser/tool-calling agent failures?

## Verified Baseline & Systems Highlights (2026-12-06)

- **Real GMU 331-Speaker L1 Reanalysis (`27 L1s`):** Grouping by canonical L1 language instead of 7 countries raises Kruskal-Wallis variation to $H = 54.61$ ($p = 2.08 \times 10^{-6}$), exposes 8 distinct L1s inside Pakistan alone, and shows coda consonant clusters account for 22.4% of non-native errors vs. 12.7% native.
- **Custom Triton GPU Kernels (NVIDIA A100-SXM4-80GB):** **4.41×** speedup on the fused APCG flow-matching ODE Euler step and **3.63×** speedup on fused RMS normalization + peak limiting with IEEE FP32 parity (`max_abs_diff <= 4.8e-7`) and exact CPU fallbacks.
- **Test & GPU Smoke Verification:** 17/17 `pytest` tests pass (including CUDA Triton parity), `black --check` passes across all 40 Python files, and `openai/whisper-large-v3-turbo` bf16 + SDPA loads cleanly on Hopper GPUs.

## Repository Layout

| Folder | Responsibility |
| --- | --- |
| `src/voice/` | Core scientific library: Triton-optimized audio/embedding kernels, local TTS/ASR model loaders, L1 phonological taxonomy, fidelity metrics, deterministic agent evaluator, and recipe runner. |
| `configs/` | Declarative YAML experiment recipes (`base.yaml` + per-recipe overrides). |
| `experiments/` | Marin-style append-only open research log (`LOG.md`, `BEST.md`, `TARGET_TABLE.md`, `runs.jsonl`, `report.html`, `batches/`). |
| `slides/` | Sidenote-ready Sophie-Wang / Anjishnu update deck (`build.py`, `build_fast.sh`, `plots.py`, `voice_update.pdf`, `voice_update.pptx`, `voice_update.figures.json`). |
| `paper_draft/` | Git-tracked ACL ARR LaTeX draft synced locally to `OVERLEAF_2` (`paper/`, ignored by Git) via `scripts/sync_paper.sh`. Hasini's `overleaf/` stays separate and untouched. |
| `notebooks/` | `meetings/`: one Colab notebook per meeting for Hasini (plan in [docs/HASINI_MEETINGS.md](docs/HASINI_MEETINGS.md)). `01-03`: earlier walkthroughs (02 and 03 run in mock mode). |
| `scripts/` | Thin entrypoints: `run_recipe.py`, `bench_kernels.py`, `submit_slurm.sh`, `render_research_log.py`, `sync_paper.sh`. |
| `tests/` | Unit, CUDA Triton parity, statistical, and end-to-end offline recipe tests. |
| `docs/` | Full 2025–2026 literature/novelty audit and research plan. |

## Branch Workflow (Closed Group — No PRs Needed)

Develop on your personal branch (`dev-iamshnoo`, `dev-chahat`, `dev-hasini`), verify `pytest` via Slurm, and merge directly into `main`:
```bash
git checkout -b dev-chahat origin/main
# ... edit & test ...
git push -u origin dev-chahat
git checkout main && git pull origin main && git merge --no-ff dev-chahat && git push origin main
```
See [SETUP.md](SETUP.md) for independent Hopper setup, `OVERLEAF_2` linking (`bash scripts/sync_paper.sh clone`), and Sidenote live slide refresh.
