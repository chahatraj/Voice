# Open Research Log (Append-Only)

Follows Marin open-lab logging conventions: every dated entry answers four questions
(**What changed**, **What was measured**, **Confidence**, **What comes next**). Never
rewrite historical entries; append corrections with a new dated entry. Machine-readable
metrics live in `experiments/runs.jsonl`.

---

## 2026-12-06 (Entry 1) — Project Initialization, Novelty Audit, & Core Library

- **What changed:**
  - Audited 2025–2026 literature (*Srivastava et al. EMNLP 2026*, *VoiceAgentBench*, *WildASR / Back to Basics*, *Yang et al. SLT 2026*, *Cho & Lee AAG 2026*, *Halychanskyi et al. ICML-W 2026*).
  - Formulated the core research contribution in `docs/NOVELTY_AND_RESEARCH_PLAN.md`: quantifying **Accent Laundering ($\gamma < 1$)** in zero-shot TTS benchmarks, introducing **Calibrated Accent-Preserving Contrastive Guidance (APCG)** with data-derived $\alpha^*$ solving $\gamma(\alpha^*) \approx 1.0$, and measuring **Phoneme-to-Action Error Amplification ($\text{EAR}$)** in counterfactual spoken browser/tool-calling agents.
  - Built the modular `src/voice/` library with four custom Triton GPU kernels (`rms_normalize_and_limit`, `power_to_log_mel`, `apcg_velocity_euler_step`, `batched_cosine_similarity`), L1-grouped taxonomy, 24-task deterministic voice-agent evaluator, and declarative YAML recipe runner.
  - Submitted `src/setup_env.slurm` (Hopper Slurm job `4294623`) to build `voice/venv` with canonical cache routing under `/scratch/$USER/cache/`.
- **What was measured:**
  - Verified HuggingFace open availability (`gated=False`) for `nvidia/parakeet-tdt-0.6b-v3`, `nvidia/nemotron-speech-streaming-en-0.6b`, `nvidia/canary-qwen-2.5b`, `openai/whisper-large-v3-turbo`, `Qwen/Qwen3-ASR-1.7B`, `SWivid/F5-TTS`, `Qwen/Qwen3-TTS-12Hz-1.7B-Base`, `speechbrain/spkrec-ecapa-voxceleb`, and `Jzuluaga/accent-id-commonaccent_ecapa`.
- **Confidence:** High on literature novelty and architecture modularity; empirical hypotheses (H1 Accent Laundering slope $\gamma < 1$, H2 slot-level $\text{EAR} > 2$) remain untested until live GPU runs finish.
- **What comes next:**
  1. Run Recipe 0 (`gmu_l1_reanalysis`) on Hasini's real 331-speaker GMU baseline CSV grouped by L1 language with 95% bootstrap CIs.
  2. Verify all 17 tests including CUDA Triton parity + real GPU kernel benchmarks + live Whisper GPU load.

---

## 2026-12-06 (Entry 2) — Real GMU L1 Reanalysis, A100 Triton Benchmarks, & Sidenote Deck

- **What changed:**
  - Fixed Triton Ampere TF32 drift by adding `input_precision="ieee"` in `tl.dot` (`audio_ops.py`, `metrics_ops.py`) and fixed a parenthesis bug in `DeterministicMockASRBackend` native over-correction penalty.
  - Cloned `OVERLEAF_2` (`6b15ed4c8359d5ba112c50f1`) locally into `paper/` (push disabled) and mirrored the ACL ARR scaffold in `paper_draft/` + `scripts/sync_paper.sh` so collaborators stay synced across Git, slides, and Overleaf_2 while leaving Hasini's `overleaf/` untouched.
  - Upgraded `slides/` to Sidenote-ready fast incremental builds (`slides/build_fast.sh`, `slides/voice_update.figures.json`, `.vscode/settings.json` Sidenote rule, Research Tracker board modeled on `darpa/slides/sauce_architecture`).
- **What was measured:**
  - **Real GMU 331-speaker L1 Reanalysis (`20261206T232107Z_gmu_l1_reanalysis_231bfd_s42`):**
    - 90 native (96.7%, 95% CI [95.7, 97.6]) vs 241 non-native (92.3%) across **27 distinct L1 languages**; Mann-Whitney $U = 15487.5$, rank-biserial $r = 0.43$, $p = 1.58 \times 10^{-9}$.
    - L1 grouping ($n \ge 3$, 16 groups) yields Kruskal-Wallis **$H = 54.61, p = 2.08 \times 10^{-6}$** (stronger than country-level $H = 46.65$).
    - Inside Pakistan ($n = 33$), 8 distinct L1s span Urdu (95.5%, $n=22$), Punjabi (92.8%, $n=4$), and Sindhi (91.3%, $n=1$).
    - Non-native word errors concentrate on coda consonant clusters (**22.4%** vs **12.7%** native) and dental fricatives (**13.5%** vs **8.7%** native).
  - **Real GPU Triton Kernel Benchmarks (`experiments/kernel_benchmarks.json`, A100-SXM4-80GB MIG `1g.10gb`, Slurm `4295004`):**
    - `apcg_velocity_euler_step` `[16, 1024, 100]`: `0.6391 ms` → `0.1450 ms` (**4.41× speedup**, `max_abs_diff = 4.77e-7`).
    - `rms_normalize_and_limit` `[32, 160000]`: `1.0671 ms` → `0.2938 ms` (**3.63× speedup**, `max_abs_diff = 1.79e-7`).
    - `power_to_log_mel` `[32, 201, 1000]`: `0.9377 ms` → `0.8912 ms` (**1.05× speedup**, `max_abs_diff = 0.0`).
    - `batched_cosine_similarity` `[512, 192]`: `0.1304 ms` → `0.2133 ms` (`0.61×`, cuBLAS faster at small `[512, 192]`; `max_abs_diff = 2.24e-7`).
  - **Verification:** `pytest -v` passed **17/17** (including CUDA Triton numerical parity); `black --check` passed on all 40 files; live `openai/whisper-large-v3-turbo` bf16 + SDPA GPU smoke test succeeded on `contrib-gpuq`.
  - **Pipeline Dry-Run (`mock_mode=True`, NOT scientific evidence):** Verified end-to-end artifacts for `pilot_fidelity`, `apcg_calibration`, and `agent_cascade`.
- **Confidence:** High on all real GMU L1 measurements, Triton A100 speedups, and software verification. Live human-paired TTS/ASR measurements remain pending staging of raw paired GMU + Svarah audio files.
- **What comes next:**
  1. Stage paired GMU Speech Accent Archive + `ai4bharat/Svarah` audio clips into `data/raw/` via Slurm.
  2. Run live GPU Track A (`pilot_fidelity` + `apcg_calibration`) across `F5-TTS`, `IndicF5`, `Whisper-v3-turbo`, and `Parakeet-TDT-v3`.
  3. Run live GPU Track B (`agent_cascade`) with fidelity-gated $\alpha^*$ and populate ARR Tables 2 & 3.
