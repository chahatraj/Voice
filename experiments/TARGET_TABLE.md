# Vision-First Preregistered Target Table

> **[SIMULATED / PREREGISTERED TARGETS — DO NOT CITE AS MEASURED RESULTS]**  
> Every cell marked `[PENDING]` below is a preregistered experimental cell before live GPU execution. Only rows with a non-mock `run_id` from `experiments/runs.jsonl` are real measurements.

## Track A: Accent Laundering & APCG Calibration (Paired Human vs. Cloned Held-Out Speech)

- **Validation split:** Stratified 50% of speakers per L1 (GMU Speech Accent Archive + Svarah).
- **Frozen test split:** Held-out 50% of speakers per L1 (never used to select $\alpha^*$).
- **Hard gates:** Native WER increase $\le +2.0$ pp; Speaker timbre $\text{SIM}_{\text{spk}} \ge 0.70$; Target $\gamma \in [0.85, 1.15]$ and L1 Spearman $\rho \ge 0.75$.

| TTS Condition | ASR Model | Retention Slope $\gamma$ | L1 Spearman $\rho$ | Phonological JSD | Native $\Delta$WER (pp) | Timbre $\text{SIM}_{\text{spk}}$ | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Real Human Held-Out (Upper Bound) | `whisper-large-v3-turbo` | `1.00` (def.) | `1.00` (def.) | `0.000` | `0.00` | `1.00` | Reference |
| F5-TTS Standard CFG ($\alpha = 0.0$) | `whisper-large-v3-turbo` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| F5-TTS AAG Removal ($\alpha = -0.4$, neg. ctrl) | `whisper-large-v3-turbo` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| **F5-TTS APCG Calibrated ($\alpha = \alpha^*$)** | `whisper-large-v3-turbo` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| F5-TTS APCG Over-Corrected ($\alpha \gg \alpha^*$) | `whisper-large-v3-turbo` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| F5-TTS APCG Calibrated ($\alpha = \alpha^*$) | `parakeet-tdt-0.6b-v3` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| F5-TTS APCG Calibrated ($\alpha = \alpha^*$) | `canary-qwen-2.5b` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

## Track B: Counterfactual Spoken Voice-Agent Cascade (32 Tasks = 4 Domains × 8 × L1 Cohort)

Domains: **Clinical** (8, motivated by Kumar et al., 2025), **Legal** (8), **Financial** (8), and **Daily Life / Browser** (8).

| Stress Category | ASR $\Delta$WER (Non-Native vs. Native, pp) | Agent $\Delta$TaskFail (pp) | Error Amplification Ratio (EAR) | Primary Failure Mode |
| --- | --- | --- | --- | --- |
| Control Commands (8 tasks) | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| Coda Consonant Clusters (8 tasks) | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| Dental Fricatives `/θ, ð/` (8 tasks) | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| Acoustic Minimal Pairs (8 tasks) | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
