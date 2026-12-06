# Current Best Settings (`BEST.md`)

Only **confirmed, non-mock** evaluation runs enter this table. Every score references its
`run_id` in `experiments/runs.jsonl` and its saved evaluation artifact.

| Measure | Current Best | Run ID | Notes |
| --- | --- | --- | --- |
| GMU L1 Reanalysis (Apple baseline, $n=331$, 27 L1s) | Native 96.7% vs Non-Native 92.3% (KW $H=54.61, p=2.08 \times 10^{-6}$) | `20261206T232107Z_gmu_l1_reanalysis_231bfd_s42` | Real human data; 22.4% vs 12.7% coda-cluster error share |
| Triton GPU Kernel Speedup (A100-SXM4-80GB) | **4.41×** (`apcg_velocity_euler_step`), **3.63×** (`rms_normalize_and_limit`) | `experiments/kernel_benchmarks.json` | IEEE FP32 parity (`max_abs_diff <= 4.8e-7`); 17/17 pytest pass |
| Live Local ASR GPU Stack (`whisper-large-v3-turbo`) | Verified bf16 + SDPA on A100 MIG `1g.10gb` | Slurm `4295004` | 587/587 weights loaded in <1s; ready for paired human runs |
| Accent Fidelity Retention Slope ($\gamma$, target $1.00 \pm 0.15$) | *Pending live human audio GPU run* | — | Dry-run pipeline verified (`mock_mode=True` only) |
| Counterfactual Agent Cascade (Stress vs. Control EAR) | *Pending live fidelity-gated GPU run* | — | Dry-run pipeline verified (`mock_mode=True` only) |
