# Setup & Collaboration Guide (Hopper Cluster, Local GPU, and Google Colab)

This guide enables collaborators (**Chahat, Hasini, Anjishnu, Ziwei**) to clone the repository independently on Hopper (or any GPU machine / Colab), reproduce `voice/venv`, run recipes, refresh the Sidenote slide deck, and push updates cleanly without breaking `main`.

---

## 1. Git Branch Workflow (Closed Group Project — No PRs Needed)

To avoid breaking `main` while iterating fast in parallel:
- **Never commit directly to `main`** during active development.
- Each collaborator develops on their own personal branch:
  - Anjishnu: `dev-iamshnoo`
  - Chahat: `dev-chahat`
  - Hasini: `dev-hasini`
- Once your tests pass (`pytest` and `black --check`), merge directly into `main` and push (no pull requests required):

```bash
# First-time branch setup (example for Chahat)
git clone https://github.com/chahatraj/Voice.git /scratch/$USER/voice
cd /scratch/$USER/voice
git checkout -b dev-chahat origin/main

# Daily iteration loop
git pull origin main
# ... make edits, run pytest via Slurm ...
git add <files>
git commit -m "feat: add Parakeet v3 fidelity recipe"
git push -u origin dev-chahat

# When clean and tested, merge directly into main
git checkout main
git pull origin main
git merge --no-ff dev-chahat
git push origin main
git checkout dev-chahat
```

> **Strict Git Hygiene Rules:**
> - `.agents/` (private notes, `.env` API tokens, Slurm logs) is ignored by `.gitignore` and must **never** be committed.
> - `venv/`, `overleaf/` (Hasini's paper), `paper/` (`OVERLEAF_2` ARR paper), raw audio (`*.wav`, `*.mp3`), checkpoints, and licensed fonts (`*.ttf`, `*.otf`) stay out of Git.

---

## 2. GMU Hopper Cluster Setup (Independent Setup for Chahat / Anjishnu)

> **Cluster Rule:** Never run `pip install`, model loading, tests, or Python data pipelines on login nodes (`hopper1`, `hopper2`, `hop-amd-2`). Always submit via Slurm (`sbatch` / `srun`).

### Step 1: Clone & Create Private Credentials File
```bash
git clone https://github.com/chahatraj/Voice.git /scratch/$USER/voice
cd /scratch/$USER/voice
mkdir -p .agents
cat > .agents/.env <<'EOF'
# Optional: needed only for gated HF models/datasets (e.g. ai4bharat/IndicF5, ai4bharat/Svarah)
HF_TOKEN=hf_...
EOF
chmod 600 .agents/.env
```

### Step 2: Build `voice/venv` via Slurm (Once)
```bash
sbatch src/setup_env.slurm
```
This builds `/scratch/$USER/voice/venv` on a compute node with Python 3.12, PyTorch (CUDA 12.6 + Triton), `transformers`, `faster-whisper`, `f5-tts`, `speechbrain`, `jiwer`, `matplotlib`, `python-pptx`, and dev tools, routing **all caches** (`HF_HOME`, `PIP_CACHE_DIR`, `TRITON_CACHE_DIR`, `TORCH_HOME`, `TMPDIR`) to `/scratch/$USER/cache/` with zero writes to `$HOME`.

### Step 3: Activate Inside Any Slurm Job
```bash
source src/env.sh
```

### Step 4: Verify Tests & GPU Triton Kernels via Slurm
```bash
# Run full pytest suite + CUDA Triton numerical parity on a 10GB MIG slice
srun -p contrib-gpuq --qos=cs_dept --gres=gpu:1g.10gb:1 --cpus-per-task=2 --mem=16G -t 00:15:00 \
  bash -lc 'source src/env.sh && pytest -v && python scripts/bench_kernels.py --device cuda'
```

### Step 5: Submit Any Recipe from an Immutable Git Snapshot
```bash
# Example: run APCG calibration sweep on a GPU node
bash scripts/submit_slurm.sh configs/recipe_apcg_calibration.yaml
```

---

## 3. Sidenote Live Slide Deck & Marin Research Log

- Open `slides/voice_update.pdf` in VS Code with the **Sidenote** extension.
- `.vscode/settings.json` ships a pre-configured `pdfComments.buildRules` entry so clicking **Build / Refresh** (or saving `slides/build.py` / `slides/plots.py`) runs `bash slides/build_fast.sh` in ~3–5 seconds (skipping unchanged plots via mtime checks and locking safely on `/var/tmp`).
- `slides/voice_update.figures.json` enables ⌘-click jumping from any figure directly to its drawing function in `slides/plots.py` or `slides/build.py`.
- Rebuild the presentable standalone HTML research log anytime:
  ```bash
  python scripts/render_research_log.py   # writes experiments/report.html
  ```

---

## 4. Local Machine & Google Colab (For Hasini)

### Local CPU/GPU
```bash
git clone https://github.com/chahatraj/Voice.git
cd Voice
python3.12 -m venv venv
source venv/bin/activate
pip install --upgrade pip && pip install -e ".[dev]"
pytest
```
All Triton GPU kernels automatically fall back to exact PyTorch equivalents when CUDA/Triton is unavailable (`voice.kernels.HAS_TRITON == False`).

### Google Colab
Hasini's meeting notebooks are in `notebooks/meetings/`; each has an "Open in Colab" badge, saves
to `MyDrive/voice_project/`, and is safe to re-run. Start with
[`m01_build_paired_dataset.ipynb`](https://colab.research.google.com/github/chahatraj/Voice/blob/main/notebooks/meetings/m01_build_paired_dataset.ipynb).
The plan for later meetings is in [docs/HASINI_MEETINGS.md](docs/HASINI_MEETINGS.md).

Earlier walkthroughs (background reading; 02 and 03 run in simulated mock mode):
- `01_l1_accent_disparity_reanalysis.ipynb`
- `02_accent_laundering_and_apcg_demo.ipynb`
- `03_spoken_voice_agent_cascade.ipynb`
