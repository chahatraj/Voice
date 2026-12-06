#!/usr/bin/env bash
#SBATCH --partition=normal
#SBATCH --job-name=voice-env-setup
#SBATCH --output=.agents/logs/out/%x-%j.out
#SBATCH --error=.agents/logs/err/%x-%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G

set -euo pipefail

PROJECT_ROOT="${VOICE_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-/scratch/${USER}/voice}}"
VENV_DIR="${VOICE_VENV_DIR:-${PROJECT_ROOT}/venv}"
SCRATCH_CACHE="${SCRATCH_CACHE:-/scratch/${USER}/cache}"

module purge
module load hosts/hopper
module load gnu12/12.3.0
module load python/3.12.1-33
module load cuda/12.6.3
module load git/2.27.1

export PIP_CACHE_DIR="${SCRATCH_CACHE}/pip"
export UV_CACHE_DIR="${SCRATCH_CACHE}/uv"
export TMPDIR="${SCRATCH_CACHE}/tmp"
export XDG_CACHE_HOME="${SCRATCH_CACHE}/xdg"
export RUSTUP_HOME="${SCRATCH_CACHE}/rustup"
export CARGO_HOME="${SCRATCH_CACHE}/cargo"
export PIP_USER=0
mkdir -p "${PIP_CACHE_DIR}" "${UV_CACHE_DIR}" "${TMPDIR}" "${PROJECT_ROOT}/.agents/logs/out" "${PROJECT_ROOT}/.agents/logs/err"

cd "${PROJECT_ROOT}"

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    python -m venv "${VENV_DIR}"
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip setuptools wheel

# Install PyTorch + TorchAudio with CUDA 12.6 support (includes Triton on Linux x86_64).
python -m pip install --index-url https://download.pytorch.org/whl/cu126 \
    torch torchaudio

# Install core library dependencies, dev tools, and fast speech inference backends.
python -m pip install --editable ".[dev]"
python -m pip install librosa faster-whisper vocos huggingface-hub

# Optional zero-shot TTS & speech embedding packages (non-fatal if a wheel lags on Python 3.12).
python -m pip install f5-tts || echo "WARN: f5-tts optional install skipped; install separately if needed."
python -m pip install speechbrain || echo "WARN: speechbrain optional install skipped."

python - <<'PY'
import importlib.metadata
import sys
import torch
import transformers
import matplotlib
import pptx

print(f"python={sys.version.split()[0]}")
print(f"torch={torch.__version__} cuda_build={torch.version.cuda}")
try:
    import triton
    print(f"triton={triton.__version__}")
except Exception as exc:
    print(f"triton=UNAVAILABLE ({exc})")
print(f"transformers={transformers.__version__}")
print(f"jiwer={importlib.metadata.version('jiwer')}")
print(f"matplotlib={matplotlib.__version__}")
print(f"python-pptx={pptx.__version__}")
PY

touch "${VENV_DIR}/.voice-ready"
echo "Environment ready: ${VENV_DIR}"

# Build Sidenote slide deck and Marin HTML research log from latest repo state so every
# collaborator immediately sees up-to-date slides and tracking visuals after setup.
bash "${PROJECT_ROOT}/slides/build_fast.sh" || echo "WARN: slide build skipped (check PLOT_FONT_DIR)"
python "${PROJECT_ROOT}/scripts/render_research_log.py" || echo "WARN: research log render skipped"
