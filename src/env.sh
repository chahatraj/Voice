#!/usr/bin/env bash
# Shared Hopper Slurm runtime environment for the Voice research project.
# Source this file inside a Slurm allocation (`srun` or `sbatch`), never run heavy compute on login nodes.

set -euo pipefail

PROJECT_ROOT="${VOICE_PROJECT_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_DIR="${VOICE_VENV_DIR:-${PROJECT_ROOT}/venv}"

if command -v module >/dev/null 2>&1; then
    module purge
    module load hosts/hopper
    module load gnu12/12.3.0
    module load python/3.12.1-33
    module load cuda/12.6.3
    module load git/2.27.1
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    echo "Missing project environment: ${VENV_DIR}" >&2
    echo "Build it via Slurm: sbatch src/setup_env.slurm" >&2
    return 1 2>/dev/null || exit 1
fi

# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

# Canonical shared scratch cache routing (zero writes to $HOME).
export SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/${USER}}"
export SCRATCH_CACHE="${SCRATCH_CACHE:-${SCRATCH_ROOT}/cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${SCRATCH_CACHE}/xdg}"
export XDG_CONFIG_HOME="${XDG_CONFIG_HOME:-${SCRATCH_CACHE}/xdg_config}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${SCRATCH_CACHE}/pip}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${SCRATCH_CACHE}/uv}"
export TMPDIR="${TMPDIR:-${SCRATCH_CACHE}/tmp}"
export HF_HOME="${HF_HOME:-${SCRATCH_CACHE}/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export WANDB_DIR="${WANDB_DIR:-${SCRATCH_CACHE}/wandb}"
export TORCH_HOME="${TORCH_HOME:-${SCRATCH_CACHE}/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${SCRATCH_CACHE}/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${SCRATCH_CACHE}/inductor}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-${SCRATCH_CACHE}/nv}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${SCRATCH_CACHE}/vllm}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${SCRATCH_CACHE}/matplotlib}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${SCRATCH_CACHE}/pycache/voice}"
export RUSTUP_HOME="${RUSTUP_HOME:-${SCRATCH_CACHE}/rustup}"
export CARGO_HOME="${CARGO_HOME:-${SCRATCH_CACHE}/cargo}"
export DO_NOT_TRACK=1
export PIP_USER=0

# Fonts for Sophie-Wang / Amazon Ember plots & slides (licensed fonts stay in scratch, never in Git).
if [[ -d "${SCRATCH_CACHE}/fonts/amazon_ember" ]]; then
    export PLOT_FONT_DIR="${PLOT_FONT_DIR:-${SCRATCH_CACHE}/fonts/amazon_ember}"
    export DECK_FONT_DIR="${DECK_FONT_DIR:-${SCRATCH_CACHE}/fonts/amazon_ember}"
elif [[ -d "/projects/antonis/darpa-synth-shared/fonts/amazon_ember" ]]; then
    export PLOT_FONT_DIR="${PLOT_FONT_DIR:-/projects/antonis/darpa-synth-shared/fonts/amazon_ember}"
    export DECK_FONT_DIR="${DECK_FONT_DIR:-/projects/antonis/darpa-synth-shared/fonts/amazon_ember}"
fi

export VOICE_PROJECT_ROOT="${PROJECT_ROOT}"
export VOICE_DATA_DIR="${VOICE_DATA_DIR:-${PROJECT_ROOT}/data}"
export VOICE_ARTIFACTS_DIR="${VOICE_ARTIFACTS_DIR:-${PROJECT_ROOT}/artifacts}"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

# Load private credentials if present (never tracked by Git).
if [[ -f "${PROJECT_ROOT}/.agents/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "${PROJECT_ROOT}/.agents/.env"
    set +a
fi

mkdir -p "${HF_HOME}" "${TMPDIR}" "${TRITON_CACHE_DIR}" "${TORCH_HOME}" "${MPLCONFIGDIR}" "${VOICE_ARTIFACTS_DIR}"
cd "${PROJECT_ROOT}"
