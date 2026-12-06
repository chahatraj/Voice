#!/usr/bin/env bash
# Fast Sidenote-friendly slide rebuild (~5-10s). Portable across Hopper users and local machines.
set -euo pipefail

SLIDES_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SLIDES_DIR}/.." && pwd)"

if command -v module >/dev/null 2>&1; then
    module load gnu12/12.3.0 >/dev/null 2>&1 || true
    module load python/3.12.1-33 >/dev/null 2>&1 || true
fi

PY="${REPO_ROOT}/venv/bin/python"
if [[ ! -x "${PY}" ]]; then
    PY="$(command -v python3)"
fi

SCRATCH_CACHE="${SCRATCH_CACHE:-/scratch/${USER}/cache}"
if [[ -d "${SCRATCH_CACHE}/fonts/amazon_ember" ]]; then
    export PLOT_FONT_DIR="${PLOT_FONT_DIR:-${SCRATCH_CACHE}/fonts/amazon_ember}"
    export DECK_FONT_DIR="${DECK_FONT_DIR:-${SCRATCH_CACHE}/fonts/amazon_ember}"
elif [[ -d "/projects/antonis/darpa-synth-shared/fonts/amazon_ember" ]]; then
    export PLOT_FONT_DIR="${PLOT_FONT_DIR:-/projects/antonis/darpa-synth-shared/fonts/amazon_ember}"
    export DECK_FONT_DIR="${DECK_FONT_DIR:-/projects/antonis/darpa-synth-shared/fonts/amazon_ember}"
fi

export MPLCONFIGDIR="/var/tmp/${USER}-voice-mpl"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${MPLCONFIGDIR}"

LOCK_FILE="/var/tmp/${USER}-voice-slides.lock"
exec 9>"${LOCK_FILE}"
flock -w 30 9

cd "${SLIDES_DIR}"
"${PY}" build.py "$@"
