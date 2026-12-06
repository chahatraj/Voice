#!/usr/bin/env bash
# Fast Sidenote-friendly slide rebuild (~3-5s on layout/text edits, ~10s when plots refresh).
# Portable across users (Anjishnu, Chahat, Hasini) with zero hard-coded user paths.
set -euo pipefail

SLIDES_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SLIDES_DIR}/.." && pwd)"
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

# Node-local lock file (safe on Hopper NFSv4; prevents colliding Sidenote saves).
LOCK_FILE="/var/tmp/${USER}-voice-slides.lock"
exec 9>"${LOCK_FILE}"
flock -w 30 9

cd "${SLIDES_DIR}"
"${PY}" build.py "$@"
