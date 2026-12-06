#!/usr/bin/env bash
#SBATCH --job-name=voice-slides
#SBATCH --partition=normal
#SBATCH --time=00:15:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=.agents/logs/out/%x-%j.out
#SBATCH --error=.agents/logs/err/%x-%j.err

set -euo pipefail
REPO_ROOT="${VOICE_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}}"
source "${REPO_ROOT}/src/env.sh"
FORCE_FIGS=1 bash "${REPO_ROOT}/slides/build_fast.sh"
python "${REPO_ROOT}/scripts/render_research_log.py"
