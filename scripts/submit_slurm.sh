#!/usr/bin/env bash
# Submit any Voice recipe to Slurm from an immutable git commit snapshot.
# Usage:
#   bash scripts/submit_slurm.sh configs/recipe_pilot_fidelity.yaml [extra CLI args...]
#
# Environment overrides:
#   VOICE_SLURM_PARTITION (default: gpuq)
#   VOICE_SLURM_QOS       (default: gpu)
#   VOICE_SLURM_GRES      (default: gpu:3g.40gb:1; set empty for CPU-only recipes)
#   VOICE_SLURM_MEM       (default: 16G)
#   VOICE_SLURM_TIME      (default: 02:00:00)

set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <config_yaml> [extra_cli_args...]" >&2
    exit 2
fi

CONFIG_PATH="$1"
shift

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PARTITION="${VOICE_SLURM_PARTITION:-gpuq}"
QOS="${VOICE_SLURM_QOS:-gpu}"
GRES="${VOICE_SLURM_GRES:-gpu:3g.40gb:1}"
MEM="${VOICE_SLURM_MEM:-16G}"
TIME_LIMIT="${VOICE_SLURM_TIME:-02:00:00}"
CPUS="${VOICE_SLURM_CPUS:-4}"
LOG_DIR="${REPO_ROOT}/.agents/logs"
mkdir -p "${LOG_DIR}/out" "${LOG_DIR}/err"

# Snapshot committed code when inside a git repo with a commit; otherwise run directly.
SNAP_SRC="${REPO_ROOT}/src"
if git -C "${REPO_ROOT}" rev-parse --verify HEAD >/dev/null 2>&1; then
    SHA="$(git -C "${REPO_ROOT}" rev-parse --short=10 HEAD)"
    SNAP_DIR="${SCRATCH_CACHE:-/scratch/${USER}/cache}/jobs/voice-snap-${SHA}"
    if [[ ! -d "${SNAP_DIR}/src" ]]; then
        mkdir -p "${SNAP_DIR}"
        git -C "${REPO_ROOT}" archive "${SHA}" src | tar -x -C "${SNAP_DIR}"
    fi
    SNAP_SRC="${SNAP_DIR}/src"
fi

JOB_NAME="voice-$(basename "${CONFIG_PATH}" .yaml)"
SBATCH_ARGS=(
    "--parsable"
    "--job-name=${JOB_NAME}"
    "--partition=${PARTITION}"
    "--cpus-per-task=${CPUS}"
    "--mem=${MEM}"
    "--time=${TIME_LIMIT}"
    "--output=${LOG_DIR}/out/%x-%j.out"
    "--error=${LOG_DIR}/err/%x-%j.err"
)
if [[ -n "${QOS}" ]]; then
    SBATCH_ARGS+=("--qos=${QOS}")
fi
if [[ -n "${GRES}" ]]; then
    SBATCH_ARGS+=("--gres=${GRES}")
fi

EXTRA_ARGS="$*"
JOB_ID=$(sbatch "${SBATCH_ARGS[@]}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
source "${REPO_ROOT}/src/env.sh"
export PYTHONPATH="${SNAP_SRC}:\${PYTHONPATH:-}"
python "${REPO_ROOT}/scripts/run_recipe.py" --config "${REPO_ROOT}/${CONFIG_PATH}" ${EXTRA_ARGS}
EOF
)

echo "Submitted ${JOB_NAME}: job_id=${JOB_ID} (partition=${PARTITION}, gres=${GRES:-cpu}, snap=${SNAP_SRC})"
