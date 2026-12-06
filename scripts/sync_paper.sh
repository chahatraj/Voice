#!/usr/bin/env bash
# Helper to keep local OVERLEAF_2 checkout (`paper/`) in sync with Git-tracked `paper_draft/`.
# Safety: NEVER pushes to Overleaf automatically (push URL is disabled on clone).
# Usage:
#   bash scripts/sync_paper.sh clone        # Clone OVERLEAF_2 into paper/ (read-only push guard)
#   bash scripts/sync_paper.sh diff         # Show diff between paper_draft/ and paper/
#   bash scripts/sync_paper.sh apply-local  # Copy paper_draft/ -> paper/ locally (does NOT push)
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PAPER_DIR="${REPO_ROOT}/paper"
DRAFT_DIR="${REPO_ROOT}/paper_draft"

if [[ -f "${REPO_ROOT}/.agents/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "${REPO_ROOT}/.agents/.env"
    set +a
fi

CMD="${1:-diff}"
case "${CMD}" in
    clone)
        : "${OVERLEAF_2:?Set OVERLEAF_2=https://www.overleaf.com/project/<ID> in .agents/.env}"
        PROJ_ID="${OVERLEAF_2##*/}"
        if [[ ! -d "${PAPER_DIR}/.git" ]]; then
            GIT_TERMINAL_PROMPT=0 git clone "https://git.overleaf.com/${PROJ_ID}" "${PAPER_DIR}"
            git -C "${PAPER_DIR}" remote set-url --push origin DISABLED
            echo "Cloned OVERLEAF_2 into ${PAPER_DIR} (push disabled by default)."
        else
            GIT_TERMINAL_PROMPT=0 git -C "${PAPER_DIR}" fetch origin
            echo "Fetched latest OVERLEAF_2 into ${PAPER_DIR}."
        fi
        ;;
    diff)
        diff -ru --exclude=".git" "${PAPER_DIR}" "${DRAFT_DIR}" || true
        ;;
    apply-local)
        mkdir -p "${PAPER_DIR}"
        cp "${DRAFT_DIR}/main.tex" "${DRAFT_DIR}/references.bib" "${PAPER_DIR}/"
        if [[ -f "${DRAFT_DIR}/acl.sty" ]]; then
            cp "${DRAFT_DIR}/acl.sty" "${DRAFT_DIR}/acl_natbib.bst" "${PAPER_DIR}/"
        fi
        echo "Updated local ${PAPER_DIR} from ${DRAFT_DIR} (not pushed to Overleaf)."
        ;;
    *)
        echo "Unknown command: ${CMD}. Use: clone | diff | apply-local" >&2
        exit 2
        ;;
esac
