#!/usr/bin/env bash
# Copy the local checkouts of the goldilocks_aiida prototype to the VM.
#
#   scripts/sync-to-vm.sh            # sync
#   scripts/sync-to-vm.sh --dry-run  # show what would change, touch nothing
#
# Writes only under $REMOTE_ROOT on the VM. --delete removes stale files inside those five trees only. The VM's
# deploy/.env and the work folder ($REMOTE_ROOT/work) are never in a transfer set, so they are never deleted.
set -euo pipefail

VM="stfccloud"
REMOTE_ROOT="/home/ubuntu/coding/goldilocks_aiida"

AIIDA_TASKS_SRC="$(cd "$(dirname "$0")/.." && pwd)"
AIIDA_FEFF_SRC="/Users/jks/.local/share/opencode/worktree/3f3a2b/agent-api"
AIIDA_MLIP_SRC="/Users/jks/coding/aiida-mlip"
MDEXAFS_SRC="/Users/jks/coding/alc-dls-exafs-series"
GOLDILOCKS_SRC="/Users/jks/orca/goldilocks-agent-aiida-tasks"

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" || "${1:-}" == "-n" ]]; then
    DRY_RUN=1
fi

# Pairs of local tree and its directory name under $REMOTE_ROOT.
TREES=(
    "$AIIDA_TASKS_SRC aiida-tasks"
    "$AIIDA_FEFF_SRC aiida-feff"
    "$AIIDA_MLIP_SRC aiida-mlip"
    "$MDEXAFS_SRC md-exafs"
    "$GOLDILOCKS_SRC goldilocks-agent"
)

EXCLUDES=(
    --exclude=.git
    --exclude=node_modules
    --exclude=.venv
    --exclude=__pycache__
    --exclude='*.egg-info'
    --exclude=.pytest_cache
    --exclude=.ruff_cache
    --exclude=.mypy_cache
    --exclude=/deploy/.env
)

RSYNC_FLAGS=(-az --delete --itemize-changes "${EXCLUDES[@]}")
if [[ $DRY_RUN -eq 1 ]]; then
    RSYNC_FLAGS+=(--dry-run)
    echo "dry run: nothing will be changed on $VM:$REMOTE_ROOT"
fi

for entry in "${TREES[@]}"; do
    read -r src name <<<"$entry"
    if [[ ! -d "$src" ]]; then
        echo "error: local tree not found: $src" >&2
        exit 1
    fi
done

if [[ $DRY_RUN -eq 0 ]]; then
    ssh "$VM" "mkdir -p '$REMOTE_ROOT/work'"
fi

for entry in "${TREES[@]}"; do
    read -r src name <<<"$entry"
    echo "== $src -> $VM:$REMOTE_ROOT/$name"
    rsync "${RSYNC_FLAGS[@]}" "$src/" "$VM:$REMOTE_ROOT/$name/"
done

if [[ $DRY_RUN -eq 0 ]]; then
    if ! ssh "$VM" "test -s '$REMOTE_ROOT/aiida-tasks/deploy/.env'"; then
        echo "note: $REMOTE_ROOT/aiida-tasks/deploy/.env is missing on the VM." >&2
        echo "      Create it once from deploy/.env.vm.example (see deploy/README.md)." >&2
    fi
fi
echo "done"
