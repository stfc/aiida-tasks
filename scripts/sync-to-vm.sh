#!/usr/bin/env bash
# Copy the local checkouts of the goldilocks_aiida prototype to the VM.
#
#   SYNC_VM=<ssh-host> SYNC_REMOTE_ROOT=<dir> AIIDA_FEFF_SRC=<dir> AIIDA_MLIP_SRC=<dir> GOLDILOCKS_SRC=<dir> \
#     scripts/sync-to-vm.sh            # sync
#   (same variables) scripts/sync-to-vm.sh --dry-run  # show what would change, touch nothing
#
# Writes only under $SYNC_REMOTE_ROOT on the VM. --delete removes stale files inside those four trees only. The VM's
# deploy/.env and the work folder ($SYNC_REMOTE_ROOT/work) are never in a transfer set, so they are never deleted.
# md-exafs is not synced: the VM's deploy/.env points MDEXAFS_SRC at a pinned GitHub commit instead.
set -euo pipefail

VM="${SYNC_VM:?set SYNC_VM to the ssh host of the VM}"
REMOTE_ROOT="${SYNC_REMOTE_ROOT:?set SYNC_REMOTE_ROOT to the project folder on the VM}"

AIIDA_TASKS_SRC="$(cd "$(dirname "$0")/.." && pwd)"
AIIDA_FEFF_SRC="${AIIDA_FEFF_SRC:?set AIIDA_FEFF_SRC to the aiida-feff checkout}"
AIIDA_MLIP_SRC="${AIIDA_MLIP_SRC:?set AIIDA_MLIP_SRC to the aiida-mlip checkout}"
GOLDILOCKS_SRC="${GOLDILOCKS_SRC:?set GOLDILOCKS_SRC to the goldilocks-agent checkout}"

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" || "${1:-}" == "-n" ]]; then
    DRY_RUN=1
fi

# Pairs of local tree and its directory name under $REMOTE_ROOT.
TREES=(
    "$AIIDA_TASKS_SRC aiida-tasks"
    "$AIIDA_FEFF_SRC aiida-feff"
    "$AIIDA_MLIP_SRC aiida-mlip"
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
