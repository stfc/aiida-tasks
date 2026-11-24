# Shell setup for docs/quickstart.md. Source it from the repo root, in every new terminal:
#
#   . deploy/quickstart.env.sh
#
# Defines `dc` (the compose command for this stack) and exports
# AIIDA_TASKS_IMAGE_DIGEST (when the runtime image exists) and, with Podman, DOCKER_HOST and
# QEMU_LD_PREFIX (the FEFF sysroot in the work folder, when it exists). Docker is used when the
# `docker` command exists and Podman is not set up; set AIIDA_TASKS_ENGINE=docker|podman to choose.

if [ -z "${AIIDA_TASKS_ENGINE:-}" ]; then
  if command -v podman >/dev/null 2>&1 && podman machine inspect >/dev/null 2>&1; then
    AIIDA_TASKS_ENGINE=podman
  else
    AIIDA_TASKS_ENGINE=docker
  fi
fi

_work_dir=$(sed -n 's/^AIIDA_WORK_DIR=//p' deploy/.env 2>/dev/null | tail -n 1)
_runtime=$(sed -n 's/^AIIDA_TASKS_RUNTIME_IMAGE=//p' deploy/.env 2>/dev/null | tail -n 1)
_runtime=${_runtime:-aiida-tasks-runtime:latest}

if [ "$AIIDA_TASKS_ENGINE" = podman ]; then
  DOCKER_HOST="unix://$(podman machine inspect --format '{{.ConnectionInfo.PodmanSocket.Path}}')"
  export DOCKER_HOST
  dc() { docker-compose -f deploy/docker-compose.yml -f deploy/compose.podman.yml "$@"; }
  _digest=$(podman image inspect --format '{{.Digest}}' "$_runtime" 2>/dev/null)
  if [ -n "$_work_dir" ] && [ -d "$_work_dir/x86sysroot" ]; then
    export QEMU_LD_PREFIX="$_work_dir/x86sysroot"
  fi
else
  dc() { docker compose -f deploy/docker-compose.yml "$@"; }
  _digest=$(docker image inspect --format '{{.Id}}' "$_runtime" 2>/dev/null)
fi

if [ -n "$_digest" ]; then
  export AIIDA_TASKS_IMAGE_DIGEST="$_digest"
fi

echo "engine=$AIIDA_TASKS_ENGINE project=${COMPOSE_PROJECT_NAME:-aiida_tasks_prototype}" \
  "digest=${AIIDA_TASKS_IMAGE_DIGEST:-<build the runtime image first>}" \
  "qemu_ld_prefix=${QEMU_LD_PREFIX:-<unset>}"
unset _work_dir _runtime _digest
