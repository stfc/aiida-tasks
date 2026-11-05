#!/bin/sh
# Runs one AiiDA daemon worker in the foreground, so the container restarts it if it dies.
set -eu

PROFILE="${AIIDA_TASKS_PROFILE:-aiida-tasks}"

if ! docker version >/dev/null 2>&1; then
    echo "daemon: WARNING: the Docker socket is not usable; the MD (janus) task will fail" >&2
    echo "daemon: check DOCKER_GID in deploy/.env (getent group docker)" >&2
fi

exec verdi -p "$PROFILE" daemon worker
