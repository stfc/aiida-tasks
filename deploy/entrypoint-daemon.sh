#!/bin/sh
# Runs one AiiDA daemon worker in the foreground, so the container restarts it if it dies. While the worker
# lives, a loop touches $AIIDA_TASKS_DAEMON_HEARTBEAT every 30 s; the service reads that file because it cannot
# see this container's daemon.
set -eu

PROFILE="${AIIDA_TASKS_PROFILE:-aiida-tasks}"
HEARTBEAT="${AIIDA_TASKS_DAEMON_HEARTBEAT:-}"

if ! docker version >/dev/null 2>&1; then
    echo "daemon: WARNING: the Docker socket is not usable; the MD (janus) task will fail" >&2
    echo "daemon: check DOCKER_GID in deploy/.env (getent group docker)" >&2
fi

verdi -p "$PROFILE" daemon worker &
worker=$!

beat=""
if [ -n "$HEARTBEAT" ]; then
    (
        while kill -0 "$worker" 2>/dev/null; do
            touch "$HEARTBEAT"
            sleep 30
        done
    ) &
    beat=$!
fi

trap 'kill -TERM "$worker" 2>/dev/null || true' TERM INT

status=0
wait "$worker" || status=$?
while kill -0 "$worker" 2>/dev/null; do
    wait "$worker" || status=$?
done
trap - TERM INT
if [ -n "$beat" ]; then
    kill "$beat" 2>/dev/null || true
    wait "$beat" 2>/dev/null || true
fi
exit "$status"
