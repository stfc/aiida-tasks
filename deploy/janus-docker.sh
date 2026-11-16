#!/bin/sh
# Engine command of the janus ContainerizedCode (presets/compute.yaml). aiida-core shell-quotes each word of
# engine_command, so $(id -u) and $PWD would reach docker unexpanded; this script expands them. It runs in the
# folder the job script runs from, which is the calculation folder, and mounts that folder as /workdir. The work
# folder is mounted at the same path on the host and in the daemon container, so the path is valid for docker.
# The container is named after the calculation folder. Killing the docker CLI does not stop the container, so on
# TERM, INT or HUP (what the direct scheduler's kill sends) this script runs `docker kill` on it.
set -eu
name="aiida-janus-$(basename "$PWD" | tr -c 'a-zA-Z0-9_.\n-' '_')"
stop() {
    trap '' TERM INT HUP
    docker kill "$name" >/dev/null 2>&1 || true
    exit 143
}
trap stop TERM INT HUP
# JANUS_CPUS caps the cores one MD job may use; the thread count follows it unless JANUS_THREADS is set.
docker run --rm --name "$name" --user "$(id -u):$(id -g)" --cpus "${JANUS_CPUS:-8}" \
    -e "OMP_NUM_THREADS=${JANUS_THREADS:-${JANUS_CPUS:-8}}" \
    -e "MKL_NUM_THREADS=${JANUS_THREADS:-${JANUS_CPUS:-8}}" \
    -v "$PWD:/workdir:rw" -w /workdir "$@" &
pid=$!
status=0
wait "$pid" || status=$?
exit "$status"
