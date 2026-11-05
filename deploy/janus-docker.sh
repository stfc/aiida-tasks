#!/bin/sh
# Engine command of the janus ContainerizedCode (presets/compute.yaml). aiida-core shell-quotes each word of
# engine_command, so $(id -u) and $PWD would reach docker unexpanded; this script expands them. It runs in the
# folder the job script runs from, which is the calculation folder, and mounts that folder as /workdir. The work
# folder is mounted at the same path on the host and in the daemon container, so the path is valid for docker.
set -eu
exec docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/workdir:rw" -w /workdir "$@"
