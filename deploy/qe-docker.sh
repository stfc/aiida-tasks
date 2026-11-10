#!/bin/sh
# Engine command of the pw ContainerizedCode (presets/compute.yaml). Same contract as janus-docker.sh: it runs in
# the calculation folder, which it mounts as /workdir, and the work folder is mounted at the same path on the host.
# The MPI ranks and OpenMP threads of a job come from its resources and prepend_text (dft.scf.v1), so no core cap
# is set here; OMP_NUM_THREADS is passed through from the job script.
set -eu
exec docker run --rm --ipc=host --user "$(id -u):$(id -g)" \
    -e "OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}" \
    -v "$PWD:/workdir:rw" -w /workdir "$@"
