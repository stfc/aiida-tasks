#!/bin/sh
# Engine command of the pw ContainerizedCode (presets/compute.yaml). Same contract as janus-docker.sh: it runs in
# the calculation folder, which it mounts as /workdir, and the work folder is mounted at the same path on the host.
# Arguments: <image> <executable> [args...]. The MPI ranks are started inside the container with its own mpirun,
# `-np $QE_MPI_PROCS` (set by deploy/mpirun-docker.sh from the job's `mpirun -np N`; 1 when unset). The job script
# sets OMP_NUM_THREADS in prepend_text. No core cap is set here; OMP_NUM_THREADS is passed through.
set -eu
image="$1"
shift
exec docker run --rm --ipc=host --user "$(id -u):$(id -g)" \
    -e "OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}" \
    -v "$PWD:/workdir:rw" -w /workdir \
    "$image" mpirun -np "${QE_MPI_PROCS:-1}" "$@"
