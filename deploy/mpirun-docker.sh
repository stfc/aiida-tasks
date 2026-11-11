#!/bin/sh
# Stands in for `mpirun` on the localhost computer, whose pw code runs in a container (deploy/qe-docker.sh).
# AiiDA wraps the engine command as `mpirun -np N <engine command> ...`. This image has no MPI, and a host-side
# launcher would start N separate containers anyway. So this takes `-np N`, hands N to qe-docker through
# QE_MPI_PROCS, and runs the command once. qe-docker then starts the ranks with the container's own mpirun.
set -eu
if [ "${1:-}" != "-np" ] || [ $# -lt 3 ]; then
    echo "mpirun: expected 'mpirun -np N command [args...]', got: $*" >&2
    exit 2
fi
case "$2" in
    '' | *[!0-9]* | 0)
        echo "mpirun: N must be a positive integer, got: $2" >&2
        exit 2
        ;;
esac
QE_MPI_PROCS="$2"
export QE_MPI_PROCS
shift 2
exec "$@"
