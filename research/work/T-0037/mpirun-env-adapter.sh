#!/bin/bash
set -euo pipefail
# Pass rank variables via env to coexist with the site's MCA export list.
mpi_args=()
rank_env=("PBS_JOBID=${PBS_JOBID:?}")
while (($#)) && [[ "$1" != -x ]]; do
    mpi_args+=("$1")
    shift
done
while (($# >= 2)) && [[ "$1" == -x ]]; do
    name="$2"
    [[ "$name" =~ ^[A-Z_][A-Z0-9_]*$ && -v "$name" ]] || exit 2
    rank_env+=("$name=${!name}")
    shift 2
done
(($#)) || exit 2
exec "${E3_SITE_MPIRUN:?}" "${mpi_args[@]}" /usr/bin/env "${rank_env[@]}" "$@"
