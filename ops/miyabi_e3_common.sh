#!/bin/bash
# Miyabi module and one-rank-per-node launch based on bb-muon ops/miyabi_ddp.pbs.
set -euo pipefail
world="${1:?}"
: "${PBS_JOBID:?}" "${PBS_NODEFILE:?}" "${E3_ARM:?}" "${E3_OUT:?}" "${E3_WORKSPACE:?}"
: "${PHYSOPT_DATA_ROOT:?}" "${SR_ATTEMPT_ID:?}" "${SR_SPEC_DIGEST:?}" "${SR_COMMIT:?}"
cd -- "${PBS_O_WORKDIR:?}"
if [[ "$(git rev-parse HEAD)" != "$SR_COMMIT" ]]; then
    echo "Staged commit differs from the registered commit" >&2
    exit 2
fi

if ! type module >/dev/null 2>&1; then
    source /etc/profile.d/modules.sh
fi
module load nvidia/25.9 nv-hpcx/25.9
lock_id="$(git rev-parse --short=12 HEAD:uv.lock)"
python="$E3_WORKSPACE/envs/$lock_id-cu130/bin/python"
if [[ ! -x "$python" ]]; then
    echo "Missing frozen environment: $python" >&2
    exit 2
fi
export PYTHONPATH="$PWD/src:$PWD/vendor/muon-moe-routing/code"
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

mapfile -t hosts < "$PBS_NODEFILE"
if (( ${#hosts[@]} != world )); then
    echo "Expected exactly $world one-rank PBS slots" >&2
    exit 2
fi
for host in "${hosts[@]}"; do
    [[ "$host" =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ ]] || exit 2
done
E3_PBS_HOSTS="${hosts[*]}"
export E3_PBS_HOSTS PHYSOPT_DATA_ROOT SR_ATTEMPT_ID SR_SPEC_DIGEST SR_COMMIT
cmd=("$python" -m physopt.experiments.e3_miyabi run-arm --profile miyabi
     --arm "$E3_ARM" --seed "${E3_SEED:-0}" --out "$E3_OUT")
case "$E3_ARM" in
    *_w1_repeat|*_w1_reverse|*_w2) cmd+=(--reference "${E3_REFERENCE:?}") ;;
esac
if ((world == 1)); then
    [[ "$E3_ARM" != *_w2 ]] || exit 2
    exec "${cmd[@]}"
fi
[[ "$E3_ARM" == *_w2 && "${hosts[0]%%.*}" != "${hosts[1]%%.*}" ]] || exit 2
cmd+=(--calibration "${E3_CALIBRATION:?}")
job_number="${PBS_JOBID%%.*}"
[[ "$job_number" =~ ^[0-9]+$ ]] || exit 2
export MASTER_ADDR="${hosts[0]}" MASTER_PORT="$((20000 + 10#$job_number % 20000))"
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}" NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT,NET}"
exec mpirun --hostfile "$PBS_NODEFILE" --map-by ppr:1:node --rank-by slot --bind-to none \
    --wdir "$PWD" --tag-output -np "$world" \
    -x MASTER_ADDR -x MASTER_PORT -x NCCL_DEBUG -x NCCL_DEBUG_SUBSYS -x E3_PBS_HOSTS \
    -x PYTHONPATH -x PYTHONDONTWRITEBYTECODE -x GIT_OPTIONAL_LOCKS -x OMP_NUM_THREADS -x MKL_NUM_THREADS \
    -x PHYSOPT_DATA_ROOT -x SR_ATTEMPT_ID -x SR_SPEC_DIGEST -x SR_COMMIT "${cmd[@]}"
