#!/bin/bash
# E-0020 (H-0036) one stage of ops/h06_p1_calib_stages.sh on one Miyabi GH200 node (single rank).
# Module/env pattern: ops/miyabi_e3_common.sh. Inputs (qsub -v): H06_STAGE (smoke|r4|calib), H06_WORKSPACE
# (holds envs/), H06_OUT (the calibration OUT on /work, shared by the stages), PHYSOPT_DATA_ROOT, SR_COMMIT.
set -euo pipefail
: "${PBS_JOBID:?}" "${H06_STAGE:?}" "${H06_WORKSPACE:?}" "${H06_OUT:?}" "${PHYSOPT_DATA_ROOT:?}" "${SR_COMMIT:?}"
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
python="$H06_WORKSPACE/envs/$lock_id-cu130/bin/python"
if [[ ! -x "$python" ]]; then
    echo "Missing frozen environment: $python" >&2
    exit 2
fi
tmp="$H06_OUT/tmp-${PBS_JOBID%%.*}"
mkdir -p "$tmp"
export PYTHONPATH="$PWD/src:$PWD/vendor/muon-moe-routing/code"
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export TMPDIR="$tmp" TORCHINDUCTOR_CACHE_DIR="$tmp/inductor" PHYSOPT_DATA_ROOT
export H06_GATE_BUDGET=1  # the GH200 smoke's estimate sizes the PBS jobs and enforces the budget
{
    echo "job $PBS_JOBID host $(hostname) commit $SR_COMMIT stage $H06_STAGE start $(date -u +%FT%TZ)"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
} | tee -a "$H06_OUT/jobs.txt"
PY="$python" bash ops/h06_p1_calib_stages.sh "$H06_STAGE" "$H06_OUT"
rm -rf "$tmp"
