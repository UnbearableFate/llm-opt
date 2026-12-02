#!/bin/bash
# One H02-P1 arm on one Miyabi-G GH200. Module and environment handling as ops/miyabi_e3_common.sh (after bb-muon).
set -euo pipefail
: "${PBS_JOBID:?}" "${H02_ARM:?}" "${H02_OUT:?}" "${H02_WORKSPACE:?}"
: "${PHYSOPT_DATA_ROOT:?}" "${SR_ATTEMPT_ID:?}" "${SR_COMMIT:?}"
driver="${H02_DRIVER:-calib}"
[[ "$driver" =~ ^[a-z0-9_]+$ ]] || exit 2
[[ "$H02_ARM" =~ ^[A-Za-z0-9_.+-]+$ ]] || exit 2
cd -- "${PBS_O_WORKDIR:?}"
if [[ "$(git rev-parse HEAD)" != "$SR_COMMIT" ]]; then
    echo "Staged commit differs from the registered commit" >&2
    exit 2
fi
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "Staged tree is dirty" >&2
    exit 2
fi

if ! type module >/dev/null 2>&1; then
    source /etc/profile.d/modules.sh
fi
module load nvidia/25.9 nv-hpcx/25.9
# The nvidia module sets CC/CXX to nvc/nvc++, which reject the GCC flags of torch Inductor's C++ builds (E-0017
# gpu_tests gate, ATT-0368-1). Use the system GCC, as the bb-muon Miyabi scripts do.
export CC=/usr/bin/gcc CXX=/usr/bin/g++
if [[ ! -x "$CC" || ! -x "$CXX" ]]; then
    echo "Missing $CC or $CXX" >&2
    exit 2
fi
lock_id="$(git rev-parse --short=12 HEAD:uv.lock)"
python="$H02_WORKSPACE/envs/$lock_id-cu130/bin/python"
if [[ ! -x "$python" ]]; then
    echo "Missing frozen environment: $python" >&2
    exit 2
fi
tmp="$H02_OUT/tmp/$SR_ATTEMPT_ID"
mkdir -p "$tmp"
export PYTHONPATH="$PWD/src:$PWD/vendor/muon-moe-routing/code"
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTEST_ADDOPTS=""
export TMPDIR="$tmp" TORCHINDUCTOR_CACHE_DIR="$tmp/inductor"
export PHYSOPT_DATA_ROOT SR_ATTEMPT_ID SR_COMMIT
echo "arm=$H02_ARM attempt=$SR_ATTEMPT_ID commit=$SR_COMMIT host=$(hostname) env=$lock_id-cu130 job=$PBS_JOBID"
echo "CC=$CC ($("$CC" -dumpfullversion)) CXX=$CXX ($("$CXX" -dumpfullversion))"
status=0
"$python" -m "physopt.experiments.h02_p1.$driver" run-arm --arm "$H02_ARM" --out "$H02_OUT" || status=$?
rm -rf "$tmp"
exit "$status"
