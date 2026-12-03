#!/bin/bash
# E-0021 (H-0036): run slow, fast, ctrl, rand, extra one after another in one single-rank process each, on the
# one GH200 of this PBS node, so their wall times are comparable. Module/env pattern: ops/miyabi_e3_common.sh.
# Inputs (qsub -v): H06_MODE (formal|smoke), H06_WORKSPACE (holds envs/), H06_PARENT (R4 step-006103 checkpoint),
# H06_FROZEN (E-0020 frozen.json, unchanged), H06_OUT (empty or absent; everything goes under it),
# PHYSOPT_DATA_ROOT (holds the v2 data), SR_COMMIT; formal also H06_SMOKE (the GH200 smoke job's H06_OUT, whose
# smoke check must pass from the same frozen.json before any formal arm starts).
set -euo pipefail
: "${PBS_JOBID:?}" "${H06_MODE:?}" "${H06_WORKSPACE:?}" "${H06_PARENT:?}" "${H06_FROZEN:?}" "${H06_OUT:?}"
: "${PHYSOPT_DATA_ROOT:?}" "${SR_COMMIT:?}"
cd -- "${PBS_O_WORKDIR:?}"
if [[ "$(git rev-parse HEAD)" != "$SR_COMMIT" ]]; then
    echo "Staged commit differs from the registered commit" >&2
    exit 2
fi
case "$H06_MODE" in
    formal) configs="$H06_OUT/configs"; : "${H06_SMOKE:?formal needs H06_SMOKE}" ;;
    smoke) configs="$H06_OUT/configs/smoke" ;;
    *) echo "H06_MODE must be formal or smoke" >&2; exit 2 ;;
esac
if [[ -e "$H06_OUT" && -n "$(ls -A "$H06_OUT")" ]]; then
    echo "$H06_OUT is not empty" >&2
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
mkdir -p "$H06_OUT/tmp"
cp -- "$H06_FROZEN" "$H06_OUT/frozen.json"
export PYTHONPATH="$PWD/src:$PWD/vendor/muon-moe-routing/code"
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TMPDIR="$H06_OUT/tmp" TORCHINDUCTOR_CACHE_DIR="$H06_OUT/tmp/inductor"
export PHYSOPT_DATA_ROOT PHYSOPT_LEDGER="$H06_OUT/ledger.jsonl"

{
    echo "job $PBS_JOBID host $(hostname) commit $SR_COMMIT mode $H06_MODE start $(date -u +%FT%TZ)"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
} | tee "$H06_OUT/job.txt"
"$python" -m physopt.experiments.h06_p1_evidence verify-data --manifest src/physopt/configs/data/v2.json \
    2>&1 | tee "$H06_OUT/data_verify.txt"
"$python" -m physopt.experiments.h06_p1_evidence configs --frozen "$H06_OUT/frozen.json" --out-dir "$H06_OUT/configs"
if [[ "$H06_MODE" == formal ]]; then
    "$python" -m physopt.experiments.h06_p1_evidence smoke-check --runs "$H06_SMOKE" --frozen "$H06_OUT/frozen.json" \
        > "$H06_OUT/smoke_check.txt" 2>&1
fi
for arm in slow fast ctrl rand extra; do
    args=(--config "$configs/$arm.yaml" --parent "$H06_PARENT" --out "$H06_OUT/$arm")
    if [[ "$arm" == extra ]]; then
        args+=(--match-control "$H06_OUT/ctrl")
    fi
    echo "arm $arm start $(date -u +%FT%TZ)" | tee -a "$H06_OUT/job.txt"
    "$python" -m physopt.experiments.h06_p1 run "${args[@]}" > "$H06_OUT/$arm.log" 2>&1
    echo "arm $arm end $(date -u +%FT%TZ)" | tee -a "$H06_OUT/job.txt"
done
if [[ "$H06_MODE" == smoke ]]; then
    echo "end $(date -u +%FT%TZ)" >> "$H06_OUT/job.txt"
    "$python" -m physopt.experiments.h06_p1_evidence smoke-check --runs "$H06_OUT" | tee "$H06_OUT/smoke_check.txt"
    "$python" -m physopt.experiments.h06_p1_evidence estimate --runs "$H06_OUT" | tee "$H06_OUT/estimate.txt"
fi
rm -rf "$H06_OUT/tmp"
