#!/bin/bash
# E-0020 (H-0036) stages, run from the repository root:  PY="<python command>" ops/h06_p1_calib_stages.sh STAGE OUT
#   smoke  trial (local L4 and GH200): a 100-step R4 and the fast/ctrl/extra smoke forks from it, then smoke-check
#   r4     the formal R4 prefix (6103 steps, data v2), OUT/r4
#   calib  the calibration arms and choices from OUT/r4 (calib/DESIGN.md), ending in OUT/frozen.json
# Locally PY="uv run --frozen python"; in PBS ops/miyabi_h06_p1_calib.sh sets the frozen environment's python.
set -euo pipefail
stage="${1:?smoke|r4|calib}"
out="${2:?OUT}"
read -r -a py <<< "${PY:?set PY to the python command}"
physopt=("${py[@]}" -m physopt.cli)
calib=("${py[@]}" -m physopt.experiments.h06_p1_calib)
fork=("${py[@]}" -m physopt.experiments.h06_p1)
r4_config=src/physopt/configs/p1_prefix/r4_v2.yaml
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
mkdir -p "$out"
stamp() { echo "$1 $(date -u +%FT%TZ)" | tee -a "$out/stages.txt"; }

case "$stage" in
smoke)
    [[ ! -e "$out/smoke" ]] || { echo "$out/smoke exists" >&2; exit 2; }
    mkdir -p "$out/smoke"
    export PHYSOPT_LEDGER="$out/smoke/ledger.jsonl"
    stamp "smoke r4 start"
    "${physopt[@]}" run --config "$r4_config" --runs-root "$out/smoke/r4" --ledger "$PHYSOPT_LEDGER" \
        --stop-after-steps 100 > "$out/smoke/r4.log" 2>&1
    mapfile -t parents < <(ls -d "$out"/smoke/r4/*/checkpoints/step-000100)
    [[ ${#parents[@]} == 1 ]] || { echo "expected one smoke R4 checkpoint" >&2; exit 2; }
    for arm in fast ctrl extra; do
        args=(--config "src/physopt/configs/h06_p1/calib/smoke/$arm.yaml" --parent "${parents[0]}" --out "$out/smoke/$arm")
        [[ "$arm" != extra ]] || args+=(--match-control "$out/smoke/ctrl")
        stamp "smoke $arm start"
        "${fork[@]}" run "${args[@]}" > "$out/smoke/$arm.log" 2>&1
    done
    stamp "smoke end"
    # functional checks gate everywhere; the walltime limits only on GH200 (H06_GATE_BUDGET=1 in the PBS wrapper)
    "${calib[@]}" smoke-check --out "$out" ${H06_GATE_BUDGET:+--gate-budget}
    ;;
r4)
    [[ ! -e "$out/r4" ]] || { echo "$out/r4 exists" >&2; exit 2; }
    stamp "r4 start"
    "${physopt[@]}" run --config "$r4_config" --runs-root "$out/r4" --ledger "$out/r4/ledger.jsonl" > "$out/r4.log" 2>&1
    stamp "r4 end"
    ;;
calib)
    export PHYSOPT_LEDGER="$out/ledger.jsonl"
    arm() { stamp "arm $1 start"; "${calib[@]}" arm "$1" --out "$out" > "$out/$1.log" 2>&1; stamp "arm $1 end"; }
    for a in fast_1e-4 fast_3e-4 fast_6e-4; do arm "$a"; done
    "${calib[@]}" choose lr --out "$out"
    arm slow
    arm fastpert
    "${calib[@]}" choose margin --out "$out"
    for a in tune_c0.1_a0.25 tune_c0.1_a1 tune_c1_a0.25 tune_c1_a1; do arm "$a"; done
    "${calib[@]}" choose control --out "$out" | tee "$out/choose_control.json"
    if grep -q '"next"' "$out/choose_control.json"; then  # the pick's cap was active on > half its ramp steps
        arm tune_cap1
        "${calib[@]}" choose control --out "$out"
    fi
    "${calib[@]}" freeze --out "$out"
    stamp "calib end"
    ;;
*)
    echo "unknown stage $stage" >&2
    exit 2
    ;;
esac
