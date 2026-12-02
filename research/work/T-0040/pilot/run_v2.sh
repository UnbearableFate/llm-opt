#!/bin/bash
# T-0040 v2 dev pilot (trial runs, design-draft.md pilot rules 1-2). Usage: run_v2.sh SRC_CHECKOUT OUT_DIR
set -uo pipefail
SRC=$1; O=$2
RL=/home/yu/.claude/plugins/cache/smooth-research/smooth-research/0.8.0/bin/rl
cd "$SRC" || exit 1
mkdir -p "$O"
export TMPDIR=/home/yu/workspace/llm-opt-runs/tmp/T-0040 TORCHINDUCTOR_CACHE_DIR=/home/yu/workspace/llm-opt-runs/tmp/T-0040/inductor
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2
COMMIT=$(git rev-parse HEAD)
PY="uv run --frozen python"
D="$PY -m physopt.experiments.h06_p1 run"
C=src/physopt/configs/h06_p1; PC=research/work/T-0040/pilot/configs

arm() {  # name minutes command...
  local name=$1 min=$2; shift 2
  local reg att rc oc
  reg=$($RL run register --task T-0040 --trial --request-id "t0040-v2-$name" --minutes "$min" --split dev \
        --commit "$COMMIT" --resource local --config "{\"arm\": \"$name\"}" 2>&1)
  att=$(echo "$reg" | grep -o 'ATT-[0-9]*-[0-9]*' | head -1)
  [ -n "$att" ] || { echo "register failed for $name: $reg" >> "$O/status"; return 1; }
  echo "$name start $att $(date -u +%H:%M:%S)" >> "$O/status"
  "$@" > "$O/$name.out" 2>&1; rc=$?
  oc=success; [ $rc -ne 0 ] && oc=failed
  for try in 1 2 3; do
    $RL run record --attempt "$att" --state ended --outcome "$oc" --exec-kind local_process \
      --exec-namespace "$(hostname):t0040-pilot-v2" --exec-id "$name" --exec-locator "$O/$name" \
      --note "rc=$rc" >> "$O/status" 2>&1 && break
    sleep 10
  done
  echo "$name rc=$rc $att $(date -u +%H:%M:%S)" >> "$O/status"
  return $rc
}

arm prefix 45 $PY research/work/T-0040/pilot/pilot.py prefix --config src/physopt/configs/p1_prefix/r4_v2.yaml --out "$O/r4" || exit 1
arm fast_3e-4 25 $D --config $C/fast.yaml --parent "$O/r4/ckpt" --out "$O/fast_3e-4" || exit 1
arm fast_1e-4 25 $D --config $PC/fast_lr1.0e-4.yaml --parent "$O/r4/ckpt" --out "$O/fast_1e-4" || exit 1
arm fast_6e-4 25 $D --config $PC/fast_lr6.0e-4.yaml --parent "$O/r4/ckpt" --out "$O/fast_6e-4" || exit 1
LR=$($PY research/work/T-0040/pilot/choose_lr.py "$O") || { echo "choose_lr failed" >> "$O/status"; exit 1; }
echo "chosen lr $LR" >> "$O/status"
case $LR in
  3e-4) SC=$C/slow.yaml; FC=$C/fast.yaml ;;
  1e-4) SC=$PC/slow_lr1.0e-4.yaml; FC=$PC/fast_lr1.0e-4.yaml ;;
  6e-4) SC=$PC/slow_lr6.0e-4.yaml; FC=$PC/fast_lr6.0e-4.yaml ;;
esac
arm "slow_$LR" 25 $D --config $SC --parent "$O/r4/ckpt" --out "$O/slow_$LR" || exit 1
arm "fastpert_$LR" 15 $PY research/work/T-0040/pilot/pert.py 1374 1e-3 12345 -- run --config $FC \
  --parent "$O/r4/ckpt" --out "$O/fastpert_$LR" --resume "$O/fast_$LR/checkpoints/step-001344" || exit 1
echo done >> "$O/status"
