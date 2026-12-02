#!/usr/bin/env bash
# Attempt 2 of the BRIEF.md arm loop (after the ENOSPC infrastructure failure of attempt 1).
# Same commands as the brief; additions: wait for free space on /, TMPDIR on NFS (scientist-H1 OK),
# rl register/record per arm; cpu_contracts and stock_adapter_cpu are new attempts of RUN-0101 / RUN-0102.
cd /home/yu/workspace/llm-opt-worktrees/T-0023 || exit 90
RL=/home/yu/workspace/smooth-research/dist/claude/plugins/smooth-research/bin/rl
SCR=/tmp/claude-1056/-home-yu-workspace-llm-opt-worktrees-T-0023/69d64e34-3506-48ad-81bb-4b203e4c5b3e/scratchpad

# 1. wait until / has >= 50 GB free (scientist-H1: "wait until df -h / shows >= 50 GB free"); give up after 3 h
deadline=$(( $(date +%s) + 10800 ))
while :; do
  free=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
  [ "${free:-0}" -ge 50 ] && break
  if [ "$(date +%s)" -ge "$deadline" ]; then echo "GAVE UP waiting for space: / has ${free}G free"; exit 91; fi
  sleep 30
done
echo "=== / has ${free}G free $(date -u +%FT%TZ)"

export OMP_NUM_THREADS=2
export TMPDIR=/home/yu/workspace/llm-opt-runs/tmp-T-0023
mkdir -p "$TMPDIR"
git submodule update --init
if [ -n "$(git status --porcelain)" ]; then echo "STOP: tree not clean"; git status --porcelain; exit 92; fi
SHA=$(git rev-parse --short HEAD)
OUT=/home/yu/workspace/llm-opt-runs/e2-out-$SHA
mkdir -p "$OUT"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv   # L4 must be free before the L4 arms
declare -A MIN=([cpu_contracts]=25 [stock_adapter_cpu]=8 [grouping]=4 [recipes]=3 [owner_w2]=8 [owner_resume_w2]=5
                [routing_counts]=4 [clipping]=4 [stock_adapter_l4]=8 [l4_resume_dense_soap_det]=15
                [l4_resume_m67_hash_muon_det]=15 [l4_runs]=45)
declare -A RUNID=([cpu_contracts]=RUN-0101 [stock_adapter_cpu]=RUN-0102)
for arm in cpu_contracts stock_adapter_cpu grouping recipes owner_w2 owner_resume_w2 routing_counts \
           clipping stock_adapter_l4 l4_resume_dense_soap_det l4_resume_m67_hash_muon_det l4_runs; do
  runflag=()
  [ -n "${RUNID[$arm]:-}" ] && runflag=(--run "${RUNID[$arm]}")
  reg=$($RL run register --task T-0023 --request-id "T0023-$arm-2" --arm "$arm" --minutes "${MIN[$arm]}" "${runflag[@]}" 2>&1)
  echo "$reg"
  ATT=$(echo "$reg" | grep -o 'ATT-[0-9]*-[0-9]*' | head -1)
  if [ -z "$ATT" ]; then echo "STOP: could not register $arm"; exit 93; fi
  echo "=== $arm $ATT start $(date -u +%FT%TZ)"
  echo "$arm $ATT" >> "$SCR/attempts.txt"
  $RL run record --attempt "$ATT" --state running --source "e2_m2 run-arm" --exec-kind local_process --exec-namespace "$(hostname)" --exec-id "wrapper-$$" 2>&1 | tail -2
  uv run --frozen python -m physopt.experiments.e2_m2 run-arm --arm "$arm" --out "$OUT"
  rc=$?
  echo "=== $arm $ATT exit $rc $(date -u +%FT%TZ)"
  if [ $rc -eq 0 ]; then
    $RL run record --attempt "$ATT" --state ended --outcome success --source "e2_m2 run-arm" 2>&1 | tail -2
  else
    $RL run record --attempt "$ATT" --state ended --outcome failed --source "e2_m2 run-arm" --note "run-arm exit $rc" 2>&1 | tail -2
    echo "STOP: $arm exited $rc"
    exit $rc
  fi
done
echo "ALL ARMS DONE $(date -u +%FT%TZ)"
