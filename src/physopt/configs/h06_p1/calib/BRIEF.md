# E-0020 run brief (T-0052)

Run every stage of arms.yaml in order, once, on the local L4, from a clean checkout of the sealed commit (do not
write into that checkout while stages run: provenance would turn dirty). One attempt per arm stage:
`rl run register --task T-0052 --arm <arm> --seed 0 --split dev --commit <sealed> --resource local --minutes <m>`
just before the stage, `rl run record ... --state ended --outcome ...` right after it (retry a LOCKED store).

**GPU etiquette:** the L4 is shared. Ask the coordinator before starting (expected ~2.6 h, ~7 GB, one process at a
time), check `nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv` and `--query-compute-apps`, and do
not start while another job is queued ahead of you. Note in the delivery if the card was shared during a stage.

```bash
set -euo pipefail                 # stop at the first failed stage (manifest stop_when)
export OUT=/home/yu/workspace/llm-opt-runs/T-0052/calib
export TMPDIR=/home/yu/workspace/llm-opt-runs/tmp/T-0052 TORCHINDUCTOR_CACHE_DIR=/home/yu/workspace/llm-opt-runs/tmp/T-0052/inductor
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2      # PHYSOPT_DATA_ROOT: default /home/yu/workspace/llm-opt-data
mkdir -p "$OUT/r4" "$TMPDIR"
uv run --frozen physopt data verify --manifest src/physopt/configs/data/v2.json
uv run --frozen physopt run --config src/physopt/configs/p1_prefix/r4_v2.yaml --runs-root "$OUT/r4" --ledger "$OUT/r4/ledger.jsonl"
C="uv run --frozen python -m physopt.experiments.h06_p1_calib"
for a in fast_1e-4 fast_3e-4 fast_6e-4; do $C arm $a --out "$OUT"; done
$C choose lr --out "$OUT"
$C arm slow --out "$OUT"; $C arm fastpert --out "$OUT"
$C choose margin --out "$OUT"
for a in tune_c0.1_a0.25 tune_c0.1_a1 tune_c1_a0.25 tune_c1_a1; do $C arm $a --out "$OUT"; done
$C choose control --out "$OUT"          # if it prints "next": run tune_cap1, then choose control again
# only when asked:  $C arm tune_cap1 --out "$OUT"; $C choose control --out "$OUT"
$C freeze --out "$OUT"
```

Checks before delivery: R4 exit reason `steps_reached` at step 6103 with 99,991,552 committed tokens; each fork
arm's result.json status `complete` (tuning arms `paused` at 1830 is expected) and its eval.jsonl ends at its stop
step; `choices.json` and `frozen.json` exist. Deliver frozen.json, choices.json, the per-arm final evals and wall
times (a short REPORT.md in research/work/T-0052/), and keep the R4 checkpoint: E-b reuses it (do not delete).
Afterwards remove `$TMPDIR` (chmod -R u+w first if needed).
