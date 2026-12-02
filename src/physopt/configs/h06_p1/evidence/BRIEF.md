# E-0021 run brief (T-0053), revision 2: R4 and frozen.json from E-0020 on Miyabi

Order: inputs → local L4 smoke (trial) → stage on Miyabi → GH200 smoke job (trial) → formal job → fetch →
decide → test check (only after a dev pass) → decide → report. Everything from the sealed commit, unmodified (do
not write into the checkout while anything runs from it). Stop and report at the first failure; do not rerun a
finished formal arm.

**Miyabi access:** use `ssh miyabi-g` (qsub, qstat, scp/rsync) and close the session when done. Do not register a
`miyabi-g` MCP server for your session (docs/constraints.md: the shared ssh connection allows 10 sessions). The
staging script printed by `rl compute steps miyabi --attempt ATT` can run as `ssh miyabi-g bash -s < script`.
PBS: `qsub -q regular-g -W group_list=xg24i002`.

**Local GPU etiquette:** the L4 is shared and only for tests, smokes and short checks (constraint 36adc0c: GPU
runs over 10 minutes go to Miyabi). Ask the coordinator before each L4 use (smoke ~3 min, test check ~5 min,
~7 GB), check `nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv`, one process at a time.

**Attempts:** trials with `rl run register --trial`; the five formal arms share one PBS job, so register their
five attempts (`--arm <arm> --seed 0 --split dev --resource miyabi --minutes <queue wait + walltime>`) right
before `qsub`, and record each (`rl run record ... --state ended --outcome ...`, PBS job id, walltime) after the
job. Retry a LOCKED store; check every `rl` exit status.

## 1. Inputs

E-0020 (T-0052, revision 2) ran on Miyabi; its outputs stay there and are used in place.

```bash
set -euo pipefail
export M20=/work/xg24i002/x10041/llm-opt/runs/T-0052/calib     # E-0020 H06_OUT on Miyabi
export E20L=/home/yu/workspace/llm-opt-runs/T-0052/calib        # E-0020 local OUT (its L4 smoke)
export OUT=/home/yu/workspace/llm-opt-runs/T-0053 M=/work/xg24i002/x10041/llm-opt/runs/T-0053
export TMPDIR=$OUT/tmp TORCHINDUCTOR_CACHE_DIR=$OUT/tmp/inductor CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2
mkdir -p $OUT/tmp $OUT/smoke_l4
R4=$(ssh miyabi-g "ls -d $M20/r4/*/checkpoints/step-006103"); test "$(echo "$R4" | wc -l)" = 1   # formal parent
SR4=$(ls -d $E20L/smoke/r4/*/checkpoints/step-000100); test "$(echo "$SR4" | wc -l)" = 1   # local smoke parent
scp miyabi-g:$M20/frozen.json $OUT/frozen.json; sha256sum $OUT/frozen.json   # note in the report
uv run --frozen python -m physopt.experiments.h06_p1_evidence verify-data --manifest src/physopt/configs/data/v2.json
```

## 2. Local L4 smoke (trial)

```bash
S=$OUT/smoke_l4; cp $OUT/frozen.json $S/frozen.json
E="uv run --frozen python -m physopt.experiments.h06_p1_evidence"; D="uv run --frozen python -m physopt.experiments.h06_p1"
$E configs --frozen $S/frozen.json --out-dir $S/configs
for a in slow fast ctrl rand; do $D run --config $S/configs/smoke/$a.yaml --parent "$SR4" --out $S/$a; done
$D run --config $S/configs/smoke/extra.yaml --parent "$SR4" --out $S/extra --match-control $S/ctrl
$E smoke-check --runs $S              # writes $S/smoke_check.json; exit 1 = a check failed: stop and report
```

`smoke-check` verifies: all five arms `complete` at step 96 with the configs derived from this frozen.json; the
driver summary accepts the pairing; ctrl and rand refreshed exactly on the smoke grid (2 refreshes) and moved
the block only on ramp steps; extra's units equal ctrl's (> 0). Record the trial attempt with the outcome and
the checks (`rl run record ... --outcome "smoke_check passed: ..."`). Then remove `$S/*/checkpoints`. The smoke
configs are smoke forks, so the 100-step R4 of E-0020's smoke is a valid parent here.

## 3. Stage on Miyabi

- Stage the sealed commit as `rl compute steps miyabi --attempt ATT` prints (push, fetch, read-only worktree
  `SRC=/work/xg24i002/x10041/llm-opt/src/<sha>`). Check that `git -C $SRC rev-parse --short=12 HEAD:uv.lock`
  names an existing env `/work/xg24i002/x10041/llm-opt/envs/<lock>-cu130` (0c24bf4b58d2 at design time); if not,
  build it as src/physopt/configs/e3/BRIEF.md says, from the staged snapshot.
- R4 and frozen.json are read in place from E-0020's directory (no copy); do not modify `$M20`.

Job inputs (`qsub -v`): `H06_MODE`, `H06_WORKSPACE=/work/xg24i002/x10041/llm-opt`, `H06_PARENT=$R4`,
`H06_FROZEN=$M20/frozen.json`, `H06_OUT` (an empty directory per job), `PHYSOPT_DATA_ROOT=/work/xg24i002/x10041/llm-opt/data/59c327ffc4cf`,
`SR_COMMIT` (full sha). Submit from `$SRC` (it becomes `PBS_O_WORKDIR`).

## 4. GH200 smoke job (trial)

```bash
ssh miyabi-g "cd $SRC && qsub -q regular-g -W group_list=xg24i002 -l walltime=00:15:00 \
  -v H06_MODE=smoke,H06_WORKSPACE=...,H06_PARENT=...,H06_FROZEN=...,H06_OUT=$M/smoke_gh200,PHYSOPT_DATA_ROOT=...,SR_COMMIT=... \
  ops/miyabi_h06_p1.pbs"
```

The job ends with `smoke-check` (as in § 2) and `estimate` on its own output; it exits non-zero if the check
fails or the estimate is over budget. Read `$M/smoke_gh200/{smoke_check,estimate}.json`, `job.txt` (GH200, arm
start/end) and `data_verify.txt` (`ok`), and record the trial attempt with both. `estimate` scales each smoke
cost by its formal count: setup once per arm, ordinary steps × 3051, on w = 0.1 arms the refresh-grid steps × 11
and the ramp-end step × 1 (priced separately), evaluations × 12, checkpoints × 2, plus the job prelude; `walltime` is 1.5 × that, rounded up to
5 min. If `within_budget` is false (over 1 h), stop and report.

## 5. Formal job

Only after both smoke checks are recorded as passed: register the five attempts, then submit as in § 4 with
`H06_MODE=formal`, `H06_OUT=$M/formal`, `H06_SMOKE=$M/smoke_gh200`, `-l walltime=<estimate.json walltime>`.
The job re-runs the smoke check on `H06_SMOKE` against its frozen.json and stops before any arm if it fails. Do not poll in a tight loop: check `ssh miyabi-g qstat -x <job>` at intervals of
about a tenth of the walltime. After it ends: `job.txt` lists five `end` lines; each `<arm>/result.json` has
status `complete`; the job's exit status is 0.

## 6. Fetch, decide, test check

```bash
rsync -a --exclude 'checkpoints/step-001344' --exclude tmp miyabi-g:$M/formal/ $OUT/formal/
E="uv run --frozen python -m physopt.experiments.h06_p1_evidence"
$E decide --runs $OUT/formal          # writes decision_dev.json; status null = dev passed, test check due
$E test-eval --runs $OUT/formal       # local L4 (ask the coordinator); opens the test split only after a dev pass
$E decide --runs $OUT/formal          # if test_eval.json exists: writes decision.json with the final status
```

`test-eval` refuses a second run (test_eval.json or test_eval.started exists). If it stops after writing
test_eval.started without test_eval.json, do not retry: report it to the scientist with the
`final_test_access` events. Do not open the test split any other way.

## Report

research/work/T-0053/REPORT.md: the frozen.json sha256, both smoke checks, PBS job ids with walltimes and GPU·h
(all attempts, failed included), the per-arm final dev V_A/V_B/V_end and wall times, `decision_dev.json` (and
`decision.json` / `test_eval.json` if run), the driver summary and diagnostics sections. Keep `$OUT/formal`
(jsonl, results, step-003051 checkpoints) and the Miyabi copies until T-0040 accepts; remove `$OUT/tmp`.
