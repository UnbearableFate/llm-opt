# E-0021 run brief (T-0053), bounded local trial and full GH200 gate (DOC-0106)

Order: inputs → local L4 smoke (trial) → stage on Miyabi → GH200 smoke job (trial) → formal job → fetch →
decide → test check (only after a dev pass) → decide → report. Everything from the sealed commit, unmodified (do
not write into the checkout while anything runs from it). Stop and report at the first failure; do not rerun a
finished formal arm.

**Miyabi access (DOC-0106).** Use the project's existing shared `miyabi-g` Pi-Env MCP connection
for staging, remote commands, PBS submission/status and file transfer. Use the PBS tools or execute
the PBS commands on the remote host through that connection. Put PBS stdout in a writable path
outside the staged checkout and outside the empty job-output directory.

**Local GPU use (DOC-0106).** Obtain the coordinator's slot and confirm that the L4 is idle before each
use. The random-direction smoke takes about two minutes. Bound its GPU process at 240 seconds.
If a GPU task is projected to exceed five minutes, stop and refer it to the scientist for Miyabi routing.
Before a conditional test evaluation, check its projected duration using the observed evaluation timings.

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
export TMPDIR=/home/yu/workspace/llm-opt-runs/tmp/T-0053-trial TORCHINDUCTOR_CACHE_DIR=/home/yu/workspace/llm-opt-runs/tmp/T-0053-trial/inductor
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 PHYSOPT_DATA_ROOT=/home/yu/workspace/llm-opt-data
mkdir -p "$TMPDIR"
SR4=$(ls -d "$E20L"/smoke/r4/*/checkpoints/step-000100)
test "$(echo "$SR4" | wc -l)" = 1
FREEZE=research/work/T-0052/frozen.json
sha256sum "$FREEZE"
uv run --frozen python -m physopt.experiments.h06_p1_evidence verify-data --manifest src/physopt/configs/data/v2.json
```

Use the accepted freeze (SHA-256 `0043fb19a865727705862109dee57ca530ba5d966692521b7a7ea47184682716`).
On Miyabi verify the same hash on `$M20/frozen.json` and read the formal R4 path from its
`r4_checkpoint` field. Verify the step-006103 manifest and payload before submission.

## 2. Local random-direction smoke

Register a local design trial named `smoke_l4_rand`. Use a fresh output directory for each
attempt. Preserve the original partial trial RES-0411 in `$OUT/smoke_l4`.

```bash
S="$OUT/smoke_l4_rand-${ATT:?set the registered attempt ID}"
mkdir "$S"
cp "$FREEZE" "$S/frozen.json"
export PHYSOPT_LEDGER="$S/ledger.jsonl"
E="uv run --frozen python -m physopt.experiments.h06_p1_evidence"
$E configs --frozen "$FREEZE" --out-dir "$S/configs"
timeout -k 5s 240s uv run --frozen python -m physopt.experiments.h06_p1 run \
    --config "$S/configs/smoke/rand.yaml" --parent "$SR4" --out "$S/rand"
$E local-smoke-check --runs "$S" --frozen "$FREEZE"
```

Record the command status, elapsed seconds, resolved config, metrics, evaluations, result and
`local_smoke_check.json`. A timeout or failed check stops the trial. Pairing and matched extra
updates are assessed in the full GH200 smoke below.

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
# On Miyabi through the shared Pi-Env connection, with the variables above:
mkdir -p "$M"
cd "$SRC"
qsub -q regular-g -W group_list=xg24i002 -l walltime=00:15:00 -o "$M/pbs-smoke.out" \
  -v "H06_MODE=smoke,H06_WORKSPACE=$H06_WORKSPACE,H06_PARENT=$R4,H06_FROZEN=$M20/frozen.json,H06_OUT=$M/smoke_gh200,PHYSOPT_DATA_ROOT=$PHYSOPT_DATA_ROOT,SR_COMMIT=$SR_COMMIT" \
  ops/miyabi_h06_p1.pbs
```

The job ends with the full five-arm `smoke-check` and `estimate` on its own output; it exits non-zero if the check
fails or the estimate is over budget. Read `$M/smoke_gh200/{smoke_check,estimate}.json`, `job.txt` (GH200, arm
start/end) and `data_verify.txt` (`ok`), and record the trial attempt with both. `estimate` scales each smoke
cost by its formal count: setup once per arm, ordinary steps × 3051, on w = 0.1 arms the refresh-grid steps × 11
and the ramp-end step × 1 (priced separately), evaluations × 12, checkpoints × 2, plus the job prelude; `walltime` is 1.5 × that, rounded up to
5 min. If `within_budget` is false (over 1 h), stop and report.

## 5. Formal job

After both trial passes, independent review and formal redispatch: register the five attempts, then submit as in § 4 with
`-o "$M/pbs-formal.out"`, `H06_MODE=formal`, `H06_OUT=$M/formal`, `H06_SMOKE=$M/smoke_gh200`, `-l walltime=<estimate.json walltime>`.
The job re-runs the smoke check on `H06_SMOKE` against its frozen.json and stops before any arm if it fails. Do not poll in a tight loop: query the job through the shared Pi-Env connection at intervals of
about a tenth of the walltime. After it ends: `job.txt` lists five `end` lines; each `<arm>/result.json` has
status `complete`; the job's exit status is 0.

## 6. Fetch, decide, test check

Use the shared Pi-Env transfer tools to fetch the formal logs, configs, ledgers and results into
`$OUT/formal`; fetch the five step-003051 checkpoints for the conditional test check on a dev pass.

```bash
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
(jsonl, results, step-003051 checkpoints) and the Miyabi copies until T-0040 accepts; remove the task-owned temporary directory after use.
