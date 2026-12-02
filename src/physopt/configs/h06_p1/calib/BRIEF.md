# E-0020 run brief (T-0052), revision 2: Miyabi GH200

Order: local L4 smoke (trial) → stage on Miyabi → GH200 smoke job (trial) → r4 job → calib job → fetch →
report. Everything from the sealed commit, unmodified (do not write into the checkout while anything runs from
it). Stop and report at the first failure; do not rerun a finished arm or stage (choices.json refuses a changed
choice). The commands of every stage are in `ops/h06_p1_calib_stages.sh`; do not type them by hand.

**Miyabi access:** `ssh miyabi-g` only (qsub, qstat, scp/rsync); close sessions when done; no `miyabi-g` MCP
server for your session (docs/constraints.md). The staging script printed by `rl compute steps miyabi --attempt
ATT` can run as `ssh miyabi-g bash -s < script`. PBS: `qsub -q regular-g -W group_list=xg24i002`.

**Local GPU:** the L4 is shared and now only for tests and smokes. Ask the coordinator before the smoke (~3 min,
~7 GB), check `nvidia-smi --query-gpu=memory.free,utilization.gpu --format=csv`, one process at a time.

**Attempts:** trials with `rl run register --trial`; the r4 job is one attempt (`--arm r4`); the calib job's arms
share one PBS job, so register their attempts (`--arm <arm> --seed 0 --split dev --resource miyabi --minutes
<queue wait + walltime>`; tune_cap1 only if the job runs it) right before its `qsub` and record each after the
job (PBS job id, walltime, outcome). Retry a LOCKED store; check every `rl` exit status.

## 1. Local L4 smoke (trial)

```bash
set -euo pipefail
export OUT=/home/yu/workspace/llm-opt-runs/T-0052/calib
export TMPDIR=/home/yu/workspace/llm-opt-runs/tmp/T-0052 TORCHINDUCTOR_CACHE_DIR=/home/yu/workspace/llm-opt-runs/tmp/T-0052/inductor
mkdir -p "$TMPDIR"     # PHYSOPT_DATA_ROOT: default /home/yu/workspace/llm-opt-data
uv run --frozen physopt data verify --manifest src/physopt/configs/data/v2.json
PY="uv run --frozen python" ops/h06_p1_calib_stages.sh smoke "$OUT"     # ends with smoke-check (exit 1 = failed)
```

Locally `smoke-check` gates on the functional checks only (`functional_passed`); its walltime numbers are L4
timings and are not used. Record the trial with `$OUT/smoke/smoke_check.json` (checks, units). Keep `$OUT/smoke/r4` (E-0021's local smoke uses its step-000100 checkpoint as a parent); remove the fork
checkpoints `$OUT/smoke/{fast,ctrl,extra}/checkpoints`.

## 2. Stage on Miyabi

Stage the sealed commit as `rl compute steps miyabi --attempt ATT` prints (push, fetch, read-only worktree
`SRC=/work/xg24i002/x10041/llm-opt/src/<sha>`). Check that `git -C $SRC rev-parse --short=12 HEAD:uv.lock` names
an existing env `/work/xg24i002/x10041/llm-opt/envs/<lock>-cu130` (0c24bf4b58d2 at design time); if not, build it
as src/physopt/configs/e3/BRIEF.md says, from the staged snapshot. Submit from `$SRC` (it becomes
`PBS_O_WORKDIR`). Job inputs (`qsub -v`), the same for all three jobs except `H06_STAGE`:

| Variable | Value |
| --- | --- |
| `H06_STAGE` | `smoke`, `r4` or `calib` |
| `H06_WORKSPACE` | `/work/xg24i002/x10041/llm-opt` |
| `H06_OUT` | `/work/xg24i002/x10041/llm-opt/runs/T-0052/calib` (one directory shared by the stages) |
| `PHYSOPT_DATA_ROOT` | `/work/xg24i002/x10041/llm-opt/data/59c327ffc4cf` |
| `SR_COMMIT` | the full sealed sha |

## 3. GH200 smoke job (trial)

```bash
ssh miyabi-g "cd $SRC && qsub -q regular-g -W group_list=xg24i002 -l walltime=00:20:00 \
  -o \"$H06_OUT/pbs-smoke.out\" \
  -v H06_STAGE=smoke,H06_WORKSPACE=...,H06_OUT=...,PHYSOPT_DATA_ROOT=...,SR_COMMIT=... ops/miyabi_h06_p1_calib.pbs"
```

The job ends with `smoke-check --gate-budget`, non-zero if a check fails, a job's walltime exceeds its limit
(r4 1 h, calib 2 h) or both together exceed 2.25 h. Read `$H06_OUT/smoke/smoke_check.json`: `checks`, `costs`,
`arms`, `jobs.r4.walltime`, `jobs.calib.walltime`, `planned_walltime_s`. Record the trial with it. If `passed`
is false, stop and report.

## 4. r4 job, then calib job

Gate: both smoke trials (§1 L4, §3 GH200) recorded as passed, with their checks and matched ctrl/extra units.
Before each submission (RV-0067#F3), add up the GH200 time already used by every E-0020 attempt, including the
smoke and any failed or withdrawn jobs. Use PBS `resources_used.walltime` × nodes from `qstat -f -H <job>`.
Submit only if the time already used plus the requested walltime fits within 2.5 GH200·h. Before submitting r4,
include the requested calib walltime as well. If the total exceeds the ceiling, stop and report. Write the
running total into the attempt note.

Register the r4 attempt and submit with `H06_STAGE=r4`, `-l walltime=<jobs.r4.walltime>`, and
`-o "$H06_OUT/pbs-r4.out"`. Then register the calib attempts and submit with `H06_STAGE=calib`,
`-l walltime=<jobs.calib.walltime>`, `-o "$H06_OUT/pbs-calib.out"`, and `-W depend=afterok:<r4 job>`
(or after the r4 job ends). Check active jobs with `ssh miyabi-g qstat -f <job>` at intervals of about
a tenth of the walltime. Use `ssh miyabi-g qstat -f -H <job>` for completed jobs.

Checks: r4 exit reason `steps_reached` at step 6103 with 99,991,552 committed tokens (`$H06_OUT/r4.log`, its
result); each calibration fork's result.json status `complete` (tuning arms `paused` at 1830 is expected) and
its eval.jsonl ends at its stop step; `choices.json` and `frozen.json` exist; `stages.txt` ends with `calib end`.
Fastpert delivery check (RV-0059): fastpert's V_end differs from fast's after 1374 and n̂ > 0.

## 5. Fetch and report

```bash
rsync -a --exclude 'checkpoints' --exclude 'tmp-*' miyabi-g:$H06_OUT/ $OUT/miyabi/
```

Keep everything on Miyabi, in particular `$H06_OUT/r4/*/checkpoints/step-006103` and `$H06_OUT/frozen.json`:
E-0021 runs from them there (do not delete). Report in research/work/T-0052/REPORT.md: both smoke checks,
PBS job ids with walltimes and GH200·h (all attempts, failed included), the choices with their inputs,
frozen.json and its sha256, per-arm final evals and wall times. Afterwards remove local `$TMPDIR`.
