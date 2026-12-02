# T-0051 · E-0019 execution brief (H02-P1 sweep on Miyabi GH200: 100M prefix, β1 × K forks, C1 analysis)

Manifest: `src/physopt/configs/h02_p1/sweep/arms.yaml` (read it first: arms, fork outcomes, the decision rule).
Driver: `src/physopt/experiments/h02_p1/sweep.py` (`run-arm --arm A --out OUT`, `analyze --out OUT`). Recipe:
`src/physopt/configs/h02_p1/sweep/gh200_prefix.yaml`. PBS: `ops/miyabi_h02_p1.pbs` → `ops/miyabi_h02_p1_common.sh`
with `H02_DRIVER=sweep`. Run only the sealed commit of this task. Do not change code, constants, arms or the rule; if
something blocks, block the task and say what.

## Before the first job

1. Stage the sealed commit on Miyabi as `rl compute steps --attempt <ATT>` prints for resource `miyabi` (code by
   git; detached read-only worktree). Frozen environment `/work/xg24i002/x10041/llm-opt/envs/<lock12>-cu130` (the
   script derives it from the commit's `uv.lock` and refuses a missing one); do not install anything into it.
2. Data v2 is on Miyabi: `PHYSOPT_DATA_ROOT=/work/xg24i002/x10041/llm-opt/data/59c327ffc4cf` (holds `v2/`). Every
   arm checks size and SHA256 of the text train and dev files against `src/physopt/configs/data/v2.json` before it
   starts and fails otherwise; if that check fails, block (do not copy or rebuild data).
3. Output root `H02_OUT=/work/xg24i002/x10041/llm-opt/runs/e0019-<commit12>` (one directory for all arms; each
   arm writes `H02_OUT/<arm>/`; the rows read `H02_OUT/prefix/result.json` and its checkpoint).
   `H02_WORKSPACE=/work/xg24i002/x10041/llm-opt`.

## Order (one arm per job, one GH200 each, at most 4 jobs at once)

1. `smoke` alone (walltime 20 min). It must end with status complete (the job exits 0 and prints
   `{"arm": "smoke", "status": "complete"}`). Otherwise stop and block with the log.
2. `prefix` alone (walltime 18 min). It refuses to start without a complete `H02_OUT/smoke/result.json`. A failed
   prefix (status failed: an instability, fewer than 6104 updates, no checkpoint, non-finite dev NLL) stops the
   experiment: block with its result.json.
3. The five row jobs `row_b0.8`, `row_b0.9`, `row_b0.95`, `row_b0.98`, `rep_b0.9` (walltime 25 min each; at most
   4 at once, so the fifth goes in when one ends). Each runs five forks one after another from the prefix
   checkpoint.

E-0017 estimates 10.49 min of training for the prefix and 12.86 min per row from measured step times. Requests allow for staging, checkpoint I/O and dev evaluations. The seven first requests total 163 min. Even with one 1.5× retry each, the maximum is under 7 GH200 h.

Queues (Miyabi-G, 2026-12-02: small-g has a backlog of about 15 h; debug-g allows at most 30 min, short-g at most
8 h; the queue is a submission choice, not part of the design). `smoke`: debug-g. `prefix` and the rows: debug-g if
their walltime below is at most 30 min, otherwise short-g, with the walltime given here (measured, about 1.5x).
Do not lengthen or split a job to fit a queue. To keep the chain short, submit `prefix` as soon as `smoke` is
imported, and submit four row jobs right after the prefix job is accepted, each with
`-W depend=afterok:<prefix job id>` (they start when the prefix ends with exit 0; the job exits non-zero for any
status other than complete, and PBS then deletes the dependants: end their registered attempts as withdrawn). The
fifth row (`rep_b0.9`) goes in with `-W depend=afterany:<the first row's job id>`, so at most four run at once.

Submission: environment variables `H02_DRIVER=sweep`, `H02_ARM`, `H02_OUT`, `H02_WORKSPACE`, `PHYSOPT_DATA_ROOT`,
`SR_ATTEMPT_ID`, `SR_COMMIT` (nothing else that changes the driver). Register each attempt
(`rl run register --task T-0051 --arm <arm> --seed 0 --resource miyabi ...`, without `--config`) just before its job
is submitted; one attempt per arm.

Outcomes. A diverged fork (an instability, see `fork_outcomes` in the manifest) is a result: the row is still
complete and nothing is retried. A row job that exits non-zero with a result.json whose `problems` list error, short
or unpaired forks is not a result: stop submitting and block with the result.json and log (it is a bug or a resource
stop). A job that ends without a result.json (walltime kill, node or scheduler failure, never started,
module/staging error) is not a result: rerun it once as a new attempt with 1.5x the walltime; if that one also
ends without a result, block. A Python traceback without result.json: block with the log.

Do not delete anything under `H02_OUT` (the prefix checkpoint is needed by the next stage; deleting checkpoints or
logs needs the user's decision).

## After

- Fetch each finished arm's directory `H02_OUT/<arm>/` to `research/work/T-0051/e0019/<arm>/` (same layout, every
  file except `checkpoints/` directories, e.g. `rsync -a --exclude checkpoints/ miyabi-g:$H02_OUT/<arm>/ ...`), plus
  the PBS logs into `research/work/T-0051/e0019/logs/`. Do not commit checkpoints.
- `rl run import-result` each attempt's fetched `manifest.json`. Every artifact must come back `verified_locally`
  and the result usable (no arm, seed, split or config mismatch). Check this on `smoke` before submitting `prefix`;
  if it is not usable, stop and block with the import output.
- Analysis on this machine, on the fetched files (no GPU):
  `uv run --frozen python -m physopt.experiments.h02_p1.sweep analyze --out research/work/T-0051/e0019`
  writes `analysis.json` and `analysis.md` there. Run it only when all five rows are fetched (with fewer it says
  not_evaluable).
- `research/work/T-0051/REPORT.md`: commit, environment (env name, GPU, torch, CUDA), PBS jobs with wall time and
  queue per attempt, GPU·h by `resources_used.walltime` (failed and rerun jobs included), the prefix (wall time,
  dev NLL, last-100-logged train loss, max spike), per row the fork outcomes and wall seconds, `analysis.md` as it
  is (τ, dL table, peaks, spike checks, shapes, the C1 outcome and the bands), and anything that differed from this
  brief. No interpretation beyond what the manifest's decision rule says.
