# T-0048 · E-0017 execution brief (H02-P1 calibration on Miyabi GH200)

Manifest: `src/physopt/configs/h02_p1/calib/arms.yaml` (read it first). Driver:
`src/physopt/experiments/h02_p1/calib.py`. PBS: `ops/miyabi_h02_p1.pbs` → `ops/miyabi_h02_p1_common.sh`.
Run only the sealed commit of this task. Do not change code, constants, arms or the LR rule; if something blocks,
block the task and say what.

## Before the first job

1. Stage the sealed commit on Miyabi as `rl compute steps --attempt <ATT>` prints for resource `miyabi`
   (code by git; detached read-only worktree). Use the frozen environment
   `/work/xg24i002/x10041/llm-opt/envs/0c24bf4b58d2-cu130` (the lock of this commit; the script refuses another).
   Check on the login node that it has pytest: `<env>/bin/python -m pytest --version`; if not, block (the
   `gpu_tests` arm needs it; do not install anything into the frozen environment).
2. Data: Miyabi has only v1 `text/train` under `/work/xg24i002/x10041/llm-opt/data/4285c08cfa03/v1/text/`. Copy the
   five v1 `text/dev.*` files from `/home/yu/workspace/llm-opt-data/v1/text/` to that directory (same names). Every LR
   arm checks size and SHA256 of all text train and dev files against `src/physopt/configs/data/v1.json` before it
   starts and fails otherwise. `PHYSOPT_DATA_ROOT=/work/xg24i002/x10041/llm-opt/data/4285c08cfa03`.
3. Output root `H02_OUT=/work/xg24i002/x10041/llm-opt/runs/e0017-<commit12>` (one directory for all arms; every arm
   writes `H02_OUT/<arm>/`). `H02_WORKSPACE=/work/xg24i002/x10041/llm-opt`.

Revision 2 (after the gate failure of ATT-0368-1, see GATE_FAILURE.md): `ops/miyabi_h02_p1_common.sh` now exports
`CC=/usr/bin/gcc CXX=/usr/bin/g++` after the module load (it prints both versions into the job log), and
`test_s_blend_equals_the_hand_computation_for_j_1_to_5` allows the FP32 read-back resolution of the applied update.
Stage the new sealed commit and start again from `gpu_tests` (a new run of revision 2; the revision-1 attempt stays as
it is). Same output root naming (`e0017-<commit12>` of the new commit).

Revision 3 (after the gate passed at d498c0f, ATT-0372-1): the manifest lists the concrete arms (`lr_1e-4` ...
`lr_1e-1`, `timing_F_K8`, `timing_F_K64`, `timing_every`, `timing_qr_full_K16`; `rl` matches a run's arm name
exactly) and `gpu_tests` has no `seeds` key. No code, test or job script changed: check with
`git diff d498c0f <sealed commit> -- src/physopt/experiments src/physopt/methods tests ops` (empty). The gate of
revision 2 therefore stands; do not rerun it. Stage the new sealed commit and go on with step 2 (round 1 and timing),
registering each run with its concrete arm name and `--seed 0`; output root `e0017-<commit12>` of the new commit
(the gate's files stay where they are; cite them in the report).

Revision 3, after review RV-0066: the result manifests report each arm's split and config as the manifest declares them
(`calib.arm_identity`; the full run configuration is `run_config`), an LR run that ended by an instability is imported
as a result (status complete, `outcome: failed`), and artifacts are repository paths (see "After"). The code of the
runs themselves (training, evaluation, timing, the LR rule) is unchanged; the gate of revision 2 still stands
(`git diff d498c0f <sealed commit> -- src/physopt/methods tests/methods/h02_refresh/test_h02_[!c]*.py ops` is empty;
only `calib.py`'s manifest writer and its tests changed). Register runs without `--config` (the arm's config is
taken) and with `--seed 0`.

## Order (one arm per job, one GH200 each, at most 4 jobs at once)

1. `gpu_tests` alone. It must pass (returncode 0, passed > 0, failed 0, errors 0). Record its counts (passed,
   skipped, deselected) and any skip reason. If it fails: stop, block the task with the log.
   At revision 2 the counts must also be exactly the expected ones: 18 selected = 17 passed + 1 skipped (the
   FP64-on-CUDA case of `test_h02_equivalence.py`), 165 deselected, 0 failed, 0 errors. Any other count (fewer
   selected, another skip) blocks the task before any LR or timing arm, like a failure. Before submitting the next
   arms, write the counts and the job log's `CC=... CXX=...` version line into `research/work/T-0048/REPORT.md`
   (a first section; the rest of the report follows at the end) and commit it.
2. Round 1 and timing together: `lr_3e-4`, `lr_3e-3`, `lr_3e-2`, `timing_F_K8`, `timing_F_K64`, `timing_every`,
   `timing_qr_full_K16` (at most 4 at once).
3. Then repeatedly: fetch or read the LR results, run
   `python -m physopt.experiments.h02_p1.calib next-arms --out $H02_OUT` (on the login node, with the frozen env and
   `PYTHONPATH=src`; it only reads result files) and submit the arms it prints. Stop when it prints nothing.
4. `python -m physopt.experiments.h02_p1.calib summarize --out $H02_OUT` (login node, reads files only).

Submission: environment variables `H02_ARM`, `H02_OUT`, `H02_WORKSPACE`, `PHYSOPT_DATA_ROOT`, `SR_ATTEMPT_ID`,
`SR_COMMIT` (and nothing that changes the driver). Walltime: first jobs `gpu_tests` 15 min, LR 20 min, timing 10 min;
after the first LR arm and the first timing arm have finished, size the rest at about 1.5x their measured wall time.
Register each attempt (`rl run register --task T-0048 --arm <arm> --seed 0 --resource miyabi ...`) just before its
job is submitted; one attempt per arm. A failed LR run (its result.json says `failed`, an instability) is a result:
do not retry it. A job that ends without a result.json (walltime kill, node or scheduler failure, never started,
module/staging error) is not a result: rerun it once as a new attempt of the same run with 1.5x the walltime; if
that one also ends without a result, block the task. If an arm exits with a Python traceback that is not an
instability (no result.json is written then), stop submitting and block the task with the log: it is a bug.

## After

- Fetch each finished arm's whole directory `H02_OUT/<arm>/` to `research/work/T-0048/e0017/<arm>/` (same layout,
  every file, e.g. `scp -r` or `rsync -a` over `ssh miyabi-g`; LR arms: result.json, manifest.json, steps.jsonl,
  reports.jsonl; timing arms: result.json, manifest.json, `<mode>/result.json`, `<mode>/steps.jsonl`), plus
  `summary.json`, `summary.md` and the PBS logs into `research/work/T-0048/e0017/`. Since this change (RV-0066) the result
  manifests name their artifacts as these repository paths with blake2b digests, so the import verifies the fetched
  copies.
- `rl run import-result` each attempt's fetched `manifest.json`. Every artifact must come back `verified_locally`
  and the result usable (no arm, seed, split or config mismatch). Check this on the first LR arm and the first
  timing arm that finish, before submitting any further arm; if either is not usable, stop and block with the
  import output. (The revision-2 gate files under `e0017/r2/` stay as they are.)
- `research/work/T-0048/REPORT.md`: commit, environment (env name, GPU, torch, CUDA), PBS jobs with wall time and
  queue per attempt, GPU·h by `resources_used.walltime` (failed and withdrawn jobs included), the gpu_tests counts,
  the LR table and the choice exactly as `summarize` gives it, the timing table, the stage-cost estimate, and anything
  that differed from this brief. No interpretation beyond what the manifest's decision rules say.
