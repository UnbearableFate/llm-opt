# T-0048 · E-0017@3 handoff at the user's pause (2026-12-02 06:15 UTC, 15:15 JST)

Written for whoever resumes (researcher-T-0048 after a restart, or another session). The user paused the work: submitted jobs
finish, nothing new is submitted, no new GPU task or arm starts. Nothing was submitted after 05:49 UTC.
Read with: `research/work/T-0048/BRIEF.md` (DOC-0077@4, the procedure), `REPORT.md` (section 1 = gate), the manifest
`src/physopt/configs/h02_p1/calib/arms.yaml`.

## 1. Current state

- T-0048 is active, held by researcher-T-0048; the experiment is E-0017@3 (scientist-H1.2.1). Design commit
  `2c5a77e1e16b96fb8590635ee2502c4af6b8bc37` (rev 3, review RV-0066 passed; RV-0063 passed for rev 2). Open medium/high findings: none.
- Gate: `gpu_tests` passed at rev 2 (ATT-0372-1, job 4360958.opbs, 17 passed / 1 skipped / 165 deselected, 0 failed, 0 errors,
  `CC=/usr/bin/gcc (11.4.1) CXX=/usr/bin/g++ (11.4.1)`). It stands for rev 3: no GPU code, test or job script changed
  (`git diff d498c0f 2c5a77e -- src/physopt/methods 'tests/methods/h02_refresh/test_h02_[!c]*.py' ops` is empty, checked 05:47 UTC).
  Counts and the compiler line are in REPORT.md section 1. Do not rerun it.
- Round 1 is 2 of 7 arms submitted (`lr_3e-4`, `timing_F_K8`); both still queued, no GPU time used by them. Not yet submitted:
  `lr_3e-3`, `lr_3e-2`, `timing_F_K64`, `timing_every`, `timing_qr_full_K16` (the brief wants the first LR and the first timing arm
  imported and checked before any further arm).
- GPU·h used so far 0.0267 (U-0028 0.0103 rev-1 gate, U-0033 0.0164 rev-2 gate) of the 1.5 cap (estimate 0.8).
- History of this task: rev 1 gate failed (ATT-0368-1: Inductor used nvc++, one S-blend tolerance miss; GATE_FAILURE.md), rev 2 fixed
  both and passed, rev 3 made the manifest arm names concrete after my question (arm names must equal the manifest's exactly).

## 2. Jobs in flight (both submitted 05:48-05:49 UTC with `qsub` over `ssh miyabi-g`, queue `debug-g`, group xg24i002, select=1)

| arm | attempt / run | PBS job | walltime asked | scheduler's start estimate at 06:13 UTC (unreliable: the rev-1 gate job was estimated 16:00, then 14:00 JST and started 13:34 after a 1 h wait; the rev-2 gate waited 9 min) |
|---|---|---|---|---|
| lr_3e-4 | ATT-0381-1 / RUN-0381 | 4361647.opbs | 00:20:00 | 12/02 19:22 JST |
| timing_F_K8 | ATT-0382-1 / RUN-0382 | 4361649.opbs | 00:10:00 | 12/02 15:41 JST |

- Both recorded as `queued` (observations by source `ssh-qsub`); `rl run handled` set their expected end to about 10:13 UTC.
- Who records the result: the researcher. Nothing reports the end of an ssh/qsub job to `rl`; the executor notification does not apply.
  Look yourself: `ssh miyabi-g 'qstat -f 4361647.opbs 4361649.opbs'` (running or queued) or `qstat -f -H <id>` (finished: `job_state = F`,
  `Exit_status`, `resources_used.walltime`, `stime`). `tools/waitjob.sh <ids>` prints state changes (run it as a background monitor).
  Then `rl run record --attempt <ATT> --state running|ended --outcome success|failed --source ssh-qsub --exec-kind hpc_job
  --exec-namespace opbs --exec-id <job>.opbs --raw-state ..`, and `rl run usage --accounting-ref pbs:opbs:<id> --quantity <walltime h>
  --unit gpu_hours --resource-type GH200 --attempts <ATT> --basis reported`.
- Stage claims to release after each job ends: `rm -f -- /work/xg24i002/x10041/llm-opt/src/2c5a77e1e16b96fb8590635ee2502c4af6b8bc37.users/adc92785db89-<ATT>`.
- PBS logs: `/work/xg24i002/x10041/llm-opt/runs/e0017-2c5a77e1e16b/pbs/<arm>.<ATT>.log`; arm outputs `.../e0017-2c5a77e1e16b/<arm>/`.

## 3. First step on resume, then the next steps

1. Check the two jobs (command above). If a job ended without a `result.json` (walltime kill, node/scheduler/staging error, never started):
   not a result; rerun once as a new attempt of the same run with 1.5x the walltime (`tools/launch.sh <arm> <walltime> <min> debug-g a2`,
   which registers a new request id); a second such loss blocks the task. A Python traceback that is not an instability (no result.json)
   is a bug: stop submitting and block with the log. A failed LR run (result says failed, instability) is a result, not retried.
2. For each ended job: record end, usage, release the claim, fetch the whole `H02_OUT/<arm>/` to `research/work/T-0048/e0017/<arm>/`
   (`rsync -a` or `scp -r` via `ssh miyabi-g`) plus the PBS log into `research/work/T-0048/e0017/`; commit; then
   `rl run import-result --attempt <ATT> --request-id <unique> --manifest @research/work/T-0048/e0017/<arm>/manifest.json`.
   Required for the first LR arm and the first timing arm: every artifact `verified_locally`, result usable (no arm/seed/split/config
   mismatch). If not: stop and block with the import output.
3. Then submit, one at a time, each attempt registered just before its job (`tools/launch.sh` does register, stage-claim, qsub, record
   queued; it needs a clean worktree, so commit fetched outputs first): `lr_3e-3`, `lr_3e-2`, `timing_F_K64`, `timing_every`,
   `timing_qr_full_K16`; at most 4 jobs at once (I count queued jobs too); walltime about 1.5x the measured first LR / timing arms
   (`debug-g` allows 30 min; longer needs `short-g`, up to 8 h).
4. After each LR result: `python -m physopt.experiments.h02_p1.calib next-arms --out $H02_OUT` on the login node (frozen env,
   `PYTHONPATH=src` of the stage; it reads result files only), submit what it prints, until it prints nothing; at most 8 LR runs.
   Then `... calib summarize --out $H02_OUT`, fetch `summary.json`, `summary.md`, write REPORT.md (commit, env, PBS jobs with wall time and
   queue per attempt, GPU·h from `resources_used.walltime` incl. failed/withdrawn, gpu_tests counts, LR table and choice exactly as
   `summarize` gives, timing table, stage-cost estimate, deviations from the brief), `rl evidence add`, commit, merge main,
   `rl task test T-0048`, `rl task deliver T-0048`.

## 4. Review findings and decisions

- Reviews: RV-0063 (rev 2) and RV-0066 (rev 3) passed with no open medium/high finding; nothing of mine is under review now.
- Decisions: RQ-0008 answered by the user (free idle sessions, withdraw the per-session miyabi-g MCP registration, submit with
  `ssh miyabi-g` + qsub, short calls). I recorded no decision for it (`rl decide` takes Hypothesis/Experiment/Phase targets, the scientist's call).
  The scientist decided rev 2 (CC/CXX + S-blend tolerance) and rev 3 (concrete arm names, importable result manifests, gate stands).
- Flags on the record, all explained: RUN-0368 and RUN-0372 (`gpu_tests` registered at rev 1/2 with `seeds: []`: "deviates"; fixed in the
  rev-3 manifest, bug report docs/bug-report/015 in the main checkout), RUN-0375 (ATT-0375-1, registered as `lr_3e-4` against the old
  template name, cancelled before any job). A `[long-note]` flag on the card is the scientist's 805-character note. `rl task check`
  also says "1 attempt(s) unreported": I did not identify which (candidates: the cancelled ATT-0375-1 or the rev-1 gate attempt).

## 5. Paths, commits, environment

- Worktree `/home/yu/workspace/llm-opt-worktrees/T-0048`, branch `sr/T-0048` (pushed to origin up to 2c5a77e; later commits here are notes).
- Sealed commit `2c5a77e1e16b96fb8590635ee2502c4af6b8bc37`; always pass `--seed 0` and `--commit 2c5a77e1...` when registering (the
  worktree HEAD moves with the output commits), no `--config`.
- Miyabi (ssh host alias `miyabi-g`, login node miyabi-g3, user x10041): workspace `/work/xg24i002/x10041/llm-opt`;
  stage `.../src/2c5a77e1e16b96fb8590635ee2502c4af6b8bc37` (read-only detached worktree, claims in `<stage>.users/`);
  env `.../envs/0c24bf4b58d2-cu130` (lock 0c24bf4b58d2, torch 2.12.1+cu130, CUDA 13.0, Python 3.13.13; `module load nvidia/25.9 nv-hpcx/25.9`
  and system GCC 11.4.1 are set by `ops/miyabi_h02_p1_common.sh`); data `PHYSOPT_DATA_ROOT=.../data/4285c08cfa03` (v1 text train + dev,
  hashes checked on the login node); `H02_OUT=.../runs/e0017-2c5a77e1e16b`; `H02_WORKSPACE=/work/xg24i002/x10041/llm-opt`.
- Submission: `tools/submit.sh SHA ARM ATT WALLTIME QUEUE` run on the login node (`ssh miyabi-g 'bash -s -- ...' < tools/submit.sh`);
  `tools/launch.sh` wraps register + stage + submit + record; `tools/waitjob.sh` watches jobs. `tools/jobs.log` lists the first two jobs.
- Older stages with no claim left (removable, `rl compute steps --cleanup` prints the steps): `.../src/531c52ae69e8...` (rev 1),
  `.../src/d498c0fc5458...` (rev 2). Claims of other tasks in `.../src/*.users/` (ATT-0335-1, ATT-0386-1) are not mine.
- Rev-1 and rev-2 gate files: `research/work/T-0048/e0017/` (rev 1) and `e0017/r2/` (rev 2); GATE_FAILURE.md.

## 6. For the user or the coordinator to decide

- When to resume (the pause is theirs to lift).
- Queue: the LR job's start estimate is far (19:22 JST). If it stays far after the resume, should I cancel it (it never started, so it is
  not a result) and resubmit as a new attempt on `short-g`/`regular-g`? Counts against nothing but needs a new attempt; I would ask first.
- The Miyabi session limit: the MCP registration is gone and every call here is a short `ssh miyabi-g`; if the MCP job tools return,
  `rl compute steps` text (which still names them) and these tools should be reconciled.
- Removal of the two old stages on Miyabi and of any intermediate files under `H02_OUT/tmp`, after delivery.
