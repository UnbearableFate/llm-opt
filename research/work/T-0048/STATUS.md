# T-0048 · E-0017@3 status at the user's pause (2026-12-02 06:13 UTC, 15:13 JST)

The user asked to pause: let submitted jobs finish, submit nothing new, start no new GPU task or arm. This note is the state
to resume from. Nothing new has been submitted since 05:49 UTC.

## Design and staging
- Sealed commit (E-0017@3): 2c5a77e1e16b96fb8590635ee2502c4af6b8bc37 (worktree HEAD at the time of the jobs; later commits here
  are output notes only). Staged read-only on Miyabi: `/work/xg24i002/x10041/llm-opt/src/2c5a77e1e16b96fb8590635ee2502c4af6b8bc37`
  (claims in `<stage>.users/`: ATT-0381-1, ATT-0382-1; release each with `rm -f -- <stage>.users/adc92785db89-<ATT>` after the job ends).
- Output root `H02_OUT=/work/xg24i002/x10041/llm-opt/runs/e0017-2c5a77e1e16b`, PBS logs in `H02_OUT/pbs/<arm>.<ATT>.log`.
- Submission goes through `ssh miyabi-g` + `qsub` (no MCP job tools, RQ-0008): `qsub -q debug-g -W group_list=xg24i002 -l select=1
  -l walltime=.. -o <log> -v H02_ARM,H02_OUT,H02_WORKSPACE,PHYSOPT_DATA_ROOT,SR_ATTEMPT_ID,SR_COMMIT ops/miyabi_h02_p1.pbs`
  from inside the stage directory.
- Gate: rev-2 gpu_tests passed (ATT-0372-1, 17 passed / 1 skipped / 165 deselected); it stands for rev 3 (empty code diff, checked).
  REPORT.md section 1 has the counts and the `CC=... CXX=...` line.

## Jobs (all submitted 05:48-05:49 UTC, queue debug-g, both still QUEUED at 06:13 UTC)
| arm | attempt / run | PBS job | walltime asked | scheduler's start estimate (unreliable) |
|---|---|---|---|---|
| lr_3e-4 | ATT-0381-1 / RUN-0381 | 4361647.opbs | 00:20:00 | 19:22 JST |
| timing_F_K8 | ATT-0382-1 / RUN-0382 | 4361649.opbs | 00:10:00 | 15:41 JST |
Both attempts are recorded as queued; `rl run handled` moved their expected end to 10:13 UTC. Withdrawn earlier: ATT-0375-1 (never
submitted). Usage so far: U-0028 (0.0103 GPU·h, rev 1 gate), U-0033 (0.0164 GPU·h, rev 2 gate); no GPU time for the two queued jobs yet.

## What the pause leaves undone (in order, when told to resume)
1. When 4361647 / 4361649 end: read the PBS log and `H02_OUT/<arm>/result.json`; `rl run record --state ended ..`, `rl run usage`
   (resources_used.walltime), release the stage claim; fetch each whole `H02_OUT/<arm>/` to `research/work/T-0048/e0017/<arm>/` (and the
   PBS logs), commit, then `rl run import-result --attempt <ATT> --manifest @research/work/T-0048/e0017/<arm>/manifest.json
   --request-id <unique>`. Check that every artifact is `verified_locally` and the result is usable, for the first LR arm and the first
   timing arm, before submitting any further arm (BRIEF).
2. Then submit, one attempt per arm registered just before its job with `--seed 0 --commit 2c5a77e1e16b96fb8590635ee2502c4af6b8bc37`
   (the worktree must be committed first): round 1 `lr_3e-3`, `lr_3e-2`; timing `timing_F_K64`, `timing_every`, `timing_qr_full_K16`;
   at most 4 jobs at once; walltimes about 1.5x the measured first LR / timing arms (debug-g allows 30 min, longer needs short-g).
3. `calib next-arms --out $H02_OUT` on the login node after each LR result, submit what it prints, until it prints nothing;
   `calib summarize --out $H02_OUT`; REPORT.md; deliver.
Budget: cap 1.5 GPU·h; used 0.027 so far.
