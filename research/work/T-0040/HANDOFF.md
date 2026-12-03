# T-0040 handoff (H-0036, H06-P1)

## Final verdict, 2026-12-03

RV-0098 passed and D-0072 is final. H-0036 is **challenged** under the
frozen development rule. The tested fast ramp with Krylov control gained
0.0000700 over fast alone and 0.0000716 over the random direction. Both
gains fell below the 0.005 margin and the observed single-pair perturbation
scale (0.0004733). Its advantage over extra updates was 0.036706; extra
updates themselves raised final loss by 0.036636 relative to fast.
At slow's finish, control loss was 0.016649 higher. The fast and random
comparisons already determine the outcome independently of timing noise.

This result covers one seed, one data order, one R4 parent and a rank-eight
control on `layers.3.mlp.up_proj` at damping 0.1 and amplitude 0.25. Across
306 ramp steps, mean cosine with the negative gradient was 0.00543 for ctrl
and −0.00102 for rand. The four development tuning endpoints spanned about
0.000263. The measurements resolve no practically meaningful directional
benefit at the frozen margin. The test split stayed closed. P1 ends here.

## E-0021 accepted on 2026-12-03

T-0053 merged at `bad059b26631`. All five formal arms completed 3,051 steps
in PBS job 4368616.opbs. Its 1,478 GH200 seconds were charged once (U-0064).
EV-0034 records the result. Replaying the seal's decision function against
the accepted E-0020 freeze reproduced both copies of the complete dev
decision JSON. The final test split stayed closed.

At the frozen 0.005 margin, ctrl improved on fast by 0.0000700, rand by
0.0000716 and extra by 0.036706. At slow's finish, ctrl loss was 0.016649
higher. Ctrl and rand charged 132 units each and extra matched all 132.
The extra trajectory worsened relative to fast after the updates began.
The fast and rand comparisons both fail independently of the equal-time
measurement. The direction diagnostics and timing limits are in
`research/work/T-0053/REPORT.md`.

Acceptance verified the digests of 60 distinct local files, the archive
SHA-256 and the presence of 69 nonempty remote artifact paths. Retain the
local formal and PBS records, and the Miyabi checkpoint payloads and block
snapshots, in the locations recorded in MSG-0314.

## E-0021 design trials at `0887ae7`

Under D-0070 and DOC-0106, RES-0414 completed the L4 random-control fork in
100 seconds. RES-0418 completed all five GH200 forks in PBS job 4367774
(203 seconds). Replaying both checkers against the accepted freeze reproduced
all six L4 checks and all thirteen GH200 checks, including 24 derivative-call
units each for ctrl and extra. The estimator reproduced the 40-minute formal
reservation. Together with the smoke, that reservation accounts for 2,603 s
of the 5,400 s GH200 budget.

Independent review RV-0097 examines the revised gates and the earlier
findings RV-0061#F1 and RV-0062#F1. On a passing review, redispatch the five
formal forks in one Miyabi job via the shared Pi-Env connection. The final
test split is gated on the frozen dev rule.

## E-0020 accepted on 2026-12-02

T-0052 merged at `7aefd00ad5da`. Its 32 semantic tests passed at the
delivered commit. All 58 distinct local artifacts matched their imported
digests. The paired fast/fastpert evaluations reproduce the frozen noise
floor, 0.00047326353226084805. The three LR endpoints, four tuning endpoints
and slow target reproduce the frozen choices. The paired sample, dev split
and single seed define the scope of EV-0032. PBS charged 2,248 GH200 seconds.

Keep the following in place for E-0021 and verification of EV-0032.

- Miyabi `/work/xg24i002/x10041/llm-opt/runs/T-0052/calib/` contains the
  authoritative freeze and the R4 checkpoint identified by its
  `r4_checkpoint` field (step 6103), plus the original stage outputs.
- Local `/home/yu/workspace/llm-opt-runs/T-0052/calib/` contains the local
  step-100 smoke parent and imported artifacts. Retain original logs,
  checkpoints and recorded outputs. The accepted branch `sr/T-0052` and
  mainline contain the report, choices and freeze. The verified SHA-256 of
  the freeze is `0043fb19a865727705862109dee57ca530ba5d966692521b7a7ea47184682716`.
- The redundant checkout, its private environment and disposable test
  caches can be removed. None of the recorded artifacts depend on them.

The T-0053 researcher merged mainline at `0f677fef935e` and owns both
revision-2 smoke trials (MSG-0289). The independent design review and
redispatch follow the smoke results. H-0036 awaits the five-arm experiment.

## Resumed 2026-12-02

The coordinator confirmed the user's resume instruction in MSG-0207. The
first action was to request independent review RV-0070 at `4db96de` of the
two smoke results and the GH200 budget for the formal stages. MSG-0213
records the acknowledgement. The next action on a passing review is to
redispatch T-0052 for R4 and calibration on Miyabi.

## 09:03 UTC update, 2026-12-02

The user pause in MSG-0174 remains in effect. Both E-0020 smoke runs at
`4db96de` are complete. L4 RES-0360 and GH200 RES-0361 each show R4 at step
100, fast/ctrl/extra at 96 steps each, seven passing checks, and 24 units each
for ctrl and extra. PBS 4361783 used 133 seconds (U-0036). No T-0052 job is in
flight. The GH200 walltime requests calculated from the smoke are 20 minutes
for R4 and 45 minutes for calibration.

On the coordinator's resume signal, submit both results for independent review
of RV-0067#F2, then redispatch T-0052 after review and recheck the remaining
budget before submission. E-0021 still waits for calibration. The sections
below record the earlier handoff, before the smoke results arrived.

Session scientist-H1.6.2.1. Pause instruction MSG-0174; handoff request after it. The running log is `plan.md`
in this directory. Times are UTC unless marked JST.

## 1. Current state

H-0036 has no result yet. Two experiments feed it, and neither has started its formal runs.

- **E-0020 (T-0052, calibration: R4 checkpoint, fork LR, margin m, V_target, control setting).** Revision 2 runs
  on Miyabi GH200 (constraint 36adc0c moved GPU work over 10 min off the L4). Record revision 3. Sealed and
  dispatched to researcher-T-0052 at sr/T-0052 `4db96de`; `rl task test T-0052` passes there (32 tests).
  - Done: the GH200 smoke is submitted (§2).
  - Not done: the L4 smoke, the r4 job (about 1 h) and the calib job (about 2 h).
  - Revision 1's local attempt was cancelled when the constraint arrived and has no result.
- **E-0021 (T-0053, evidence: five 50M-token forks slow/fast/ctrl/rand/extra plus the decision rule).**
  - Revision 2 is at sr/T-0053 `805a304`, with the E-0021 record at rev 2 and the brief at DOC-0083@2. It reads
    R4 and `frozen.json` in place from E-0020's Miyabi directory.
  - The sealed and dispatched design is still revision 1, `e655065`, held by researcher-T-0053. It waits on
    T-0052 and is stale because it reads a local R4. Revision 2 must be re-sealed before anything runs (§3).
- **Verdict path, not started:** `rl decide --kind verdict --targets H-0036`, then a conclusion review, then
  `rl decide --final`, then `rl task deliver T-0040 --conclusion ..`.

## 2. Jobs in flight

| What | Job | Queue | Expected start | Attempt | Who records it |
| --- | --- | --- | --- | --- | --- |
| E-0020 GH200 smoke (BRIEF §3) | PBS 4361783.opbs | debug-g, walltime 20 min | 12/02 19:51 JST (10:51 UTC), PBS estimate | ATT-0386-1 (RUN-0386, trial, design-test) | researcher-T-0052 (`rl run record`, with `smoke_check.json`) |

- Output: `/work/xg24i002/x10041/llm-opt/runs/T-0052/calib`, which is the formal E-0020 `H06_OUT`; the smoke
  writes `smoke/`. The PBS log goes to `pbs-smoke.out` there.
- The job ends with `smoke-check --gate-budget`; exit 1 means a check failed or the walltime is over the limit.
- Superseded: PBS 4361607 (small-g, estimated start +15 h) was deleted before it started and used 0 GH200 time.
  ATT-0380-1 is recorded as cancelled and marked handled.
- No other job or GPU process belongs to this session.

## 3. After resuming: first steps, then the rest

1. **Read the GH200 smoke** (`ssh miyabi-g`): `$H06_OUT/smoke/smoke_check.json`.
   - Required: `passed` true; checks `r4_paused_at_prefix`, `{fast,ctrl,extra}_complete`, `ctrl_refresh_grid`,
     `ctrl_moves_on_ramp_only` and `extra_matched`.
   - Walltimes: `jobs.r4.walltime` ≤ 1 h, `jobs.calib.walltime` ≤ 2 h, `planned_walltime_s` ≤ 8100.
   - Make sure ATT-0386-1 is recorded with its outcome. If it failed: diagnose, revise E-0020, run new tests and
     a new review, then re-dispatch.
2. **E-0020 L4 smoke** (BRIEF §1, about 3 min and 7 GB, researcher-T-0052): only after the coordinator gives
   the L4 slot and `nvidia-smi` shows it free. It writes `/home/yu/workspace/llm-opt-runs/T-0052/calib/smoke`;
   keep `smoke/r4`, which E-0021's L4 smoke uses as its parent.
3. **E-0020 r4, then calib** (BRIEF §4, regular-g): both only after both smoke records exist (RV-0067#F2).
   - Before each `qsub`, check the budget: used GH200 time + requested walltime(s) ≤ 2.5 GH200·h.
   - Pass `-o $H06_OUT/pbs-<stage>.out`, because the staged source is read-only.
   - Then fetch and write REPORT.md. Expect long small-g waits.
4. **Accept T-0052:** `rl task check/accept T-0052`. Then clean its worktree (`chmod -R u+w`, `rm -rf`,
   `git worktree prune`; keep the branch). Keep everything on Miyabi: `runs/T-0052/calib/r4/*/checkpoints/step-006103`
   and `frozen.json`.
5. **E-0021 design smokes** from `805a304`, or a later commit if anything changes, run by me as trials
   (RV-0062#F1). The L4 smoke uses the five smoke configs and SR4. The GH200 smoke job has `H06_MODE=smoke` and
   ends with `smoke-check` and `estimate`, which must be ≤ 1 h. Record both.
6. **E-0021 review and dispatch:** a new design review round citing those records. Then re-seal and re-dispatch
   T-0053 at revision 2, which replaces `e655065`; tell researcher-T-0053 that the old seal is void.
7. **E-0021 formal job, decide and test check** (BRIEF §5–6): the test split opens once on the L4, only after a
   dev pass. Then the verdict path in §1.

## 4. Open review findings and decisions

| Item | State | What closes it |
| --- | --- | --- |
| RV-0067#F2 (method, medium), T-0052 | open, flagged at dispatch | smoke records on both platforms before r4/calib (step 3.1–3.2) |
| RV-0067#F1 and F3 | fixed at `4db96de` | – |
| RV-0062#F1 (method, medium), T-0053 | open (RV-0062 closed, failed at `805a304`) | both five-arm E-0021 smokes recorded before formal runs (step 3.5) |
| RV-0061#F1, T-0053 | rejected by me (smokes need R4), still flagged | the same records as RV-0062#F1 |
| RV-0062#F2 | fixed (refresh-grid and ramp-end steps priced apart) | – |

- **D-0047** (final route): it still says E-0020 runs on the L4. Constraint 36adc0c changed that, and the
  E-0020 rev 2/3 and E-0021 rev 2 revision reasons record the change. Note it in the verdict, or add a short
  route decision on resume.
- **D-0028:** the earlier verdict that D-0047 is based on.

## 5. Paths, commits, environment

- **rl:** `/home/yu/.claude/plugins/cache/smooth-research/smooth-research/0.8.0/bin/rl`. Project
  `/home/yu/workspace/llm-opt` (constraints: `docs/constraints.md`).
- **Worktrees:**
  - T-0040: `/home/yu/workspace/llm-opt-worktrees/T-0040`, sr/T-0040.
  - T-0052: `/home/yu/workspace/llm-opt-worktrees/T-0052`, sr/T-0052 `4db96de`, pushed. Do not write into it
    while the researcher runs from it.
  - T-0053: `/home/yu/workspace/llm-opt-worktrees/T-0053`, sr/T-0053 `805a304`.
- **E-0020 code:**
  - `src/physopt/experiments/h06_p1_calib.py`
  - `ops/h06_p1_calib_stages.sh`
  - `ops/miyabi_h06_p1_calib.{sh,pbs}`
  - `src/physopt/configs/h06_p1/calib/{DESIGN,BRIEF}.md` and `arms.yaml`
- **E-0021 code:**
  - `src/physopt/experiments/h06_p1_evidence.py`
  - `ops/miyabi_h06_p1.{sh,pbs}`
  - `src/physopt/configs/h06_p1/evidence/{DESIGN,BRIEF}.md` and `arms.yaml`
  - The driver is `src/physopt/experiments/h06_p1.py` (protected).
- **Miyabi:** access only through `ssh miyabi-g`, with no MCP server for this session. Submit with
  `qsub -q regular-g -W group_list=xg24i002`; debug-g for jobs of 30 min or less.
  - Workspace `/work/xg24i002/x10041/llm-opt`.
  - Env `envs/0c24bf4b58d2-cu130`, which matches uv.lock at both commits.
  - Data `data/59c327ffc4cf` (v2 train/dev/probe; no test split).
  - Staged source `src/4db96deae9d3311695692f4bac072fb2ebfba842`, claimed by ATT-0386-1.
  - E-0020 `H06_OUT` is `runs/T-0052/calib`; E-0021 `M` is `runs/T-0053`.
  - Modules nvidia/25.9 and nv-hpcx/25.9; the PBS wrappers load them.
- **Local:**
  - Runs live under `/home/yu/workspace/llm-opt-runs`. `T-0052/calib` holds revision 1's partial `r4/` (a
    cancelled attempt; remove it after T-0052 delivers) and gets the L4 smoke's `smoke/`.
  - Temp dirs: `llm-opt-runs/tmp/{T-0040,T-0052-sem,T-0053-sem}`; never `/tmp`.
  - Local test data root: `/home/yu/workspace/llm-opt-data`.
- **Semantic tests (CPU):**
  - E-0020: `env -u PYTEST_ADDOPTS OMP_NUM_THREADS=2 TMPDIR=.../tmp/T-0052-sem CUDA_VISIBLE_DEVICES= uv run --frozen pytest -q tests/h06_p1_calib tests/h06_p1`
  - E-0021: the same with `tests/h06_p1_evidence tests/h06_p1` and `T-0053-sem`.
- **Budgets:** E-0020 ≤ 2.5 GH200·h, all attempts and the smoke included; E-0021 ≤ 1.5 GH200·h; P1 100 GPU·h
  per node.

## 6. Needs the user or the coordinator

1. **Resume signal** (coordinator, MSG-0174). Until then, no submissions, GPU use or dispatch from this session.
2. **L4 slots** (coordinator), one process at a time, each after an `nvidia-smi` check:
   - E-0020 L4 smoke (about 3 min, researcher-T-0052)
   - E-0021 L4 smoke (about 3 min, me)
   - E-0021 test check (about 5 min, researcher-T-0053, only after a dev pass)
3. **Miyabi queue** (coordinator/user): small-g had about 1,100 jobs waiting (its PBS estimate was +15 h for a
   20-min job). r4 (about 1 h) and calib (about 2 h) need regular-g, so the chain to an H-0036 verdict may take
   days. One option would be smaller jobs in another queue, but that needs a design revision. With no decision,
   the plan stays as written.
