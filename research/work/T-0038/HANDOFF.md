# T-0038 · Handoff at the pause (2026-12-02 06:20 UTC)

Hypothesis H-0007 (H02-P1: a momentum-dependent refresh-frequency fingerprint in Dense 42M), task T-0038, owner
scientist-H1.2.1. Plan and log: `research/work/T-0038/plan.md` (stages § 4, criteria § 5, log § 5a; the last log
entry repeats this state). Paused by the user via the coordinator: submitted jobs finish, nothing new is submitted.

## 1. Where it stands

No evidence on H-0007 yet (evidence_status untested, no verdict). Stage by stage (plan § 4):

| stage | state |
|---|---|
| A engineering (T-0045) | accepted and merged: ScheduledShampoo, F/P/J/S schedules, QR repair, fork helpers |
| data v2 (T-0049, D-0043) | accepted: `src/physopt/configs/data/v2.json`, fingerprint 59c327ffc4cf, dev identical to v1 |
| B calibration E-0017@3 (T-0048) | GPU-test gate passed at d498c0f (ATT-0372-1: 17 passed, 1 skipped, 165 deselected). Round 1 started: 2 of 7 arms submitted, none finished |
| C+D sweep E-0019@1 (T-0051) | draft, not sealed: code, tests, manifest, brief ready; waiting for E-0017's numbers |
| E, F, verdict | not designed in detail yet (plan § 4–5 give the form) |

## 2. Jobs in flight (Miyabi-G, project xg24i002)

| PBS job | arm | attempt | queue | walltime | est. start (JST) |
|---|---|---|---|---|---|
| 4361647 | `lr_3e-4` | ATT-0381-1 | debug-g | 20 min | 12/02 19:22 |
| 4361649 | `timing_F_K8` | ATT-0382-1 | debug-g | 10 min | 12/02 15:41 |

Output root `/work/xg24i002/x10041/llm-opt/runs/e0017-2c5a77e1e16b/` (arm dirs, `pbs/<arm>.<ATT>.log`). Results are
recorded by **researcher-T-0048** (fetch to `research/work/T-0048/e0017/<arm>/` on sr/T-0048, `rl run import-result`,
check that both import as evidence: every artifact `verified_locally`, no arm/seed/split/config mismatch). If that
session is gone, whoever resumes T-0048 does it from the brief (`research/work/T-0048/BRIEF.md`, DOC-0077@4).

Not submitted (wait for resume): `lr_3e-3`, `lr_3e-2`, `timing_F_K64`, `timing_every`, `timing_qr_full_K16`, the
later LR rounds (`calib next-arms`), `calib summarize`.

## 3. On resume

First (researcher-T-0048, E-0017): record the two finished arms and check their import (above); then the rest of
round 1 and the timing arms on debug-g, the LR rounds until `next-arms` prints nothing, `summarize`, REPORT.md.

Then (me):
1. Check and accept T-0048 (`rl task check/accept`), merge sr/T-0048 into sr/T-0051.
2. In sr/T-0051: matrix LR in `src/physopt/configs/h02_p1/sweep/gh200_prefix.yaml` from
   `research/work/T-0048/e0017/summary.json` (`choice.chosen`; the test `test_matrix_lr_is_the_e0017_choice` checks
   it); GPU-hour cap and walltimes in `src/physopt/configs/h02_p1/sweep/arms.yaml` (`budget`) and the brief
   (`research/work/T-0051/BRIEF.md`, the PENDING lines) from the timing arms, about 1.5x; queue per the brief's queue
   section (debug-g if ≤ 30 min, else short-g).
3. Full test arm at the design commit (CPU, NFS TMPDIR), `rl experiment set E-0019 --manifest ... --protected ...
   --semantic-tests ... --brief research/work/T-0051/BRIEF.md`, `rl task test T-0051`, design review, dispatch.
4. After E-0019: C1 outcome from `analysis.md`. Holds → design stage E at the two bands; no_fingerprint → verdict
   challenged; otherwise inconclusive, stop (plan § 5, manifest `decision`).

## 4. Open review findings and decisions

- Review findings: none open (RV-0052, RV-0063, RV-0066 of T-0048 passed with every finding fixed). E-0019 has had
  no review yet.
- Decisions on record: D-0039 (route), D-0043 (data v2), D-0045 (Miyabi via ssh + qsub). None pending.
- Record notes: T-0048 shows 3 deviating runs (RUN-0368, RUN-0372, RUN-0375): the rev-1/rev-2 gate runs registered
  under the old template arm names; the gate result is in `research/work/T-0048/REPORT.md` section 1. Plugin issues
  filed by this work: `docs/bug-report/015-seedless-arm-registers-as-deviating.md` (main checkout, not committed).

## 5. Paths, commits, environments

- Branches/worktrees: sr/T-0038 (`/home/yu/workspace/llm-opt-worktrees/T-0038`, plan and this file); sr/T-0048
  (`.../T-0048`, researcher's, sealed design 2c5a77e); sr/T-0051 (`.../T-0051`, at 50f0f63, merge of 2c5a77e in).
- E-0017: manifest `src/physopt/configs/h02_p1/calib/arms.yaml`, driver `src/physopt/experiments/h02_p1/calib.py`.
  E-0019: manifest `src/physopt/configs/h02_p1/sweep/arms.yaml`, driver `src/physopt/experiments/h02_p1/sweep.py`,
  recipe `src/physopt/configs/h02_p1/sweep/gh200_prefix.yaml`, tests `tests/methods/h02_refresh/test_h02_sweep.py`.
  PBS `ops/miyabi_h02_p1.pbs` → `ops/miyabi_h02_p1_common.sh` (`H02_DRIVER=calib|sweep`; GCC, not nvc++).
- Miyabi: frozen env `/work/xg24i002/x10041/llm-opt/envs/0c24bf4b58d2-cu130`; data v1
  `/work/xg24i002/x10041/llm-opt/data/4285c08cfa03` (E-0017), data v2
  `/work/xg24i002/x10041/llm-opt/data/59c327ffc4cf` (E-0019 and later). Queue limits: debug-g 30 min, short-g 8 h,
  small-g 48 h (about 15 h backlog on 2026-12-02).
- Local: tmp `/home/yu/workspace/llm-opt-runs/tmp/T-0048`, `/home/yu/workspace/llm-opt-runs/tmp/T-0051` (remove at
  the end); L4 only for tests and smoke under 10 min, announced to the coordinator.

## 6. For the user or the coordinator

- Only: the signal to resume. Nothing else waits on a decision. On resume, the E-0019 chain is 7 jobs in three serial
  steps (smoke → prefix → five rows); their durations come from E-0017's timing arms, and the short-g/small-g
  backlog may add many hours of queueing to each step.
