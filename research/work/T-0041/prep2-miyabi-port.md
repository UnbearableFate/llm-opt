# Prep 2 (H07-P1 gate 1 on Miyabi): R1 sync, PBS wrapper, GH200 smoke and cross-platform replay check

Why: docs/constraints.md (commit 36adc0c, user 2026-12-02): the L4 is for tests and smokes only; any GPU job
expected to run over 10 minutes goes to Miyabi. E-0016 (gate 1 of H-0039; plan: `git show
sr/T-0041:research/work/T-0041/plan.md` § 2; engine `physopt.experiments.h07_p1`, brief research/work/T-0044/BRIEF.md)
was sealed for the L4 and its run was stopped during the 50M replay (no branch arm and no branch evaluation ran).
It will be re-sealed for GH200 after this task. R1 stays the L4 run (not rerun): branches start from R1's saved fork
checkpoints and all arms of a comparison run on GH200, so pairing stays within one platform; only the basis replay
(64 + 256 + 1 steps before each fork) crosses platforms and cannot be bitwise. This task measures how far it drifts.

Read docs/constraints.md (Miyabi section: access with `ssh miyabi-g`, close sessions; no CPU tests on Miyabi) and
use the existing E-3 Miyabi setup as the template (ops/miyabi_e3_*.pbs, research/work/T-0037/REPORT.md: modules,
environment from the lock, site MPI notes). Data v2 on Miyabi: /work/xg24i002/x10041/llm-opt/data/59c327ffc4cf/v2.

## 1. Sync

From `/home/yu/workspace/llm-opt-runs/p1-shared/R1/20261202T035859-p1-prefix-r1-18a50f4a-3834`: checkpoints
step-002731, 003052, 005783, 006104, 008834, 009155 (not 012207), manifest.json, metrics.jsonl, events.jsonl,
summary.md → `/work/xg24i002/x10041/llm-opt/runs/p1-shared/R1/<same run id>/`. Also the two complete L4 bases of
the stopped attempt, `/home/yu/workspace/llm-opt-runs/T-0047/e16/50M/replay/bases/fixed_r{8,16}.npy` (R1-bitwise
basis for the 50M fork; reference only) → `/work/xg24i002/x10041/llm-opt/runs/T-0047/l4-ref/50M/`. Verify sha256 of
every file on both sides; list them in the brief. Do not change or delete the local copies.

## 2. PBS wrapper

`ops/miyabi_h07_gate1.pbs` (+ a shared helper if useful): one GH200 node, single process, runs
`python -m physopt.experiments.h07_p1 run-fork --fork <F> --tag <primary|ext> --r1-run <Miyabi R1 dir> --out <out>
--ledger <ledger>` and `analyze`, with CUBLAS_WORKSPACE_CONFIG=:4096:8, OMP_NUM_THREADS=2, PHYSOPT_DATA_ROOT on v2,
outputs under /work/xg24i002/x10041/llm-opt/runs/T-0047/e16, environment built from the committed lock (name
recorded in the outputs), commit and `git status` recorded, nonzero exit on any failure. A `replay`-only mode is
needed for § 3b. Walltime from the measured step times (about 1.5 ×).

## 3. GH200 trials (register each: `rl run register --task <this task> --trial --resource miyabi`)

a. Engine smoke on GH200: `smoke_prefix.yaml` + `smoke_gate1.yaml` end to end (replay, arms, evaluation,
   analysis). Report per-step seconds (train, sketch r8/r16, projection), evaluation seconds, peak CUDA/CPU memory.
b. Cross-platform replay at the 50M fork only, **replay mode only** (no branch arms, no dev evaluation of
   branches): from R1 step-002731 to 003052 on GH200. Report:
   - per-step |loss − R1 log| / R1 loss, and the same for grad norm and update norm (max and at steps 1, 64, 321);
   - fork state vs R1's step-003052: relative L2 over all parameters, max absolute difference, and the same for
     exp_avg / exp_avg_sq;
   - principal angles (max, mean, in degrees) between the GH200 fixed U_8, U_16 and the L4 bases (computed in the
     job, FP64, on the GPU or the compute node's CPU — not on the login node);
   - wall time of the replay.

Thresholds (set by the scientist before the trial; the trial only reports, it does not decide): per-step loss
relative difference ≤ 1e-2 at every step; fork-state relative L2 ≤ 1e-2; max principal angle ≤ 10° for r 8 and 16.

## 4. Deliver

research/work/<task>/BRIEF.md: Miyabi paths and sha256 lists, the PBS usage for primary / ext / analyze, the
environment name, trial numbers (§ 3a, § 3b) against the thresholds, recommended walltime per fork, GH200·h used.
Budget: ≤ 0.3 GH200·h in trials, ≤ 3 PBS submissions per trial kind, 0 L4 GPU beyond local tests; Miyabi disk
≈ 4 GB (R1) + 4 GB (L4 bases) + trial outputs. Local temporary files under /home/yu/workspace/llm-opt-runs/tmp/
with a per-run directory (mktemp), deleted at the end.
