# T-0040 · H-0036 (H06-P1, Krylov basis) test plan

**2026-12-03 进展。** T-0040 已验收。D-0072 判定原 Krylov 假设受挑战。由该结果引出的三个候选、检验顺序与反证条件，见[旧动量与目标配比后续计划](momentum-followup.md)。下面保留原五臂实验的设计和时间记录。

Scientist: scientist-H1.6.2.1. Source: docs/plans/p1-merge-plan.md § 1 (H06 row), H-0036 statement,
docs/start/H06_counterdiabatic_training.md §§ 2, 3, 4 P1, 5. Parent result: H-0035 supported (D-0028,
research/work/T-0031/verdict.md): Krylov basis of the current h, r = 8, keep every refresh whose cached
vector serves a ramp step (incl. the last pre-ramp one), Lanczos count r products per refresh.

## What is tested

From the R4 checkpoint (Dense 42M, AdamW, λ = 0.2, 100M main tokens, T-0034 config `p1_prefix/r4.yaml`),
five forks of 50M main tokens (T = 3051 updates of 16,384 tokens), seed 0, same sample order:

| arm | path | addition |
|---|---|---|
| slow | w = 0.6 | none |
| fast | w = 0.1 | none |
| ctrl | w = 0.1 | Krylov/Lanczos control on `model.layers.3.mlp.up_proj.weight` (4th of 8 layers), r = 8, K = 32 |
| extra | w = 0.1 | extra plain AdamW updates on the control's probe samples, same derivative budget as ctrl |
| rand | w = 0.1 | ctrl's subspace U and refresh times, coefficients replaced by a random unit vector × ‖a‖ |

λ_w(u) = 0.2 + 0.6·clip((u − (1 − w)/2)/w, 0, 1), u_t = (t − 0.5)/T. Every batch is half A, half B; only the
loss weights move. Fork LR: re-warm, 5 % token warmup to the peak, cosine to 10 % over the fork (doc § 3
schedule rule applied to the continuation). Fast ramp: steps 1374–1678; slow ramp: 611–2441.

Decision (H-0036): supported = ctrl better than fast, extra and rand, and at equal time close to or better
than slow; challenged otherwise (diagnose direction and cost; no scale-up). The operational rule (metric,
margin, V_target) is frozen in the design document before the evidence runs, from the pilot below.

## Stages (cheapest decision first)

- **S0 · dev pilot (trial RUN-0350, local L4, running).** R4-equivalent prefix with dev evaluations every
  10M tokens plus 256-sequence train subsets; fast and slow base forks; fast with a 1e-3 relative perturbation
  of the controlled block at the ramp start (paired noise floor). Answers: (a) does v1's small code train
  split (5.0M tokens; R4 + fork repeat it about 15 times) overfit B, which would confound the end metric;
  (b) the fast-vs-slow gap and the ramp transient (is there a lag to correct?); (c) V_target and the margin;
  (d) L4 throughput. Script: research/work/T-0040/pilot/pilot.py (commit 928b044).
- **S1 · prep (researcher).** H06-P1 fork driver and method (spec: research/work/T-0040/prep-h06p1.md),
  CPU tests + L4 smoke. Independent of S0's outcome.
- **S2 · control tuning (dev, 10M-token branches).** H-0036 fixes r = 8; the doc's remaining grid is
  c_μ ∈ {0.1, 1} × α ∈ {0.25, 1} at K = 32, cap 0.3. Branches start from a shared fast-arm checkpoint just
  before the last pre-ramp refresh and run 10M tokens through the fast ramp. Base peak LR: decided after S0.
- **S3 · evidence (sealed execute task, Miyabi GH200, one node per arm).** R4 from the sealed commit, the
  five forks, evaluations every 5M tokens, full time accounting. All arms on GH200 (pairing within platform).
- **S4 · verdict** under the frozen rule; conclusion review.

Open issue for S0 (a): if B dev NLL rises in R4 or in the fork, the v1 data cannot carry the end metric, and
a larger code train split needs the user's decision (constraints: data file list is fixed).

## Log

- 2026-12-02 00:26 task received. 00:36 pilot S0 started (RUN-0350, trial, L4). 00:5x T-0046 (prep) dispatched.
- 01:16 pilot prefix done: code dev NLL plateaus after ~9 epochs, train/dev gap 0.67 (pilot/r4-repetition.md).
  Forks held for T-0046's L4 smoke (coordinator MSG-0074). Formal R4 waits for RQ-0004 (data version).
- 01:40 T-0046 accepted (a1af00d): driver + configs src/physopt/configs/h06_p1/; smoke: refresh = 12 units
  (8 GGN products + 4 for h), ~3.2 s on L4; ctrl overhead/extra-update time 3.07×; on the compressed smoke
  path the cap binds ~100×, on the formal path (Δλ ≈ 0.002/step) about 2× at α 1, c_μ 0.1.
  Design draft (rules for LR, margin, V_target, tuning, decision): design-draft.md. Waiting for RQ-0004.
- 03:49 RQ-0004 decided (user: A): data v2 (text.train 0.5B, code.train 100M; held-out identical), merged f88df8f.
  r4_v2.yaml + driver parent check on v2 (8395a96). The S0 pilot and S2 tuning are folded into one sealed
  calibration experiment E-0020 (T-0052): R4 (formal, reused by E-b) → fast at 3 LRs → slow + kicked fast
  (margin m, V_target) → 4 control branches (+ cap 1.0 if the cap dominates) → frozen.json. Rules in
  src/physopt/configs/h06_p1/calib/DESIGN.md (on sr/T-0052). Design review RV-0058 requested. L4 after H08's R1.
- 04:30 RV-0058/RV-0059 passed (low note: check the fastpert kick fired; put in the dispatch note); T-0052
  dispatched (L4 after H08's R1). E-0021/T-0053 (evidence) written on sr/T-0053 (1af6616): rule in
  h06_p1_evidence.py, frozen.json a run-time input (configs generated in the job and re-checked by `decide`),
  one Miyabi GH200 node with the five arms in sequence (wall times comparable; replaces "one node per arm"),
  R4 reused from E-0020 (L4-made, copied), test split opened once on the L4 only after a dev pass. Trials: L4
  smoke and GH200 smoke (sizes the walltime). Design review RV-0060 requested.
- 04:55 RV-0060 passed (2 low notes, both fixed: equal time on the training clock; test-eval start marker).
  RV-0061 (new round) fixed F2 (walltime estimate by event counts) and added a smoke-check gate (e655065), but
  closed with F1 open: smoke results must be on the record before sealing. Agreed (a smoke failure after
  sealing would force a revision anyway). T-0053 held (design block): after T-0052 delivers R4 + frozen.json I
  run the L4 and GH200 smokes as trials from the commit to be sealed, then a new review round, then dispatch.
- 05:30 Constraint 36adc0c (user): the L4 runs only tests/smokes; GPU runs > 10 min go to Miyabi. T-0052's
  one local attempt was cancelled before any result. E-0020 rev 2 (sr/T-0052 b867bc1): same rules and code,
  stages on one GH200 node (ops/h06_p1_calib_stages.sh: smoke locally and on GH200, then r4 and calib PBS
  jobs); smoke_check gates them and sizes walltimes (unit costs x formal counts). E-0021 rev 2 (sr/T-0053
  805a304): R4/frozen.json read in place on Miyabi; L4 smoke from E-0020's smoke R4; test check stays a ~5 min
  local evaluation. Both estimates now price refresh-grid steps (11) and the ramp end (1) apart (RV-0062#F2).
  Estimate to the coordinator: E-0020 1-1.5 GH200·h (cap 2.5), E-0021 0.7-1 (cap 1.5). Reviews RV-0067 and
  RV-0062 (recheck) open.
- 06:20 RV-0067 (E-0020 rev 2): F1 (L4 smoke gated on GH200 limits) and F3 (cumulative GH200 budget) fixed at
  4db96de (PLANNED_LIMIT_S 8100 protected; E-0020 rev 3). F2 (smoke records before formal runs) left open:
  the brief gates r4/calib on both smoke records. GH200 smoke: small-g estimated a 15 h wait, so 4361607 was
  deleted unstarted (ATT-0380-1 cancelled) and resubmitted to debug-g (4361783, ATT-0386-1, formal H06_OUT).
  T-0052 dispatched with F2 flagged; the researcher records the smokes (L4 after the coordinator's OK).
  small-g backlog (~1100 queued) may delay r4/calib and E-0021 by many hours.

## Paused (user, 2026-12-02 ~06:30 UTC, MSG-0174): state and next steps

No new jobs, GPU tasks or arms from this session until the coordinator resumes us. Already submitted work runs out.
- **Running/submitted:** E-0020 GH200 smoke, PBS 4361783 (debug-g, 20 min walltime, est. start 12/02 19:51 JST),
  attempt ATT-0386-1 (RUN-0386), H06_OUT=/work/xg24i002/x10041/llm-opt/runs/T-0052/calib. T-0052 (researcher-T-0052)
  records it at its end. Staged source /work/xg24i002/x10041/llm-opt/src/4db96de... (claim ATT-0386-1).
- **E-0020 / T-0052:** rev 2 sealed and dispatched at 4db96de; RV-0067 closed, F2 open (smoke records before
  formal runs). Not yet done: L4 smoke (§1, needs the coordinator's slot), r4 job, calib job (regular-g).
- **E-0021 / T-0053:** rev 2 at 805a304; RV-0062 recheck pending; held until E-0020 delivers R4 + frozen.json.
- **Next on resume:** check ATT-0386-1's smoke_check.json (passed, jobs.r4/calib walltimes ≤ limits); researcher
  does the L4 smoke, then r4 and calib under the 2.5 GH200·h cap; accept T-0052; RV-0062 recheck → dispatch
  T-0053 (its two smokes, formal job, decide, test check); verdict on H-0036.
