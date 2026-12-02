# T-0041 plan: H-0039 (H07-P1) projection retention and kick-fitted memory closure on 42M

Hypothesis (H-0039): Dense 42M, R1 (AdamW s0, 200M token), checkpoints at 50/100/150M, causal fixed basis. Branches
from each checkpoint: full update, rank 8 / rank 16 oracle projection (128 real steps each), and 64-step
perturbation branches (docs/start/H07_mori_zwanzig_training.md § 4 P1). Revised after H-0034 (D-0018): the memory
closure is fitted on perturbation branches (the kick transition itself excluded) and evaluated on held-out branches
registered before fitting; the same-cost memoryless models (h = 1 Markov, random-feature control) use the same fit
data. **Supported** = oracle retains ≥ 90 % of the identifiable validation improvement AND the memory model's
5-step error on held-out branches is ≥ 20 % below the same-cost memoryless model. **Challenged** = either gate fails
(then change coordinates or stop; no online macro-steps).

Sources: docs/plans/p1-merge-plan.md § 1; docs/start/H07_mori_zwanzig_training.md § 2, § 4 P1, § 5;
docs/plans/p1-shared-runs.md (R1 owner); P0b verdict research/work/T-0021/verdict.md (DOC-0040).
Tier low; card envelope about 4 GPU·h. Platform: the platform R1 runs on (L4 per p1-shared-runs.md); every
branch of one comparison runs on that same platform (docs/constraints.md: pairs within one platform).

## 0. Order: cheapest decisive gate first

The rule makes any gate failure a challenge. Gate 1 (projection retention) needs only R1, a basis replay and
5–6 branches per checkpoint; gate 2 needs kick branches, a closure fitter, two memoryless controls and a held-out
protocol. Prior reason to expect gate 1 may fail: the basis is the top singular subspace of past (de-decayed)
updates, which with Adam is dominated by high-variance directions; work on "tiny subspace" training (Song, Ahn,
Yun 2024, "Does SGD really happen in tiny subspaces?") reports that restricting SGD updates to the dominant Hessian subspace stops the loss
decrease while the bulk keeps it. Our subspace is a different one (update covariance), so this is a prior, not a
prediction. Hence:

1. S0 R1 — produced once by scientist-H1.8.1 (T-0039); reused here, not rerun. Needs in § 1.
2. S1 gate 1 (experiment E-a): basis replay + oracle branches at the three checkpoints (§ 2). Engineering in one
   prep task (basis replay, projection branches, per-sequence dev evaluation), then a sealed execute task.
3. If gate 1 fails at both ranks → draft verdict challenged (gate 2 not run; the rule needs no more). If it
   passes at rank r → S2 gate 2 (experiment E-b, § 3) at the passing rank(s). Gate 2's protocol is fixed in § 3
   now; its open choices are fixed before E-b's design review and before any kick branch exists.

## 1. What H07 needs from R1 (sent to the coordinator for scientist-H1.8.1)

- R1 runs on data v2 (RQ-0004, user chose A, 2026-12-02: text.train 0.5B, dev/test unchanged), so 200M is single-epoch;
  research/work/T-0041/r1-repetition.md (v1 repetition) is superseded. Otherwise exactly
  `src/physopt/configs/p1_prefix/r1.yaml` (T-0034, frozen: 3e-4 peak, 5 % warmup, cosine to 10 %,
  16 × 1024 tokens/step, seed 0) at a recorded commit; no module that changes the trajectory (passive observers
  only if the trajectory stays bitwise that of r1.yaml).
- The scheduled checkpoints, all kept until H-0039 has a final verdict: early 2731 / 5783 / 8834 (replay starts)
  and fork 3052 / 6104 / 9155, each with model, optimizer, LR schedule, RNG and data cursor (T-0034 format).
  H07 runs at most 512 steps past a fork, so steps beyond 9667 are only needed by H08.
- R1's per-step training log (loss, lr, grad norm, update norm, sample ids) for steps 2732–9667: the integrity
  check that a replay and the full branch reproduce R1.
- Deterministic settings as in T-0034's BRIEF (CUBLAS_WORKSPACE_CONFIG=:4096:8); platform, package lock and
  commit recorded; path under /home/yu/workspace/llm-opt-runs/.

## 2. Gate 1 (E-a): oracle projection retention

Per checkpoint c ∈ {50M: fork 3052, 100M: 6104, 150M: 9155}:

- **Replay and basis.** Load R1's early checkpoint, run the 64 real steps to the end of the basis window (2732–2795
  etc.), taking each step's de-decayed displacement d_n = θ_{n+1} − (1 − η_n·wd_g)·θ_n over all trainable
  parameters (wd_g = 0 for no-decay groups). Incremental weighted sketch as in H07 § 2: S ← [√ρ·S, √(1−ρ)·d_n/η_n],
  thin SVD, keep 2r columns, ρ = exp(−1/256), FP32 storage / FP64 Gram; U_r = top r left singular vectors (one
  sketch per r ∈ {8, 16}). U is fixed at the end of the basis window. Continue the replay 256 + 1 steps to the fork
  and compare with R1's saved fork checkpoint (integrity: bitwise or within a recorded tolerance; the branches start
  from R1's saved fork checkpoint either way). During the 256-step window record the captured fraction
  ‖U_rᵀd_n‖/‖d_n‖ and the series x_n, u_n, s_n (H07 § 2) for later use (gate 2 smooth-data contrast).
- **Fresh basis (descriptive).** The same sketch continued through the 256-step window to the fork gives
  U_r^fresh (still causal: only pre-fork updates).
- **Branches** from R1's fork checkpoint, R1's data order and LR schedule continued, 128 real steps each:
  `full`; `proj8`, `proj16`: θ_{n+1} = (1 − η_n·wd_g)·θ_n + U_rU_rᵀ d_n (real gradients, real m, v, clipping,
  clocks; only the de-decayed displacement is projected); descriptive `comp8`: (I − U_8U_8ᵀ) d_n;
  descriptive `fresh8`, `fresh16`: projection on U_r^fresh.
- **Evaluation.** Text dev split (v1, about 1M tokens), every sequence, per-sequence NLL sum and token count, at
  the fork (V_0, evaluated twice: repeatability) and at branch steps 32, 64, 128. V = token-weighted mean NLL.
- **Identifiable improvement.** Δ_base = V_0 − V_full(H). Paired bootstrap over dev sequences (10,000 resamples,
  seed 0): identifiable at horizon H iff its 2.5 % quantile > 0. Primary H = 128. A checkpoint not identifiable at
  128 has all its gate branches (full, proj8, proj16) extended to 512 steps and is judged at 512 (H07 § 4 P1);
  if still not identifiable it is excluded.
- **Retention.** R_r,c = (V_0 − V_proj_r)/(V_0 − V_full) at that checkpoint's horizon; point estimate is the gate
  (screening threshold, H07 § 4 P1), 95 % paired-bootstrap interval reported.
- **Gate 1.** G1_r holds iff ≥ 2 checkpoints are identifiable and R_r,c ≥ 0.9 at every identifiable checkpoint.
  Gate 1 passes iff G1_8 or G1_16. Fewer than 2 identifiable checkpoints → gate 1 undetermined → inconclusive.
- **Run validity (not gates).** Replay reaches the fork as recorded; the full branch reproduces R1's logged losses
  for its first steps; the intended projected displacement lies in span(U) (relative residual ≤ 1e-5; the realized FP32 displacement θ'−decayed carries θ' rounding, ~1e-4, reported); decay, tokens, backward
  calls, data ids identical across branches of a checkpoint; no NaN/Inf (a non-finite branch is a failed run,
  reported, never dropped).

Cost (re-budgeted from T-0044's measured idle-L4 steps, research/work/T-0044/BRIEF.md § 4): about 18 min per fork
(replay 7.3 min incl. sketches and I/O, six arms 11 min), 0.92 L4·h for the three forks; each 512-step extension
+0.30 L4·h (worst case ≈ 1.8 L4·h). Needs the L4 to itself (replay peak 20.6 GB reserved with GPU sketches) or
`sketch_device: cpu` (≈ 34 min per replay). Disk ≈ 12 GB per fork under llm-opt-runs. GPU launches are announced to
the coordinator first (one shared L4).

## 3. Gate 2 (E-b), only if gate 1 passes at rank r

Fixed now:

- Coordinates per checkpoint: U_r from § 2; x_n = U_rᵀ(θ_n − θ_fork), u_n = U_rᵀ d_n/η_n, s_n = log-RMS of the
  last real gradient, first moment, second moment, and log-LR (H07 § 2).
- Closures (ridge, inputs standardised on the fit data, relative ridge × mean diagonal of XᵀX, intercept
  unpenalised): memory h = 4: û_{n+1} = b + A_x x_n + A_s s_n + Σ_{ℓ<4} K_ℓ u_{n−ℓ}; Markov h = 1; random-feature
  memoryless: current (x_n, u_n, s_n) expanded by a fixed random feature map (seed fixed in the manifest) to the
  h = 4 input dimension, no past observations (H07 § 2). Linear extrapolation reported as a reference. Ridge from
  {1e-4, 1e-2, 1} per model by leave-one-fit-branch-out CV on the 5-step free roll, fit branches only.
- Fit data: perturbation branches with kicks in span(U_r) (the P0b Kx route), the kick transition dropped from the
  targets. Held-out branches: registered (ids, kick type, direction seed, data segment) in a committed manifest
  before any branch is run; never used for fitting or ridge choice.
- Error: free roll from the h post-kick real observations; û, x̂ recursed, s held at its last available value;
  E_k = ‖û_{t+k} − u_{t+k}‖ / (median‖u‖ on the fit data + ε) (H07 § 5). The gate statistic is E_5 (k = 5)
  aggregated as the geometric mean over held-out branches and checkpoints. **Gate 2:** E_5(memory) ≤ 0.8 ×
  min(E_5(Markov), E_5(random features)); 95 % interval by bootstrap over held-out branches reported.
- Descriptive (the purpose: does P0b's conclusion carry over?): the same closures fitted on the smooth 256-step
  window (P0b's U route) and evaluated on the same held-out branches; orthogonal-kick branches evaluated after h
  observations (P0b's hidden-kick analogue).

Open until E-b's design (fixed before any kick branch is run): kick count per checkpoint (the doc's four kick
types are too few to both fit and hold out; P0b used 8 kicked trajectories), the data segment of held-out
branches (the same data order as the fit branches shares their batch noise; a disjoint segment of R1's stream
makes them independent), and whether h observations are counted from the kick step.

## 4. Budget and records

Gate 1 ≈ 0.9–1.8 L4·h, gate 2 ≈ 0.5–1 L4·h if reached, engineering trials ≈ 0.25 L4·h (T-0044) + ≤ 0.3: well inside the card's 4 GPU·h;
0 GH200·h unless the coordinator moves R1 to Miyabi (then the branches go with it, same platform).
Trials: research/work/T-0041/trials/. Verdict: research/work/T-0041/verdict.md.

## 5. Platform change (2026-12-02, constraint 36adc0c; route D-0051)

GPU jobs over 10 minutes run on Miyabi GH200. R1 stays the L4 run (not rerun: GH200 is not bitwise run-to-run
either, E-3 W1). Branches start from R1's saved fork checkpoints synced to Miyabi; every arm of a comparison runs on
GH200. The basis replay crosses platforms, so § 2's "bitwise or recorded tolerance" becomes pre-set drift limits,
measured first at 50M by T-0054 against R1's log and checkpoint and against the complete L4 bases of the stopped
L4 attempt (ATT-0374-1, stopped in the 50M replay; no branch arm or evaluation ran): per-step loss relative
difference ≤ 1e-2, fork-state relative L2 ≤ 1e-2, max principal angle ≤ 10° (r 8, 16). E-0016 rev 3 applies the
first two at every fork and the angle check at 50M; a violation blocks the run.

### 5a. Post-trial amendment of the state limit (D-0052, after RES-0359, before any evidence run; RV-0069)

What the trial showed at 50M (T-0054, RES-0359, GH200 replay of R1's L4 trajectory): per-step loss ≤ 1.3e-4
relative, parameters 0.0021 relative L2, fixed-basis angles to the L4 bases < 1° (r 8, 16), AdamW exp_avg
0.0199 and exp_avg_sq 0.0061 relative L2. Under § 5's wording, "fork-state relative L2 ≤ 1e-2", read over the
moments as T-0054's mandate measured them, 50M **fails** (exp_avg). This failure is kept on the record: every fork's
replay.json carries `original_state_rule` (moments included), reported in the verdict and never hidden.

Amendment: the limit binds the replayed fork **parameters**; the moments are reported. Reasons, none of which uses a
gate outcome (no branch has run):
- The replay's only outputs used downstream are the bases U (from d_n over the window) and the window series. The
  replayed fork state, moments included, is discarded: every branch loads R1's own saved fork checkpoint.
- The check that bears on what is used, the basis angle against the R1-bitwise L4 bases, passed by a factor > 10.
- exp_avg is an EMA of gradients whose per-step relative difference reaches 5e-3 (grad norm, RES-0359), so its
  relative drift is expected to exceed the parameters'; a moments limit would test the platform, not the basis.
- Gate, threshold, metric, arms and horizons are unchanged.

Also added before evidence (RV-0069 F2, F3): the full arm (R1's own continuation from the same state, batches and
LR) must match R1's log at every branch step, LR to 1e-12 and loss to 1e-2 relative, else the fork stops after its
records are written; and a GH200 smoke (`H07_MODE=smoke-full`: six primary arms, extension, analysis, through the
limits) must pass at the sealed commit before the first evidence job.
