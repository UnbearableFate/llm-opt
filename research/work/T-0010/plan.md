# T-0010 · test plan for H-0010 (H03-P0)

Hypothesis: spectral-cluster sharing lowers the basis-change sensitivity of SOAP's diagonal second
moment, and its online advantage is not fully explained by correct (diagonal-approximation)
transport or basis alignment. Source: docs/start/H03_degenerate_subspace_soap.md § 4 P0 (with § 2
algorithm, § 5 metrics, § 6 items 1-2). Envelope: this machine's CPU only, FP64.

## Decision rule (as stated in the source, used as it is)

- **Supported**: full sharing reduces basis sensitivity, **and** its online advantage is not fully
  explained by correct transport / alignment.
- **Challenged**: fixing the omitted transport alone solves the problem.

How the two halves map onto the experiments:

| half | experiment | operationalisation (pre-registered) |
|---|---|---|
| "full sharing reduces basis sensitivity" | E-2 (generator A) | A1 ∧ A2 ∧ A3 below |
| "online advantage not explained by transport/alignment" | E-4 (generator B) | verdict_B below (arms_b.yaml) |

Verdict mapping: E-2 fails → challenged (the static premise does not hold). E-2 passes and E-4 shows
the sharing arm ahead of the best of {transport, align, full_ref} on the primary endpoint in the
predicted cells → supported. E-2 passes and E-3 shows transport (or transport + alignment) matching
sharing, or no arm differing → challenged. Mixed cells → inconclusive.

## Route (step by step, cheapest first)

1. **E-2 · generator A** (FP64, static, ~30 s CPU). Also covers § 6 items 1-2 (KCK^T vs diagonal
   transport, signs, permutations, in-cluster rotations, block totals) as semantic tests.
2. **Trial (mine): does the gap rule fire online?** With factors estimated from 4×4 gradients and
   shampoo_beta 0.95, the EMA has ~20 steps × 4 columns of samples, so the estimated gap of a truly
   degenerate pair is dominated by sampling noise (~15-30 %), far above tau_in = 0.03. If clusters
   almost never form, the doc's 4×4 B cannot test sharing at all, and B must be made representative
   (lower factor-estimation noise, e.g. more columns, as in a real 1024-wide block) — a design
   choice to settle before E-3, not after.
3. **E-4 · generator B** (online quadratic), designed from 1-2.

## E-2 pre-registered criteria (gen_a.criteria, arms_a.yaml)

- A1: clustered delta (0, 1e-4, 1e-2), all sizes, ratios, rho, angles: the full-sharing arms
  (share_w1, align_share, plain_share, full_ref_share) have max S_basis ≤ 1e-10.
- A2: ratio 16, theta 45°, every clustered delta, size and rho: median S(transport) ≥ 0.05 and
  median S(full_ref) ≥ 0.05 (sensitivity remains after correct and exact transport).
- A3: delta 0.1 control: no cluster forms and share_w1 ≡ transport.
- Descriptive: 90° separates the missing-transport defect (plain > 0, transport ≈ 0) from
  intrinsic sensitivity (45°); diag-transport error at rho 0.5; share_bias (information given up).

Known in advance (not a finding): in A, alignment also gives S ≈ 0, because the history's basis is
known. A cannot separate sharing from alignment; that is E-3's job.

## Trials (design only, never evidence; research/work/T-0010/trials/)

- gap_trial (RUN-0011): two-sided 4×n, transport arm. 4×4, shampoo_beta 0.95: the designed pair is
  never linked (median estimated gap 0.22); 0.99: 4 %. n = 256 without rotation: 70-100 % linked.
  Random-skew rotation 0.01 rad/step: never (the EMA smears the rotating spectrum).
- gap_trial2 (RUN-0012): one-sided 4×n, curvature vs noise rotation. Links only at n = 256,
  sigma = 1 (40-75 %), rotation ≤ 0.002; never at n = 4, never at sigma = 0.1 (the Adam jitter of
  the deterministic gradient lifts the pair unequally, gap ~0.25), never with noise rotation 0.01.
- Consequence: the source's 4×4 B cannot exercise sharing. It is kept as specified (doc4x4) and
  reported; the decision is carried by a one-sided 4×256 family (rep4x256), whose factor sample
  count is closer to a 1024-wide LLM block. Only engagement was looked at in the trials, no arm
  comparison of losses (single-seed smoke runs of the final code were engineering checks).

## E-4 pre-registered decision (gen_b.analyse / classify, arms_b.yaml; revised after RV-0009)

- Predicted cells (6): rep4x256, delta ∈ {0, 0.01}, sigma 1, rotation 0 or 0.002 (curvature,
  noise) — where the trials show the gap rule engaging.
- Comparators that decide: transport (B1) and align (B2), i.e. what a diagonal-state SOAP can do
  ("correct transport / alignment" in the rule). full_ref (exact transport from the full C, which a
  diagonal-state SOAP cannot store) is a separate reference endpoint, reported beside the verdict.
- Statistic: share (B3) vs comparator, paired geometric-mean ratio of E_final (mean f over the last
  256 steps) over 20 evaluation seeds, percentile bootstrap 95 % CI. lr per (cell, arm) from
  {1e-3 … 1e-1} on 5 separate tuning seeds.
- Cell class: unexercised (share's pair engagement < 0.25); advantage (ratio ≤ 0.95 and CI upper < 1
  vs both B1 and B2); no_benefit (CI lower > 0.95 vs at least one of B1, B2: a ≥ 5 % benefit over
  transport/alignment is excluded); imprecise otherwise.
- verdict_B: invalid if any run has a numerical failure (never imputed); online_advantage if ≥ 4
  advantage cells; no_online_advantage if ≥ 4 no_benefit cells; else inconclusive.
- H-0010 verdict: E-2 pass ∧ online_advantage → supported (scoped by the reference endpoint: if
  share does not beat full_ref, the claim says the advantage is over storable transport only, and an
  exact transport would reach it); E-2 fail, or no_online_advantage → challenged (sub-reading from
  transport vs plain: "transport alone fixes it" when plain is worse and share adds nothing; "no
  online problem at all" when all arms tie); inconclusive otherwise (imprecise / unexercised).
- Reported, not gated: het16 (does sharing cost when coordinates differ), share_random (a first look
  at the shrinkage alternative that P2 owns), share_noalign, share_w0.5, eo_refresh (refresh-only EO
  control: KL-Shampoo factors, FP32 and the 256-side preconditioner of the locked default are not
  reproduced), online S_basis, refresh update jumps, refresh reconstruction/orthogonality
  diagnostics, doc4x4 engagement.

## Note on the locked baseline (for P1's B0/B1)

EO v0.5.0 `legacy_soap.SOAP` (the locked commit) refreshes the basis every step by one warm-start
power iteration + QR, re-sorts the columns by estimated eigenvalue, and returns `exp_avg_sq`
unchanged: no rotation transport and no permutation of V (its docstring says V is permuted on the
QR path; the code does not). The warm start keeps the basis close to the previous one, which acts as
an implicit alignment. P0 includes an `eo_refresh` arm that reproduces this refresh rule only (its
factors are plain Gram EMAs, not the locked default's KL-Shampoo factors).
