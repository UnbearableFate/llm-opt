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
| "online advantage not explained by transport/alignment" | E-3 (generator B) | to be fixed in the E-3 manifest before dispatch (sketch below) |

Verdict mapping: E-2 fails → challenged (the static premise does not hold). E-2 passes and E-3 shows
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
3. **E-3 · generator B** (online quadratic), designed from 1-2.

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

## E-3 sketch (provisional; fixed after the trial)

- Loss f(W) = ½ tr((W−W*)ᵀ H_L (W−W*) H_R), gradient H_L (W−W*) H_R + noise with Kronecker covariance
  σ² S_R ⊗ S_L; near-degenerate spectra (1, 1+δ, 10, 100)-type; curvature or noise axes rotate by
  0 / 0.002 / 0.01 rad per step; σ ∈ {0, 0.1, 1}; 4,096 steps; 20 evaluation seeds (common random
  numbers across arms) + separate tuning seeds; factors estimated from gradients (no oracle).
- Arms: plain, eo_like (EO v0.5.0 legacy SOAP behaviour, below), transport (B1), align (B2),
  share (B3 = B2 + sharing, ω = 1, hysteresis, 4-step ramp, none before step 128), full_ref (exact
  diagonal from the full EMA C); secondary: share ω = 0.5, transport + sharing without alignment,
  random grouping of the same sizes (a first look at the shrinkage alternative that P2 owns).
- Same lr grid for every arm, best lr per arm and cell chosen on the tuning seeds.
- Primary endpoint (to freeze): final excess loss (mean of f − f* over the last 256 steps), paired
  log-ratio share / best-of{transport, align, full_ref} over the 20 seeds with a bootstrap 95 % CI;
  advantage = geometric-mean ratio ≤ 0.95 and CI upper < 1. Secondary: online S_basis at refreshes,
  update jump at refreshes, divergence count, time-to-target.

## Note on the locked baseline (for P1's B0/B1)

EO v0.5.0 `legacy_soap.SOAP` (the locked commit) refreshes the basis every step by one warm-start
power iteration + QR, re-sorts the columns by estimated eigenvalue, and returns `exp_avg_sq`
unchanged: no rotation transport and no permutation of V (its docstring says V is permuted on the
QR path; the code does not). The warm start keeps the basis close to the previous one, which acts as
an implicit alignment. P0 includes an `eo_like` arm so this behaviour is measured, not assumed.
