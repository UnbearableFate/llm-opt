# T-0016 · H-0018 (H05-P0) test plan

Hypothesis: on CPU quadratics (d 2–128, κ 10–1e4, β1 ∈ {0, 0.9, 0.99}, then Adam second moment and noise), the
trajectory-estimated slow mode is reduced by a short momentum pulse, the same base iteration then reaches the
error target sooner (preparation counted), and the method rejects the noise re-excitation and uncontrollable
negatives. Source: docs/start/H05_mpemba_state_control.md § 3 (algorithm § 2). Decision rule (doc § 3, used as
written): supported = the estimated version reduces the pre-specified mode repeatedly at several κ and reaches
the target faster after returning to the same base iteration; challenged = only the exactly known mode works,
the estimate is unstable, or preparation costs more than it saves. Ceiling: CPU only, no GPU.

## Step 0–1 (trials, RUN-0019; scripts and outputs in feasibility/)

`oracle_map.py` (eigen-analysis of the momentum map over the doc grid, exact knowledge) and `exact_screen.py`
(simulated exact-knowledge pulses, H = 3, against mzero / same-norm random / LR ×1.5, ×2 / one Anderson step;
two spectra, σ 0 and 1e-2). Not evidence; they shaped the design:

1. Doc window (0.90, 0.995) + real modes only: with ηλ_max ≤ 0.5 the truly slowest mode is outside the window
   whenever κ ≥ 1e3 (μ ≥ 0.9995); in log-uniform spectra the in-window mode is a near-degenerate intermediate
   one for d ≥ 16; at β = 0.99 the in-window real modes are mostly momentum transients (μ ≈ β).
2. β = 0: momentum is overwritten each step, so momentum control is impossible (c = 0) — a built-in negative.
3. Under the doc controller (10 % per-step cap on ‖m‖), even exact knowledge never predicts a ≥ 50 % drop for an
   in-window curvature mode (min-energy pulse needs 0.3–6 × ‖m‖ per step); it passes only on momentum modes,
   whose removal gives no time gain.
4. Uncapped exact control removes the mode and saves many steps only where that mode is the bottleneck (d = 2 at
   κ = 10 and 100); elsewhere 0–7 steps. One Anderson extrapolation from the same trajectory matches or beats it
   wherever there is a gain, and also gains where the pulse does not.
5. Smoke runs of the estimator: accurate in the closed 2-D case (μ̂ within 3e-5, â within 0.5 %); in compressed
   d ≥ 16 windows the one-step model often does not beat persistence by 20 %; with σ ≥ 1e-3 the 20 % gate
   rejects most instances. The doc's transient gate (≤ 1.5×) also blocks the large kicks that uncapped control
   needs; the doc's Frobenius controllability in scaled coordinates is ≈ 0.06 in the 2-D case (passes 0.05, not
   0.1).

## Step 2 (now): E-0007, momentum stage — task T-0020

Design, readings and the pre-registered rule: src/physopt/configs/h05_p0/DESIGN.md (branch sr/T-0020).
Exact and estimated groups × controller variants `doc` (PRIMARY: § 2.4 as written, cap 0.1·max(‖m‖, warm-up
RMS)), `doc_cur` (cap on the current norm only, reported) and `open` (mechanism probe: lowest controllability
check 0.05, no cap, no transient gate); baselines mzero, LR ×1.5/×2, Anderson, same-norm random pulses; sets
main (432 cells), iso, n2 (noise re-excitation), n3 (near-orthogonal actuator); 20 instances per cell; about
0.3 cpu·h. After RV-0014 the rule judges the policy over all open instances (censored time, prep charged to
refusals), counts only resolved estimated modes, uses time-to-target only (fixed horizon descriptive), and
qualifies each negative instance by ground truth (≥ 20 per set).

Why `doc` is primary (route decision): the hypothesis tests the doc's algorithm, and P1 is planned with the same
controller (cap 0.1, 0.05/0.2 only at its calibration point). Choosing a relaxed variant after the trials showed
that the default cannot act would be lowering a gate to get a positive result (doc § 2.4). `open` is reported
to say whether a failure comes from the constraints or from identification.

## Step 3 (only if est_doc is supported or inconclusive): Adam stage

Add Adam's second moment (log(v+ε) as a third state block, § 2.1) and repeat the main grid on the cells where
the momentum stage acted, same rule. If est_doc is challenged at the momentum stage the Adam stage cannot rescue
the verdict on the doc's algorithm and is not run; a variant that relaxes the cap (if `open` passes) would be a
new candidate hypothesis with its own gate, not a step of this one.

## Outcome → next decision

- est_doc challenged, est_open passes at ≥ 2 κ: report "the mechanism works only without the doc's cap and
  transient gate, in isolated-mode cells; Anderson comparison as measured"; candidate child hypothesis only if
  the open variant beats Anderson there.
- est_doc challenged, est_open fails too: report which gate blocks (identification vs control vs cost).
- est_doc supported/inconclusive: Step 3.
