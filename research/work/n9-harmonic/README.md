# T-0080 · Discrete harmonic measurements

Run one deterministic spectrum, noise power, cooling power and cooling length per call. The module uses the locked CPU environment and exact expectations under independent centered Gaussian mode noise. Each call produces one raw JSON file. A second command summarizes supplied files without running any new cells.

```bash
set -euo pipefail
cd /home/yu/workspace/llm-opt-worktrees/T-0080
scratch=$(mktemp -d /home/yu/workspace/llm-opt-runs/tmp/T-0080-timing.XXXXXXXX)
trap 'rmdir "$TORCHINDUCTOR_CACHE_DIR" "$scratch"' EXIT
export TMPDIR="$scratch" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
unset PYTEST_ADDOPTS PYTEST_PLUGINS
project_python=/home/yu/workspace/llm-opt/.venv/bin/python
core=$("$project_python" -B -c 'import os; print(min(os.sched_getaffinity(0)))')
timeout --signal=KILL 300 /usr/bin/time -f 'wall_s=%e cpu_user_s=%U cpu_sys_s=%S peak_rss_KiB=%M' \
    taskset -c "$core" "$project_python" -B -m physopt.experiments.n9_harmonic run \
    --spectrum single --power 1 --steps 12 --early-hold 12 \
    --staircase-windows 24 32 48 --probe-stride 4 --out "$scratch/cell.json"
taskset -c "$core" "$project_python" -B -m physopt.experiments.n9_harmonic summarize \
    --out "$scratch/summary.json" "$scratch/cell.json"
cat "$scratch/cell.json" "$scratch/summary.json"
unlink "$scratch/cell.json"
unlink "$scratch/summary.json"
```

The checked-in example is the raw output of the cell command. The bounded development timing took 1.12 s wall time, 0.34 s user CPU, 0.08 s system CPU and 79,360 KiB peak RSS. It covered the short fixture at regular-stride probes before the review added dense probes. The revised semantic script covers 18 cases including independent quadrature and finite products, branch provenance, fast decay recovery, temperature comparison, and end-to-end CLI and summary behavior. Smooth Research records its elapsed time on the revised commit.

## Inputs and exact dynamics

| Input | Convention |
| --- | --- |
| `--spectrum single` | One mode with `η₀ = 1`, `λ = 0.05`, and `σ² = 1`. Omit `--kappa`. |
| `--spectrum log_uniform` | 400 equally weighted modes by default, uniformly spaced in log curvature and including the bounds `[1e−5, 0.5]`. |
| `--spectrum inverse_sqrt` | 400 equally weighted modes by default, at midpoint quantiles of the density proportional to `λ⁻¹ᐟ²` on the same bounds. Its inverse CDF is `(√λ_min + u(√λ_max − √λ_min))²`. |
| `--kappa` | Choose 0 (flat), 0.5 (intermediate) or 1 (aligned) for multiple modes. The noise variance is `λ^κ`. Reported loss is the uniform mode average of `λx²/2`. |
| `--power`, `--steps` | Select one of 0.5, 1, 2 and a positive integer D. The primary fit uses D = 250, 500, 1000, 2000, 4000, 8000. |
| `--early-hold` | Number of constant-rate updates following the early fork and before cooling. Defaults to D at D = 1000 and zero elsewhere. Zero requests only the late fork. |
| `--staircase-windows`, `--probe-stride` | Defaults 2000, 4000, 8000 and 64. Include the initial and terminal probes and all steps from 1 through 63 within each branch's window. Short fixtures can override the windows, the regular stride and the mode count. |

Let `x_t` denote the state before update t. Each mode uses `x_{t+1}=(1−η_t λ)x_t+η_t ξ_t`, with noise variance `σ²`. Its variance contraction is `q(η)=(1−ηλ)²`, and its stationary variance at a stable constant rate is `ησ²/[λ(2−ηλ)]`. Deviations of the variance from this fixed point contract by `q^t`. The variance relaxation time is `−1/log(q)` in steps.

Cooling applies `η_t = η₀(1−t/D)^p` for t = 0 through D−1. The terminal rate is zero at the state `x_D`. Applying an extra update at zero leaves both variance components unchanged. For replicas sharing the same stationary draw at the fork, the shared component S is the surviving covariance and the independent component F is the surviving post-fork noise. They evolve as `S' = qS` and `F' = qF + η²σ²`. The variance at either endpoint is `S+F`, and at their midpoint it is `S+F/2`. Twice the endpoint-to-midpoint loss difference therefore measures the loss of F. The early fork changes how much initial variance is shared and preserves each replica's stationary marginal at the start of cooling.

### Continuum endpoint benchmark

An injection with s remaining updates enters with variance `η₀² σ²(s/D)^(2p)`. It survives the product of q over the following s−1 updates. In the endpoint layer, the log of that product is asymptotic to `−a s^(p+1)/D^p`, where `a = 2λη₀/(p+1)`. This follows from `log(q) ∼ −2λη` and the leading sum of the remaining rates. The contributing s scale as `D^(p/(p+1))`. For each fixed positive curvature, the initial-state term decays exponentially in D.

Set β = p/(p+1) and ν = (2p+1)/(p+1). Substituting `s = u D^β` in the integral for the noise sum gives

```text
V(D) ∼ D^(−β) η₀² σ² ∫₀^∞ u^(2p) exp(−a u^(p+1)) du
     = D^(−β) η₀² σ² Γ(ν) / [(p+1) a^ν].
```

To obtain the total-loss prefactor, multiply each variance prefactor by `weight × λ/2` and sum. The JSON compares this asymptote to an independent reverse-time product and injection sum and compares that sum with the forward finite-step recursion. The late-fork replica-to-asymptote ratio isolates the noise sum. The total-to-asymptote ratio also includes the surviving common initial covariance. The fixtures separately integrate the continuum expression and evaluate finite products. The fixed-curvature asymptote can converge slowly for the flattest modes in a finite grid.

## Staircase, prediction and temperature comparison

The 0.8 and 0.5 branches start from equilibrium at η₀. The 0.25 branch starts from the actual terminal distribution of the 0.5 branch. Every branch has a constant-source-rate twin starting at that same distribution. Common future Gaussian kicks for the staircase are accounted for in expectation by the marginal branch and twin losses. The river slope is zero.

Each trace reports 1-, 2- and 3-exponential fits to `ΔL = −A(1−K(t))`. The component amplitudes are nonnegative and add to A. Dividing each amplitude by A yields its kernel weight. The fits use unweighted least squares in loss scaled by the peak observed magnitude, three deterministic initializations and time bounds from 0.001 steps to 10,000 times the corresponding window. The raw output exposes the fitted and observed normalized kernel, residuals, solver status, time bounds, the first positive probe and the fraction of fitted amplitude already visible there. It also records the response remaining at the end of the window. Fast decay can be unresolved on a coarse cadence, and a long tail can fit the observed samples while leaving A or τ poorly determined. The regular-cadence-only three-exponential fits and their own calibration provide a sampling sensitivity check.

For the exact stationary audit, each mode contributes its equilibrium loss drop to A, with decay `q(η_to)^t`. The weighted exact integral uses the exponential interpolation `−1/log(q)`. The output also includes the integer-time sum starting at t = 0, which uses `1/(1−q)`. The actual fraction of the stationary drop observed by the window and the twin drift identify the effects of the finite window and the quarter-rate branch's transient starting distribution.

The predictor takes the three-exponential fits. It regresses log of fitted integral time against log of destination rate relative to η₀. The negative slope is γ, and exponentiating the intercept gives the time at η₀. It estimates `C(η₀)` from A divided by the rate change in the small step. For held-out schedules, the predictor uses that C as a constant, keeps the small-step mixture weights, and rescales its times to the fitted integral time at η₀. Each component time then scales as `(η/η₀)^−γ`. Its equilibrium loss is `weight × C(η₀) × η`. A one-step exponential relaxation toward that equilibrium gives separate predictions for surviving shared loss and independent fresh loss. This reduced model takes only staircase fits as inputs. The evaluated cell reports prediction errors for total and replica loss, and the response-only exponent `p/(1+pγ)` when its denominator is positive.

At η₀ the code observes the replica thermometer at the first integer step at or after `3τ_int(η₀)` and compares it to the small-step estimate `C(η₀)η₀`. The signed relative gap is `ratio−1`. The relative gap is its absolute value. The exact infinite-time replica thermometer is the stationary loss. Comparing that value to the same estimated `C(η₀)η₀` exposes the finite-window contribution. The JSON also supplies the exact derivative of stationary loss, which includes the discrete-rate correction. The summary subtracts aligned from flat relative gaps within the same spectrum and staircase settings, and reports both observed ratios and their infinite-window counterparts.

## Output schema

| Raw `n9-harmonic-cell-v1` key | Contents |
| --- | --- |
| `input`, `modes`, `stationary_start_variance` | Resolved inputs and ordered per-mode parameters and start variance. |
| `staircase`, `response_model`, `cadence_only_response_model`, `river_slope` | Stage identities, starting and terminal variance, sampled branch and twin losses, three fits, the regular-cadence sensitivity fit, and exact audits. The two calibrations include times at η₀, weights, γ and regression residuals. |
| `thermometers` | Elapsed updates, finite and infinite values and ratios, finite endpoint components, missing equilibrium fraction and derivative audit. |
| `cooling` | Last applied and terminal rates, late and optional early fork, response-only β, and continuum benchmark. Each fork contains shared and fresh per-mode variances, total, midpoint and replica losses, the explicit midpoint evaluation of the replica loss, capture fraction, product-sum audit and both prediction errors. |

In `n9-harmonic-summary-v1`, each `slopes` entry groups one spectrum, κ, and p at a fixed mode count and staircase configuration. `primary` uses the six specified lengths when present. `available` uses all supplied lengths when at least two are available. Both report the negative log-log slopes and residuals of measured and predicted total and replica losses. The measured slope records its difference from the response-only exponent and median absolute relative prediction error. The summary retains capture fractions per length, comparisons per spectrum and κ, and flat/aligned pairs formed only within the same spectrum and staircase configuration.
