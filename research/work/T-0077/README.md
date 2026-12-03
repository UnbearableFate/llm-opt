# H07-A controlled action and response measurement

T-0077 implements the S1 measurement harness for H-0061. The preparation uses synthetic semantic fixtures. Development calibration and confirmation require separate sealed execute tasks with fresh system IDs and seeds.

## Run and retain

Run from the repository root with the project's locked Python environment. The task check runs the fixture and the semantic suite on one CPU core. `H07_A_PYTHON` can point at a different installation of the locked environment.

```bash
bash research/work/T-0077/test.sh
```

To retain a fixture result, supply a new absolute output path in an existing scratch directory. For a sealed run, retain the exact input config, raw JSON, stdout and stderr, and `/usr/bin/time` output. The `run` subcommand has no default evidence inputs. Set `stage` to `development` or `confirmation` in the sealed configuration. The wrapper below assumes `project_python`, `sealed_config`, and `raw_result` identify those paths.

```bash
export PYTHONPATH=src CUDA_VISIBLE_DEVICES=
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
core=$("$project_python" -B -c 'import os; print(min(os.sched_getaffinity(0)))')
/usr/bin/time -v timeout 3600 taskset -c "$core" "$project_python" -B \
    -m physopt.experiments.h07_a run --config "$sealed_config" --output "$raw_result"
```

The JSON configuration contains `stage`, `instances` (entries with `id`, `family`, `setting`, and unsigned 64-bit `seed`), `groups` (integer counts for `fit`, `tune`, and `score`), `probes` (draws in each action-probe set), `probe_sd` (Gaussian measurement noise), and `gap_tolerance` (absolute loss units). IDs begin with the stage name and `-`. Each instance has a unique ID and seed. Seal all knobs for execution, including `probes`, `probe_sd`, and `gap_tolerance`. Their engineering defaults are 16, 0.1, and 0.005. The CLI takes explicit instance lists so the scientist can allocate the required 20 fresh systems per family and seal supplemental settings separately. The supported settings are listed below. Validate time and artifact size in a separately authorized development run before sealing confirmation.

The fixture command uses 9 synthetic IDs, 6/4/4 groups per purpose and split, and 8 action probes per set. The first complete task check used 1.36 CPU seconds across both commands and about 1.78 seconds of wall time. These measurements describe the fixture. Record formal use from the actual sealed invocation. The header includes a deterministic SHA-256 over the raw JSON. Timing goes to stderr and stays outside that digest. The runner publishes a complete file atomically, refuses to overwrite it, and exits on nonfinite output or other errors. Retain stderr and the metered process exit status for failed runs.

## Plant and expected action values

Each system has two parameter coordinates `(x,y)`, a two-coordinate optimizer, and a plant that integrates delivered motion against an external load. The fixed projector is `diag(1,0)`. A real step computes the gradient of the instantaneous potential `g_x x + k(y-1)^2/2` under the plant's drive `g_x`. For the length control the potential's complementary term is `-0.4 y`. The real proposal is AdamW without decay, with `β₁=0.6`, `β₂=0.8`, `ε=0.07`, and ordinary bias correction. Then the simulator applies group-specific decoupled decay and adds `(a d_x, d_y)`. A real step advances the common gradient and step counters by one. The LR is constant per instance, sampled uniformly from `[0.09,0.11)`. The stiffness `k` is sampled independently from `[0.25,0.45)`. The complementary weight decay is `0.03`. The projected decay coefficient is `(1-κ)/η`, with retention `κ=0.8` and `κ=0.98` in the smoothing control.

Four warmup steps use zero projected drive. The following four real steps use the gradients `(h g₁,h g₂,h g₃,-0.5)`, with a random hidden bit `h ∈ {-1,1}`. The first pulse is `0.6`. The second satisfies `d₂ = -κ d₁`, and the third cancels the projected first moment. Opposite signs give identical second moments, zero third proposal, and identical projected position and optimizer state by the fourth observation. For nominal `κ=0.8`, their fixed four-observation EMA at decay `0.8` is also identical. This makes it possible to compare histories at the same enhanced current state and the same ordinary smoothing and extrapolation summaries. The construction uses real proposals and optimizer updates throughout. The zero setting disables the pulses.

At issue, the plant latches `b = clip(x/κ⁸,-1,1)`. For real step `j` of the block it uses `g_x = -0.48 + 0.09 b + 0.16 c_j`, with coupling `c_j` and load `q_j` as follows. All load entries are expressed in units of the instance LR.

| Family/setting | Coupling `c_j` | Load `q_j/η` | Analytic diagnostic |
| --- | --- | --- | --- |
| `constant/nominal` | 0 | `0.48` | Fixed half action |
| `current/nominal` | 0 | `0.48 + 0.42 b` | Demand varies with today’s coordinate |
| `hidden/nominal` | `h` | `0.48 + 0.39 h` | Opposite hidden signs can require opposite actions at the same current state |
| `null/nominal` | 0 | `1.35` | Full action is optimal, so damping has no benefit |
| `constant/length` | 0 | `1.13` | Load integration depends solely on the length of delivered motion |
| `current/smoothing` | `s` | `0.48 + 0.39 s` | The fixed EMA is sufficient given the current proposal |
| `hidden/zero` | 0 | `0.48` | Pulse and action channels have zero coupling |
| `hidden/fast` | `(-1)^j h` | `0.48 + 0.39 (-1)^j h` | Feedback switches every step and the load perturbation cancels over the even block |
| `null/white` | independent symmetric signs | `0.48 + 0.35 c_j` | Unpredictable real gradients and loads, with zero action coupling |

In the smoothing setting `s = tanh(100(EMA(u) − 0.2 u_last))`. In all settings the plant has an error state `e` initialized to zero. It updates by `e ← e + D_x + 0.08 D_y − q_j` during the block. The length control uses `||D||₂` as the actuator term. The zero and white settings remove the actuator. Every arm and family uses the same terminal probe loss `(e − ξ)^2`, with `ξ ∼ N(0, probe_sd²)` shared across arms for each probe. The outcome depends on integrated applied displacement.

For the projected actions, `d_x` is driven by the latched sensor and `d_y` evolves from the complementary trajectory, which is unchanged by the action. Write `X=Σd_x`, `Y=Σd_y`, `Q=Σq_j`. Starting from zero error, expected loss in the directional plant is `(a X + 0.08 Y − Q)^2 + probe_sd²`. The continuous optimum for `X ≠ 0` is `(Q − 0.08Y)/X` before clipping. The evaluator enumerates the discrete menu `{0, 0.5, 1}` with genuine ties preserved. For length, it evaluates `(Σ hypot(a d_x,d_y) − Q)^2 + probe_sd²`. At zero coupling all three actions tie. White noise adds `16(0.35 η)^2` to the common expected loss. The analytic evaluator computes the sequences before reading either probe set. The separate probe oracle uses the same simulated terminal states and minimizes only the independent `oracle-probe` sample means.

## Times, observations, and comparisons

| Time | Event |
| --- | --- |
| After step 4 | Fork a twin and apply one exogenous perturbation. The visible probe adds 0.45 to `x`, the hidden probe flips `h`, and the optimizer probe adds 0.08 to projected `m`. |
| Steps 5–8 | Collect four completed real updates per branch. Perturbations themselves generate no observation or regression target. |
| After step 8 | Issue five projected update predictions for steps 9–13 in each branch separately. In separate natural action groups, issue one choice for the block of 16 real updates at steps 9–24. |
| After forecasts and decisions | Score response differences and terminal action counterfactuals. The block action stays frozen through step 24. |

The base record S contains post-step projected `x`, `u=d_x/η` from the real unmodified proposal, gradient/m/v log-RMS across the two coordinates (regularized log floor), log LR, and the real step number. A adds projected bias-corrected `m` and the corresponding inverse second-moment scale. S4/A4 add the other three real proposals in the window. S/A-random use fixed random features of the matching current information and have the same number of coefficients as S4/A4. History resets at every independent prefix. The deployment APIs receive only the four immutable observation rows. They receive neither plant identifiers nor the hidden bit, complementary state, evaluator state, samples, future gradients, or sibling observations.

The response models fit actual individual trajectories and directly emit the next five proposals in one call. Persistence, one-step linear extrapolation extended over five steps, and fixed EMA are deterministic response controls. The full-state reference computes the conditional mean by integrating the real recurrence, enumerating all 32 white-noise paths for five steps. The scorer subtracts twin predictions and targets only after independent forecast calls. It reports paired response error RMS, E5 using only matched fit-pair response RMS for that perturbation, conditional signal, exact twin replay discrepancy, independent-draw RMS noise from repeated paired draws, and error ratios to tune-selected current and current/smoothing controls. E5 and ratios are withheld when the signal fails the noise/floor check. Error ratios are also withheld for a near-zero comparator error. Absolute errors and raw data remain available.

Action models use basis-sign-invariant features including norms, inner products, and historical Gram entries. Ordinary action models use persistence, extrapolation, or fixed EMA scalar summaries with the same history-model feature width. All action models fit differences to full using `(a−1) b₁·φ + (a−1)² b₂·φ`. Learned models share identical fit/tune examples and ridge candidates `{10⁻⁴,10⁻²,1}`. Scaling uses fit only. Tune selects ridge and a fallback bound, the empirical 95th percentile of each tune group's maximum absolute nonfull prediction error. Choices stay full when predicted advantage fails to exceed that bound. This empirical bound describes the tuning sample. Finite-sample coverage remains a separate calibration question. Tune also freezes the best fixed action and the strongest current, smoothing, and history policies. The matched-norm arm uses the frozen history decision and runs its own dynamics. Each step takes the norm of its own hypothetical `(a d_x,d_y)` and applies it along its own full proposal, with an explicit zero-norm rule. In the length-only control it matches delivered length exactly, even as its actual parameters diverge.

## Split, retained fields, and interpretation

All streams are keyed by stage, instance seed, family/setting, group ID, and purpose using BLAKE2b and NumPy's default generator. Fit, tune and score have disjoint independent prefixes. Each response probe and action group has a separate prefix stream. Arms within a group share the initial state, future forcing, and relevant probe draws. The exact replay repeats the original twin with identical forcing. The response repeat uses a separate forcing draw shared by the two branches. Fit, tune, held-out `oracle-probe`, and held-out `score-probe` have independent streams. The oracle choice is made before opening `score-probe`. The analytic choice minimizes conditional expected loss and is scored using the same held-out draws as the policies. It is a ceiling for the projected action menu in expectation. The full-direction norm arm is outside that menu.

The raw JSON keeps config, system parameters, action menu and times, every split/group/branch/draw ID, visible histories, response predictions and targets, both noise measurements, action estimates and choices, per-action scores from both held-out probe sets, analytic values and ties, and norm trajectories. `counts` exposes real gradient calls across phases, extra analytic evaluations, forecasts, fit/tune rows and candidate solves, scoring probes, and zero GPU hours and LLM tokens. These arrays and counts support independent recomputation. Retain the JSON as an artifact of the future sealed job and register actual use from timing with the corresponding attempt.

Paired group scores report gains against full, frozen fixed, current, smoothing and matched-norm arms. Per-instance summaries first average score groups within a system. Their intervals quantify conditional Gaussian measurement noise using common draws. Action-gap comparisons indicate whether the analytic best can be distinguished from all strictly worse actions, with simultaneous within-group intervals. Empirical classes use the simplest policy within the configured tolerance of the analytic action, after any simpler policy is distinguishably worse. The fixed and full cases permit ties. If measurement cannot resolve the simpler candidate, the class is `unresolved`. A history claim also requires positive measured gains over the frozen competing explanations within the same analysis. The harness reports this classification alongside action-value errors, history/strongest-viable error ratios, empirical oracle gains, and the fraction of identifiable oracle gain achieved by history.

Population summaries use whole independent systems and bootstrap paired system-level summaries within each stratum. The Wilson interval counts history claims on each negative stratum and exposes unresolved systems separately through classification counts. It does not establish a 5% false-positive bound at 20 systems. Group and probe counts describe conditional measurement replication. The experiment is a finite controlled plant and one fixed action block. Its synthetic fixture checks mechanism, state timing and scoring. It provides no calibration measurements or evidence about LLM training, long-run stability, rotating bases, training quality, or resource payback.
