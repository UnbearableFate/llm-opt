# T-0064 · CPU development harness

Run one cell from the repository root. The output directory must be new. Use `smoke` in place of `cell --family inverse` to run all seven development families in a dimension.

```bash
prep_tmp=/home/yu/workspace/llm-opt-runs/tmp/n2-prep-T-0064
mkdir -p "$prep_tmp/inductor"
env TMPDIR="$prep_tmp" TORCHINDUCTOR_CACHE_DIR="$prep_tmp/inductor" \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
    timeout 300 /home/yu/workspace/llm-opt/.venv/bin/python -B \
    -m physopt.experiments.n2_response cell --family inverse --dimension 16 --seed 640016 \
    --out "$prep_tmp/example-inverse"
```

Python callers use `runner.run_cell(design.Cell(family, dimension, seed))`. The prediction interface is `models.fit_models(train, tune)` followed by `models.predict_all(fits, InputWindow(epsilon, initial_offset))`. Each of the eight held-out input vectors is predicted before the runner simulates a held-out observation.

## Dynamics and controls

The positive families are `slow`, `multiscale` and `inverse`. `switch` changes the Hessian at the midpoint of each window and reports errors on either side of the change. In reference coordinates, the basin is centered at `-r`, with dense positive definite Hessian `H`. The reference advances by `-eta H r` per step. SGD applies `-eta (1 + epsilon[t]) (H(z + r) + sigma xi[t])` in the original coordinates. The moving frame subtraction gives the recurrence implemented by the simulator. The scalar multiplier applies to every coordinate of the noisy gradient. Both branches start at `z=0`, share the same per-step Gaussian draws and use the same fixed probe loss `0.5 ||z - p||²` in the moving frame. The probe and training quadratic are separate observables.

The centered finite-difference check uses the independently derived response `pᵀ (I - eta H)^k eta H r` to an impulse, beginning at the first post-update observation. The inverse family has impulse weights of opposite signs and the slower term dominates after the first few steps. H05 supplies the random orthogonal basis and affine ridge solve. H07's fit-window standardization and free-roll conventions are used for the observed time series.

`memoryless` and `null` are algebraic probe fixtures with exact instantaneous gain and zero gain, respectively. They make zero gradient calls and consume zero draws. The independent `no_benefit` fixture uses a unit gradient in one coordinate and a probe loss of `0.5(1 + z[0])²`. Its balanced actions create transients while returning to the baseline terminal loss of 0.5. It uses one constant-gradient call per step and consumes zero draws.

The terminal oracle scores realized loss for each action in a fixed, balanced menu including the no-action baseline. The menu and draws are identical across evaluations. The audit records exact mismatches in steps, gradient calls, consumed draw count and digest, total LR and the summed perturbation before rounding the total. The reference denominator is baseline terminal loss above the fixed floor of zero. Excess at or below 1e-8 is unresolved. Exact ties favor no action.

## Identification, prediction and scoring

- The instance seed and separate named streams own system parameters, identification, tuning, held-out input, held-out observations, direction replicates, input diagnostics and oracle draws. Held-out inputs cover bipolar and step/recovery shapes, both signs and both amplitudes. Only scalar inputs and the known launch offset are available during prediction. The paired launch offset is exactly zero.
- One 1,024-row identification trajectory uses four randomized tones plus broadband random signs. The independent 512-row tuning trajectory uses the same generator and its own input and noise. A window must have at least three tone amplitudes at or above 0.005 in absolute epsilon units and a full-rank 128-tap lag matrix with condition number at most 100. White and smooth diagnostics each have epsilon RMS 0.02 and share a diagnostic-only noise stream.
- The primary model is a stable causal kernel, with a direct tap and exponential basis terms of half-lives 1, 2, 4, 8, 16, 32 and 64 steps. Comparators are a 128-tap FIR, delay-embedded DMDc, zero, instantaneous affine and instantaneous cubic. All use the same rows and three ridge candidate evaluations. The zero model is fixed and evaluates the same prediction three times. The common tuning objective is open-loop RMSE on the tuning window. Ties favor larger ridge. Models freeze after selection and all candidate failures are recorded.
- DMDc regresses the next scalar response on the previous four response samples and current plus three preceding inputs. At launch the residual history is zero after subtracting the known offset. The companion state advances on its own predictions, and candidates with transition spectral radius at or above one are rejected. FIR and the kernel also start with zero input prehistory.
- NRMSE uses post-update RMSE divided by the RMS of the corresponding observed paired response. Zero responses within 1e-12 get explicit status. A false nonzero prediction has no NRMSE and carries its RMSE and failure status. Direction is the sign of the mean paired loss change in the first quarter of the waveform. It is resolvable when the absolute realized contrast exceeds both 1e-6 and three sample SDs estimated from eight independently drawn paired replicates. Prediction failures count as incorrect on direction-resolvable cases. Reports keep all counts and individual strata, including undefined scores and abstentions.
- The strongest memoryless reference is the lowest mean NRMSE among memoryless models with a score on every held-out waveform. Its comparison is descriptive and cannot change predictions. The switch family is a separate validity check. The confirmatory split and its aggregation or acceptance rules are left to the sealed execute task.

## Artifact layout

`report.json` records fixture keys, RNG owners, model settings, scoring and fitting decisions, budgets and oracle audits. Each cell's `raw_array_namespace` names its prefix in `raw.npz`. Relative keys include `train/epsilon`, `tune/response`, `held_out/<waveform>/prediction/<model>`, `held_out/<waveform>/direction_response`, `diagnostics/white/epsilon` and `oracle/late/loss`. Paired observations always include the intervention and twin loss separately and their difference. Epsilon vectors have shape `(steps,)`, losses and predictions have shape `(steps + 1,)`, and direction replicate arrays have shape `(replicate, steps + 1)`. Input index `t` affects output index `t+1`. Nonfinite values are preserved in the raw archive, with JSON status and null scores.
