# T-0044 · H07-P1 gate-1 engine: entry points, outputs, measured costs

Mandate DOC-0072 (`research/work/T-0041/prep1-gate1-engine.md`, plan.md §2). Code: `src/physopt/experiments/h07_p1/`,
config `src/physopt/configs/h07_p1/gate1.yaml`, tests `tests/h07_p1/` (63 tests, ~30 s on CPU). Shared code
(Runner, `p1_forks`, `p1_prefix`, probes) is untouched.

## 1. Run it

Run from the repository root of the sealed commit (R1's RunSpec holds the data manifest path relative to it), with
`PHYSOPT_DATA_ROOT` set, `CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2`, one rank, one GPU:

```bash
R1=<R1 run dir, with checkpoints/step-{002731,003052,005783,006104,008834,009155}>
OUT=<output root>
python -m physopt.experiments.h07_p1 run-fork --fork 50M --r1-run $R1 --out $OUT --ledger $LEDGER   # replay + 6 arms, 128 steps
python -m physopt.experiments.h07_p1 run-fork --fork 50M --r1-run $R1 --out $OUT --tag ext          # only if 50M is not identifiable
python -m physopt.experiments.h07_p1 analyze --r1-run $R1 --out $OUT                                 # summary.json + summary.md
```

`--fork` is `50M | 100M | 150M`. `replay` runs the replay alone. `run-fork` replays unless
`<out>/<fork>/replay/replay.json` exists, and refuses to rerun a tag whose `run.json` exists. `--tag` takes `primary`
(arms of the config, horizon 128, evaluations at 32/64/128), `ext` (full/proj8/proj16, horizon 512, evaluations at
32/64/128/256/512) or any other tag with `--arms --horizon --eval-steps`. `analyze` is CPU-only and can be rerun
at any time, also with only some forks done (`--forks`); a checkpoint that is not identifiable at 128 steps shows
`needs_extension` and the gate stays provisional until its `ext` run exists.
Python entry points: `pipeline.run_fork`, `pipeline.run_replay_for`, `analysis.analyze`, `analysis.gate1`.

## 2. Outputs layout

```
<out>/summary.json, summary.md                 analysis over every fork found
<out>/<fork>/replay/   replay.json             what ran, digests, timings, peaks, compare_fork, r1_log_check, sketch-vs-exact
                       window_series.npz       per window step: captured fractions, x_n, u_n, grad/exp_avg/exp_avg_sq log-RMS, log eta
                       bases/{fixed,fresh}_r{r}.npy   U_r (D x r, FP32, orthonormal), digests in replay.json
                       compare_fork.json, layout.json, run/   replayed fork state vs R1's checkpoint; parameter order; evidence pack
<out>/<fork>/<tag>/    run.json                arms, horizon, evaluation steps, grid verdict, full-arm vs R1 log, dev fingerprint
                       grid/                   the fork grid's summary.json/.md and one run directory (with a final checkpoint) per arm
                       eval/<arm>/step-NNNN.npz   sample_ids, nll_sum (FP64 per sequence), n_tokens, runner_style_sum
                       eval/<arm>/arm.json     counters, span residuals, captured fractions, fork_check (full arm)
```

Disk per fork (two ranks): bases about 8 GB, one 0.48 GB checkpoint per arm, so about 11 GB (primary) and 1.5 GB more
for `ext`.

## 3. What the engine does, and where it differs from the mandate's wording

- **d_n**: `layout.DisplacementTap` reads θ_n, calls the real `Runner.train_step`, and returns
  `d_n = θ_{n+1} − (1 − η_n·wd_g)·θ_n` over all unique trainable parameters in `ModelAdapter.named_parameters()` order
  (D = 41,689,600). The decayed state uses AdamW's own arithmetic (`x.mul_(1 − lr·wd)`, skipped for wd = 0). It
  requires every `lr_scale == 1.0`.
- **Sketch** (`sketch.WeightedSketch`): the mandate's "append a column, thin SVD, keep 2r" is implemented in Brand's
  stable form, not through a D-length Gram matrix. U (D × (2r+1), FP32) stays orthonormal, σ is FP64. Each append
  projects the column on U in FP32 (second pass when more than half its norm is in the span), then takes the FP64 SVD
  of the (2r+1)² matrix K = [[√ρ·diag σ, Uᵀc],[0, ‖p‖]] and rotates U in row chunks. Columns are `√(1−ρ)·d_n/η_n`, ρ = exp(−1/256).
  `basis(r)` returns the first r columns cleaned to orthonormality as U(UᵀU)^−1/2 in FP64 (orthonormality error
  1e-7 measured). The exact top-r reference exists for the 64-step basis window only (64 × D FP32 on the host,
  FP64 Gram).
- **Replay** (`replay.run_replay`): one sketch pair fed through basis window, second window and the last step. U_r^fixed
  is taken after step 64 and saved with a digest; U_r^fresh is taken at the fork from the same sketches. Recorded
  numbers use FP64 chunked accumulation. The replayed fork state is saved and compared with R1's fork checkpoint
  (310 tensors, bitwise on the L4), and the replayed steps' loss/lr/grad-norm are compared with R1's log.
- **Arms** (`arms.BranchArm`, through `run_fork_grid`): snapshot θ_n → real `train_step` → d_n → write
  `θ' = decayed + D_n`, with `D_n = UUᵀd` (proj, fresh) or `d − UUᵀd` (comp). `full` only observes captured fractions of
  the fixed bases. Counters in the fork grid's work record: `matvecs` / `matvec_columns` are the intervention's own
  products (2 per projected step: Uᵀd and Uc); `diagnostic_matvecs` count the span checks (every `residual_every`
  = 4th step) and `full`'s observation; `gradient_passes` and `hvp_passes` stay 0; U bytes are in `persistent_bytes`.
  Evaluation is a separate meter (`evaluations`, `forward_passes`, `forward_tokens`, `seconds`).
- **Span residual**: the intended displacement is in span(U) to ~1e-7 (the ≤ 1e-5 validity flag uses it). The
  realized FP32 displacement `θ'_{n+1} − decayed` carries half an ulp of θ' per element: measured ~9e-5 relative.
  Both are in `arm.json`.
- **Evaluation** (`evaluation.py`): per-sequence NLL over every text/dev sequence (980 sequences, 1,003,520 tokens),
  FP64 sum of FP32 per-token values, the same microbatch slicing as `Runner.evaluate`. The `full` arm evaluates V_0
  twice (bitwise equal) and checks the totals against `Runner.evaluate` (`fork_check.json`; measured relative
  difference 8e-10, and the Runner-style sum is bitwise equal).
- **Analysis** (`analysis.py`): plan §2 as written (token-weighted V, paired bootstrap 10,000 / seed 0 with shared
  multinomial counts, identifiable iff the 2.5 % quantile of Δ_base > 0, extension judged at 512, R with a
  95 % interval, G1_8 / G1_16, gate pass / fail / undetermined). Run validity is reported beside the gate, never in it:
  replay identical to R1, replay and full arm vs R1's log, V_0 repeat, per-sequence totals vs `Runner.evaluate`,
  grid pairing, clocks / backward passes / decay equal across arms, projected span residual, and the extension run's V_0
  equal to the primary's.

## 4. Smoke on the L4 (Dense42M, my own 101-step prefix)

Prefix: `src/physopt/configs/h07_p1/smoke_prefix.yaml` (R1's recipe, 101 steps, checkpoints at 20 and 101). Engine,
two ranks as the real run: `smoke_gate1.yaml` (early 20, 64-step basis window, 16-step second window, fork 101, arms
full / proj8 / proj16 / comp8 / fresh16, 24 branch steps, one evaluation at 24, sketches on the GPU). Outputs under
`/home/yu/workspace/llm-opt-runs/T-0044/smoke/` (`out-r16`). The retention numbers of this toy prefix mean nothing
and are not reported. Both runs below ran on an idle L4 (no other GPU process), one process, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
for the two-rank run, which reached exit 0 in 7 min 5 s, replay included.

**Measured, two ranks, idle L4**

| | value |
|---|---|
| replay, 81 steps, wall | 224.5 s = train step 0.334 s + sketch append r8 0.139 s + r16 0.224 s + FP64 window record 0.113 s + exact-window store 0.066 s (64 steps), per step; exact-window diagnostic 18 s once (both ranks); ~136 s checkpoint and basis I/O (8 GB of bases to NFS, fork checkpoint, compare) |
| sketch second projection pass | 80 of 81 appends, both ranks |
| sketch vs exact top-r (64-step window) | r8: max principal angle 2.56°, mean 0.58°; r16: max 1.16°, mean 0.18° |
| replayed fork state vs prefix checkpoint | bitwise identical (310 tensors); 81 / 81 steps equal in loss, lr, grad-norm; orthonormality error 1e-7 |
| branch step, median | full 0.46 s (observes both fixed bases: +0.12 s); proj8 0.53; proj16 0.56; comp8 0.53; fresh16 0.56 (forward + backward 0.31) |
| branch step, mean with the span checks (every 4th step) | full 0.46; proj8 0.62; proj16 0.66–0.99 (outlier steps); comp8 0.55; fresh16 0.66 |
| one full-dev evaluation (980 sequences, 1,003,520 tokens) | 6.5–6.9 s; V_0 repeat bitwise equal; totals equal `Runner.evaluate` (relative difference 8e-10, Runner-style sum bitwise equal) |
| arm fixed cost (restore, basis load, final checkpoint) | ~10 s; full arm 3 metered evaluations (20 s) + 1 `Runner.evaluate` check (~6.6 s) |
| replay peak CUDA | **19.24 GB allocated, 20.56 GB reserved** (train 6.9 + sketches 8.33 + fixed U 4.0); the card has 22.03 GiB = 23.65 GB |
| replay peak CPU | **15.3 GB RSS** (64 × D window columns 10.7 GB + the rest) |
| arm peak CUDA allocated | full 11.4 GB (observers U8+U16); proj8 9.4; proj16 11.2; comp8 10.4; fresh16 9.7 (the spread of ±1 GB is the previous arm's Runner being collected late, fixed below, not re-measured); reserved ≤ 11.8 GB after the first arm |
| projection work per step | rank 8 0.19 s, rank 16 0.22 s (Uᵀd and Uc) + span check ~0.1 s amortized |
| L4 use of the task | ledger 0.21 L4·h (prefix 91 s, rank-8 run 260 s, two-rank run 407 s, OOM'd replay 6 s) plus ~2 min unledgered (benchmark, aborted run): ≈ 0.24 L4·h |

An earlier rank-8 run on the same prefix (`smoke_gate1_r8.yaml`, ~12 GB) agrees: replay 121 s, train 0.34 s, sketch r8
0.14 s, peak 11.08 / 14.76 GB (without `expandable_segments`, the reserved slack was 3.7 GB, in the two-rank run with
it 1.3 GB). On the shared, contended card throughput was 2.7× lower (prefix 18.1k tokens/s against T-0034's 49.5k idle).
GPU launches: prefix, an OOM'd replay (the card was full), the benchmark, a CPU-sketch run killed after ~35 s when the card
freed up, the rank-8 run, the two-rank run: six, two over the "≤ 4 short trials" envelope if the OOM'd and killed ones count.

**Isolated operation benchmark** (`research/work/T-0044/bench_ops.py`, contended GPU, D/8 and D/4 rows, so upper bounds;
`smoke/bench_gpu.json`, `bench_cpu.json`): host sketches cost, at full D (D/4 × 4), 2.5 s per append at r8 and 3.3 s at
r16 on the loaded host (2 threads), coefficients plus apply 5 s at r16. This is the `sketch_device: cpu` fallback; it
was not run integrated.

**Cost of the execute run (from the measured steps; three forks, primary, 128 steps)**

| per fork | |
|---|---|
| replay | 321 × 0.876 s + 18 s + ~136 s ≈ 7.3 min |
| six arms (full, proj8, proj16, comp8, fresh8, fresh16) | steps 479 s (full 0.46, proj / fresh 0.62–0.75, comp 0.55 s per step), fixed 6 × 10 s, evaluations 3 per arm plus the full arm's 2 checks ≈ 130 s: ≈ 11 min |
| extension (full, proj8, proj16 to 512) | ≈ 18 min, only for a fork that is not identifiable at 128 |
| **primary, three forks** | **≈ 55 min = 0.92 L4·h; each extension adds 0.30 L4·h; disk ≈ 12 GB per fork** |

**Plan §2 budgeted about 0.3 L4·h (+ up to 0.2 for an extension), i.e. ≈ 0.5 L4·h for gate 1. The engine's measured
cost is about twice that for the primary runs (0.92 L4·h) and up to ≈ 1.8 L4·h if every fork needs the extension. The
scientist should re-budget (still inside the card's 4 GPU·h).** The excess comes from the sketches (0.36 s per step),
the recorded FP64 series (0.11 s), the exact-window store, ~2.3 min of I/O per fork and ~21 full-dev evaluations
per fork, none of which the plan's 50k tokens/s figure included.

**Memory the default configuration needs.** The default `sketch_device: auto` (sketches on the GPU) peaks at
20.56 GB reserved: it works when the L4 is the run's alone (about 3 GB of headroom) and with
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; any other process holding more than ~2.5 GiB can make it OOM. If
the card is shared, set `sketch_device: cpu` in the config: the GPU then needs about 11.4 GB (full arm) and the host
about 22 GB RSS, at ≈ 34 min per fork for the replay (computed from the host benchmark, not run integrated).

## 5. Found in the smoke and fixed

- `BranchArm.release()` did not drop `self.layout`, whose slots hold the arm's Parameters: every finished arm kept
  one copy of them alive (~0.5 GB on Dense42M; proj8 / comp8 / fresh8 peaked at 9.41 / 9.92 / 10.42 GB for identical
  code in the first rank-8 run). Fixed with a CPU regression test (live tensor bytes are equal at the start of every arm).
- The previous arm's Runner (parameters and optimizer state, ~0.67 GB) sits in reference cycles and was freed only when the
  garbage collector happened to run, which made arm peaks vary by ±1 GB in the two-rank run. `BranchArm.setup` now collects
  before it allocates; the CPU test runs the grid with the automatic collector disabled and fails without it
  (`tests/h07_p1/test_retention.py`). Neither fix is re-measured on the GPU (the card is queued for others).
- After the e2e test: the `full` arm's captured fractions are aggregated (`mean_captured_by_rank`), and the counters
  separate the intervention's matvecs from the diagnostics.
- After review RV-0049: `analyze` takes the configured horizons; a checkpoint whose `full` evaluations stop elsewhere,
  whose extension stops short, or whose `proj{r}` arm lacks the judged step is `incomplete` (listed with its problem,
  not in the gate), and `gate1.final` is false while a configured fork has no results or a checkpoint is incomplete
  or waits for its extension (a `fail` stays final: more checkpoints cannot undo a failing rank).

## 6. Limits to know

- The tap needs `lr_scale == 1.0`; single rank only; the arms assume FP32 parameters (R1: FP32 params, BF16 autocast).
- The realized displacement of a projected step is only in the span up to FP32 rounding of θ' (above).
- The fork grid saves a final checkpoint per arm (shared code); delete them after `analyze` if disk matters.
- `sketch_device: cpu` and `expandable_segments` off were not run integrated.
