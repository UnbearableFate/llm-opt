# T-0044 · H07-P1 gate-1 engine: entry points, outputs, measured costs

Mandate DOC-0072 (`research/work/T-0041/prep1-gate1-engine.md`, plan.md §2). Code: `src/physopt/experiments/h07_p1/`,
config `src/physopt/configs/h07_p1/gate1.yaml`, tests `tests/h07_p1/` (54 tests, ~35 s on CPU). Shared code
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

Prefix: `src/physopt/configs/h07_p1/smoke_prefix.yaml` (R1's recipe, 101 steps, checkpoints at 20 and 101). Engine:
`smoke_gate1_r8.yaml` (early 20, 64-step basis window, 16-step second window, fork 101, arms full / proj8 / comp8 /
fresh8, 24 branch steps, one evaluation at 24). Outputs under `/home/yu/workspace/llm-opt-runs/T-0044/smoke/`.
The retention numbers of this toy prefix mean nothing and are not reported.

**What was measured and what was not.** The L4 is shared. Two launches were made while other jobs held 10–14 GB of it:
the first replay died with CUDA OOM in its first step, and the isolated benchmark below ran at a reduced D. The
rank-8 integrated run (below) ran when the card was idle (0–3 % other utilization). **Rank 16 was never run
integrated** (the card had at most 19 GB free when I could use it, and the coordinator has since queued the L4 for
T-0046): `proj16`, the two-rank replay and the two-rank memory are computed from measured parts, marked *computed*.
GPU launches: prefix, the OOM'd replay, the benchmark, a CPU-sketch run I killed after ~35 s when the card freed up,
and the rank-8 integrated run: five, one over the "≤ 4 short trials" envelope if the OOM'd and killed ones count.

| Measured, idle L4, rank 8, sketch on the GPU | value |
|---|---|
| replay, 81 steps, wall | 121 s: train step 0.34 s, sketch append 0.14 s, FP64 window record 0.058 s, exact-window store 0.10 s (64 steps), exact-window diagnostic 26 s once, ~45 s checkpoint / basis I/O |
| sketch second projection pass | 80 of 81 appends |
| sketch vs exact top-8 | max principal angle 2.56°, mean 0.58°, singular values within 0.1 % |
| replayed fork state vs prefix checkpoint | bitwise identical (310 tensors); 81 / 81 steps equal in loss, lr, grad-norm |
| branch step, median | full 0.38 s; proj8 0.53 s; comp8 0.54 s; fresh8 0.55 s (training step 0.31 s forward+backward) |
| projection work per step (rank 8) | 0.19 s (Uᵀd and Uc) + ~0.10 s amortized span checks |
| one full-dev evaluation (980 sequences) | 6.6 s |
| arm fixed cost (restore, basis load, final checkpoint) | ~11 s per arm; full arm: 3 metered evaluations (19.7 s) + 1 `Runner.evaluate` check (~6.6 s) |
| replay peak CUDA | 11.08 GB allocated (train 6.9 + sketch 2.83 + U8 1.33), 14.76 GB reserved |
| replay peak CPU | 13.9 GB RSS (64 × D window columns 10.7 GB + 3.2 GB) |
| arm peak CUDA allocated | full 8.74 GB; proj / comp / fresh 8.9 GB (the measured 9.41 / 9.92 / 10.42 GB included a leak, below) |
| L4 use of the smoke | ledger 0.10 L4·h (prefix 91 s, replay 121 s, arms 139 s, the OOM'd replay 6 s) plus ~2 min unledgered (benchmark, aborted run) |

Throughput on the contended card was 2.7× lower (prefix 18.1k tokens/s against T-0034's 49.5k idle).

**Isolated operation benchmark** (`research/work/T-0044/bench_ops.py`, D/8 and D/4 rows, contended GPU, so upper
bounds; results in `smoke/bench_gpu.json`, `bench_cpu.json`): doubling the rows costs 1.7–2.7× (contention noise),
so the figures below are D/4 values × 4. At full D, contended GPU: sketch append 0.29 s (r8) / 0.42 s (r16) with
random columns (real displacements need the second pass 80 / 81 times, the benchmark's columns 6–8 / 20: the
measured r8 append of 0.14 s on the idle card is the better number), projection coefficients 0.06 / 0.12 s, apply
0.26 / 0.27 s, span check 0.33 / 0.42 s. On the host (loaded, 2 threads) an append
costs 2.5 s (r8) / 3.3 s (r16), coefficients plus apply 5 s at r16.

**Sizing the execute run (computed from the above; check against a first two-rank fork).**

| | per fork |
|---|---|
| replay, GPU sketches | 321 steps × (0.34 + 0.14 + ~0.25 for r16 + ~0.1 record + 0.1 store) ≈ 5 min, + 26 s diagnostic × 2 ranks + ~1.5 min I/O ≈ 7–8 min |
| replay, `sketch_device: cpu` | ≈ 321 × (0.5 + 2.5 + 3.3) ≈ 34 min |
| primary arms, 128 steps | full 0.38 s/step; proj8 0.53 typical, 0.61 mean with the span checks; proj16 ~0.6 typical, ~0.7 mean (computed: coefficient time doubles with r, apply does not); comp8 and fresh like proj; plus ~11 s fixed and 3 × 6.6 s evaluation per arm: ≈ 11 min for six arms |
| extension, 512 steps (full, proj8, proj16) | ≈ 17 min |
| **three forks, primary** | **≈ 1 h on the L4 (take 1.3 L4·h with margin); ≈ 12 GB disk each** |

| Peak memory, two ranks (computed) | |
|---|---|
| replay, GPU sketches | 19.2 GB allocated (train 6.9 + sketches 8.33 + fixed U 4.0); the rank-8 run reserved 3.7 GB above allocated, so 21–23 GB reserved on a 22 GiB card: needs the whole L4, with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| replay, `sketch_device: cpu` | ~11 GB on the GPU, +8.3 GB host RSS (~22 GB total) |
| full arm (observes U8 and U16) | ~11.4 GB; proj16 ~10.3 GB; comp / fresh16 similar |

**First action for the execute task:** run `smoke_gate1.yaml` (both ranks, GPU sketches, ~7 min) on an idle L4. It
turns the computed rows into measured ones, and decides `sketch_device`.

## 5. Found in the smoke and fixed

`BranchArm.release()` did not drop `self.layout`, whose slots hold the arm's Parameters: every finished arm kept one
copy of its parameters (and the attached state) alive, ~0.5 GB per arm on Dense42M (proj8 / comp8 / fresh8 peaked at
9.41 / 9.92 / 10.42 GB for identical code). Fixed, with a CPU regression test
(`tests/h07_p1/test_retention.py`: live tensor bytes are equal at the start of every arm). Not re-measured on the GPU.
Also fixed after the e2e test: the `full` arm's captured fractions were not aggregated (`mean_captured_by_rank`), and
counters now separate the intervention's matvecs from diagnostics.

## 6. Limits to know

- The tap needs `lr_scale == 1.0`; single rank only; the arms assume FP32 parameters (R1: FP32 params, BF16 autocast).
- The realized displacement of a projected step is only in the span up to FP32 rounding of θ' (above).
- The fork grid saves a final checkpoint per arm (shared code); delete them after `analyze` if disk matters.
- The sketch sits on the GPU by default (`sketch_device: auto`); `cpu` is the fallback with the cost above.
