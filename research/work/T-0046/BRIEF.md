# T-0046 · H06-P1 fork driver

From the repository root, pass the complete R4 checkpoint directory and a fresh output
directory. Run the control before the extra-update arm so the latter can use the observed
per-refresh derivative budget, including any early Lanczos breakdowns.

```bash
uv run --frozen python -m physopt.experiments.h06_p1 run \
  --config src/physopt/configs/h06_p1/ctrl.yaml --parent "$r4" --out "$runs/ctrl"

uv run --frozen python -m physopt.experiments.h06_p1 run \
  --config src/physopt/configs/h06_p1/extra.yaml --parent "$r4" --out "$runs/extra" \
  --match-control "$runs/ctrl"

uv run --frozen python -m physopt.experiments.h06_p1 summary \
  --target "$sealed_v_target" "$runs"/{slow,fast,ctrl,extra,rand}
```

The other arms use the same command as `ctrl` with their respective YAML. The summary
verifies the entire ordered sample stream across all five arms before reporting results.
Its excess-loss integral linearly interpolates dev scores against elapsed wall time
between evaluations. Time-to-target is the recorded elapsed wall time at the second
consecutive passing evaluation. A null value means no two evaluations passed in succession.

Use `--stop-at-step N` to checkpoint and pause without shortening the configured path.
Pass `--resume "$runs/ctrl/checkpoints/step-001344"` to resume from that point. Use a
fresh output directory if the donor already continued past the checkpoint or if branching
to another fast-width configuration. The checkpoint carries the cache, EMA, generator
and run history. The donor run directory retains the earlier block snapshots and the time
spent writing the checkpoint itself. The next step uses the same R4 cursor, main RNG,
optimizer and fork token clock as in an uninterrupted run.

`metrics.jsonl` records main training metrics and refresh costs. The full dev scores go
to `eval.jsonl`. The FP32 block snapshots in `blocks/` are all **pre-update**, including
step 1679, which captures the parameter state after the last non-zero control displacement.
The GGN splits the four probe sequences into two microbatches. Each Lanczos product
therefore reports two actual dual forwards, two JVPs and two VJPs. The gradient difference
uses one FP32 forward and reverse per main token, or four units per full R4 batch.
The extra-update comparison divides the paired control's total derivative, solver and
displacement time by time spent on extra updates. Repeated exposure is recorded by domain.

The default formal configurations use 3,051 real updates and full v1 dev evaluations.
The L4 smoke uses 48 real updates per arm and a refresh interval of 2, with the original
rank of 8 and full dev evaluations at both endpoints. The fast path therefore exercises
refreshes at steps 21, 23 and 25.

`research/work/T-0046/smoke.sh "$r4" "$new_smoke_dir" "$rl"` runs the five trials
on an available local L4 and retains the resolved configuration for each one. Set
`TMPDIR` and `TORCHINDUCTOR_CACHE_DIR` to the project's designated temporary area.
