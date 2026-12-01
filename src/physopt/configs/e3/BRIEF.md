# E-0014 · Miyabi M0/M2 acceptance

`arms.yaml` is the draft for the scientist to seal. The default `miyabi` profile requires a clean aarch64 GH200 PBS allocation and runs the listed arms at seed 0. Both local profiles produce separate development traces.

## Workload and acceptance

- The existing E-2 RunSpecs, model assembly, Runner, fixed-token source and optimizers supply the training path. E-3 checks the committed v1 manifest fingerprint and SHA-256 hashes of the four files used by `text.train` on each rank.
- `doctor` checks the running Torch/CUDA/NCCL and driver, actual GPU device memory, both upstream commits, and imports from the frozen environment. It runs a small device computation. W2 verifies the live NCCL group with a collective and matches the two observed hosts and boot IDs against the PBS allocation.
- The three W1 timing arms use the E-2 FP32-parameter/BF16-autocast settings, 1,024 positions per sequence and 16 sequences per update. CUDA is synchronized immediately before and after the single 100-step interval following 20 warmup steps. The trace records committed tokens, throughput and peak CUDA allocator bytes for that interval. Clocks, losses, gradients and final model and optimizer tensors must be finite.
- The paired arms use Dense42M AdamW and M67 hash EO Muon in FP32. Muon uses `highest` and assigns every matrix in transformer layer `i` to rank `i % W`. Each four-step arm uses four microbatches per global update, with four sequences per microbatch. W2 distributes those same microbatches across its two ranks. The two W1 controls are a fresh process with the original order and a fresh process with the four intact microbatches in reverse order.
- Pair traces record per-step global sample IDs, actual rank-local microbatches, loss, LR, clocks, parameter differences versus W1, and per-rank parameter, replicated optimizer, private matrix state, RNG and data cursor digests. Muon requires actual state on the appropriate layer owners and observed owner broadcast time. Ranks within W2 must agree bitwise on parameters and replicated optimizer state.

For each metric, the draft rule freezes `max(floor, 4 × largest W1 difference)` across the independent repeat and reverse trajectories. A limit above its ceiling invalidates calibration.

| Metric | Floor | Ceiling |
| --- | ---: | ---: |
| Absolute loss difference | 1e-6 | 1e-3 |
| Global parameter relative L2 | 1e-6 | 1e-4 |
| Maximum absolute parameter difference | 1e-6 | 1e-3 |

Freeze both certificates before starting the W2 arms. Each certificate binds the three W1 trace digests and the observed calibration differences. W2 verifies the certificate against the three completed traces before its first update, then checks the original W1 parameter snapshots against their recorded digests. A valid W2 result outside tolerance has `metrics.passed: false`. Missing, non-finite or inconsistent measurements prevent a completed result or a passing summary.

## PBS inputs after sealing

Use `rl compute steps --attempt` to stage the registered commit with its initialized pinned submodule. Set the PBS working directory to that snapshot and use the project's Miyabi-G group and queue. The wrapper uses modules `nvidia/25.9` and `nv-hpcx/25.9` and requests one MPI slot per host. The scripts follow the PBS launch pattern from bb-muon `ops/miyabi_ddp.pbs`.

From a site-approved aarch64 environment preparation context, create the shared env from the staged snapshot. This repository's lock directly selects Torch cu130.

```bash
module load nvidia/25.9 nv-hpcx/25.9
lock_id=$(git -C "$snapshot" rev-parse --short=12 HEAD:uv.lock)
UV_PROJECT_ENVIRONMENT="$workspace/envs/$lock_id-cu130" \
  uv sync --frozen --no-dev --no-install-project --project "$snapshot"
```

Set these per attempt.

| Variable | Value |
| --- | --- |
| `E3_WORKSPACE` | Miyabi workspace containing `envs/` |
| `PHYSOPT_DATA_ROOT` | Shared directory containing the staged `v1/text/train.*` files |
| `SR_ATTEMPT_ID`, `SR_SPEC_DIGEST`, `SR_COMMIT` | Attempt ID, spec digest and full source commit from the registration and staging steps |
| `E3_ARM`, `E3_SEED` | Arm name and seed from the registration |
| `E3_OUT` | Absolute attempt run directory from the staging steps |
| `E3_REFERENCE` | Absolute original W1 run directory for repeat, reverse, and W2 |
| `E3_CALIBRATION` | Absolute frozen certificate path for W2 |

Use `ops/miyabi_e3_w1.pbs` for doctor, timing and W1 arms. Use `ops/miyabi_e3_w2.pbs` for the two W2 arms. An attempt writes `manifest.json` for result import and `trace.json` for inspection. Reference W1 directories also hold full, step-indexed `parameters/*.pt` snapshots. Retain those directories on shared storage until W2 completes. Record actual PBS wall time and GPU-hours through Smooth Research.

For each successful attempt, make the corresponding directory available under its arm name in a common index directory, using symlinks on shared storage or copies of `manifest.json` and `trace.json` for offline analysis. Run freeze using the sealed source and locked environment. If freezing offline, transfer the two certificates to the shared index directory where W2 can read them alongside the three original W1 directories for each pair.

```bash
for pair in adamw muon; do
  python -m physopt.experiments.e3_miyabi freeze --root "$index" --pair "$pair"
done
# After both W2 jobs complete, include their attempt directories in the index.
python -m physopt.experiments.e3_miyabi summarize --root "$index" --out "$index/summary.json"
```

## Local validation

The done check runs the paired CPU contracts on pinned data using `torchrun` and gloo. With the L4 free, use `run-arm --profile l4-smoke` for one warmup and two measured steps on each timing arm. This profile uses 128 positions per sequence and eight sequences per step. It also supports a short W1 Muon pair reference. The driver CLI is available via `uv run --frozen python -m physopt.experiments.e3_miyabi --help`.
