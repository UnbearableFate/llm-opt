# R1 per-sequence JVP timing

This preparation implements the kernel and a bounded timing pilot for DOC-0129@1. It reconstructs the locked Dense42M R1 checkpoints at steps 6104 and 12207 and reads 1,024-token FineWeb-Edu v2 train sequences from each checkpoint's saved stream cursor. The harness checks the checkpoint identity, model architecture, ordered parameter schema, alias map and every loaded model and buffer digest. It opens only the train split, verifies its manifest and stream fingerprints and reads only the selected sequence windows. The v2 token files are expected to have passed staging verification.

## Kernel contract

Use `SequenceJVP` and `SequenceBatch` from `physopt.experiments.n3_r1.jvp`. The constructor snapshots the eval model's parameters and buffers. `project_chunk(batch, rows, layout=layout)` accepts a `[direction, parameter]` tensor. `project(batch, chunks, layout=layout)` yields successive results from an ordered iterator of these matrices. A single caller should own the model for the measurement. Checkpoint loading creates no optimizer and restores no optimizer, RNG or training process state.

Each row flattens the unique parameters in the canonical `ModelAdapter` order, with each span flattened in row-major order. The layout is the ordered JSON list emitted as `layout.json`. It records names, shapes, dtypes and tied aliases. R1 has FP32 parameters and tangents. The span for `model.embed_tokens.weight` also supplies the tangent for `lm_head.weight`. A supplied matrix must match the layout exactly. The CLI takes `--direction-matrix` as a memory-mapped FP32 `.npy` matrix and `--direction-layout` as its layout. The generated input uses an independent seeded CPU normal row scaled by the inverse square root of the parameter count and is tagged `generated_timing_only`. Both inputs follow the same host staging, device transfer, JVP and result path.

Targets come shifted from the packed reader. The binary loss mask selects the valid targets for each sequence's mean NLL. The mask leaves decoder attention over the input tokens intact. Each sequence must have a valid target. The kernel batches sequences and uses `torch.func.jvp` for true parameter forward AD with reverse-mode graph construction disabled. The default serial mode recomputes the primal per direction. The opt-in `batch_directions=True` callable mode and `--direction-mode vmap` CLI mode batch multi-row chunks with `vmap(jvp)` to share the primal. Direction chunks bound staging memory in both modes. Each returned CPU block contains `[sequence, direction]` derivatives, sample IDs, masks and counts. Generated bases support throughput estimation only.

The JVP uses the PyTorch math SDPA backend. GPU precision is R1's FP32 parameters with BF16 autocast, FP32 cross-entropy and disabled TF32. Autocast caching is disabled in the JVP so each direction's casts carry its own tangent. The CPU fixture runs FP32 for the real checkpoints and compares tiny models against independently differentiated sequence NLLs. The actual checkpoint probes compare math SDPA logits and sequence NLL under a standalone forward and a dual forward with the ordinary SDPA model in eval mode. Arithmetic and attention dispatch can differ from the ordinary R1 training forward. On one real R1 CPU sequence, the independent review measured 0.46% and 6.9% relative derivative differences from BF16 autocast for two random-scale directions. Error depends on the direction and cancellation in the projected derivative. The timing result applies to its measured numerical policy. CUDA derivative error, CUDA batched-direction compatibility, fused attention forward AD and GH200 throughput remain unverified. [Validation details](validation.md)

## Local check

From the repository root, run `bash research/work/n3-r1/test_jvp.sh`. The wrapper uses one CPU worker and the locked local project environment, with tests and artifacts under `/home/yu/workspace/llm-opt-runs/tmp`. It compares both tiny JVP modes with independent per-sequence gradients. It exercises the real data and checkpoint path with one serial direction at step 6104 and a two-direction batch at step 12207. Override `T0073_PYTHON`, `T0073_R1_CHECKPOINTS` or `PHYSOPT_DATA_ROOT` if the same locked environment or assets are staged elsewhere.

## Command for the separately sealed Miyabi pilot

Use the committed source in the job's detached snapshot. The example assumes an accepted one-GPU PBS pilot, verified staged assets and an existing output parent supplied by the sealed job spec. Set `PILOT_OUT`, `SR_COMMIT`, `PILOT_STEP` (6104 or 12207) and `PILOT_DIRECTION_MODE` (`serial` or `vmap`) from the job spec. Each selected checkpoint and mode has its own invocation and output, so a CUDA batching failure leaves the other invocations available. The staging locations match the project's existing Miyabi conventions. This preparation used local CPU and L4 only.

```bash
set -euo pipefail
test "$(git rev-parse HEAD)" = "${SR_COMMIT:?}"
workspace=/work/xg24i002/x10041/llm-opt
r1="$workspace/runs/p1-shared/R1/20261202T035859-p1-prefix-r1-18a50f4a-3834"
module load nvidia/25.9 nv-hpcx/25.9
SR_ENVIRONMENT="$(git rev-parse --short=12 HEAD:uv.lock)-cu130"
python_bin="$workspace/envs/$SR_ENVIRONMENT/bin/python"
export SR_COMMIT SR_ENVIRONMENT
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PHYSOPT_DATA_ROOT="$workspace/data/59c327ffc4cf"
step="${PILOT_STEP:?}"
mode="${PILOT_DIRECTION_MODE:?}"
out="${PILOT_OUT:?}/step-$step-$mode"
export TMPDIR="$out-tmp" TORCHINDUCTOR_CACHE_DIR="$out-tmp/inductor"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
trap 'rm -rf -- "$TMPDIR"' EXIT
checkpoint=$(printf '%s/checkpoints/step-%06d' "$r1" "$step")
"$python_bin" -B -m physopt.experiments.n3_r1 \
    --checkpoint "$checkpoint" --step "$step" --device cuda \
    --grid pilot --direction-mode "$mode" --sequences 24 --directions 2 --direction-seed 7301 \
    --output "$out"
```

The predeclared grid is `(1,1), (2,1), (4,2), (8,2)` for sequence and direction block sizes. The `vmap` mode tests batched directions in the last two cells. In serial mode the second axis controls direction staging only. These cells change both block sizes together, so their speed difference combines the two effects. The pilot times 24 measured sequences and two generated directions per cell. Each cell starts with one warmup tile. Measured windows use distinct samples within the prefix and the same prefix across directions and cells. The one-sequence SDPA check and warmup windows use disjoint positions from the measured prefix. Each measurement tile includes sample materialization, staging and validation, synchronized dual execution, CPU return, output write and digest. Direction generation or file reading is timed once per direction block and reported separately. Per-cell throughput uses measured tile wall time and a second rate uses synchronized dual time. The report's full wall time additionally includes setup, the standalone/dual SDPA comparison, warmups and logging. The single standalone logits check gives an unwarmed primal timing. Peak allocated and reserved VRAM are PyTorch allocator measurements.

The approved workload requires 6,442,450,944 directional input tokens. Its four-hour absolute break-even is 447,393 directional tokens/s before history replay, feature construction, regression, startup and transfers. Compare separately sealed pilot measurements with that requirement. The pilot prefix gives no PCA, R², or loss-headroom result. H-0047 stays closed.

## Artifacts

- `report.json` (schema 1) contains resolved configuration, environment, checkpoint and data fingerprints, standalone and dual numerical differences to ordinary SDPA, setup and total wall and process CPU times, allocator peaks, per-cell counts and timing, and any terminal error with the active stage. The planning figures are labeled separately.
- `layout.json` gives the ordered parameter schema used to validate tangents.
- `tiles.jsonl` records each completed warmup or measurement tile, its sequence-window and direction bounds, exact padded and effective token counts, synchronized timings and the BLAKE2b-128 digest of its NPZ. Bounds are zero-based and half-open. The final report digest hashes these binary tile digests in journal order.
- Each tile's `.npz` contains `sample_ids[S]`, `loss_mask[S,L]`, `effective_tokens[S]`, `mean_nll[S]`, `derivatives[S,D]` and `direction_indices[D]`. Completed tiles are recorded as they finish. An exception preserves the journal and writes a failed report. After an abrupt kill the journal is the source for completed work and the summary may still say `running`.
