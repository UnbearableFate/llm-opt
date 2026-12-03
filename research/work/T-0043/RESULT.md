# T-0043 · R1 shared prefix: result

R1 (Dense42M, AdamW, seed s0, 200M tokens, single L4) ran once at the sealed commit and passed every check in the manifest
(`r1_arms.yaml`). The three replay-bitwise checks (RV-0044 F1) also passed: each early checkpoint replayed to its fork gives a
checkpoint identical to R1's.

## Data is v2, not v1

The sealed brief DOC-0071@1 says R1 uses data v1 and about 60 MB of train data. That text is superseded by user decision
RQ-0004 option A (T-0049, merged at f88df8f); `r1.yaml` points to `src/physopt/configs/data/v2.json` (RV-0054 note 1).

- v2 manifest fingerprint: `59c327ffc4cf` (full `59c327ffc4cf89970eb88f185a3593469d7af4c53103d20d3f1de41c18917c72`, `build_info.fingerprint`
  in v2.json). `physopt data verify` on `/home/yu/workspace/llm-opt-data/v2`: 39 files OK, run before launch.
- `text.train`: 500,001,792 tokens = 488,283 sequences of 1,024. R1 reads 12,207 steps x 16 = **195,312 sequences, one pass**
  (about 40 % of the split). The run's `domain_exposure` reports `repeated_tokens = 0`.
- The `data.fingerprint` in the run's `manifest.json` (`07039ebf0280b46ba94e0a9ebb7bc7c7`) is the runtime stream's own fingerprint
  (a hash of dataset fingerprint, split, domain id, sequence length, batch size and seed). It is not the v2 manifest fingerprint.
- `num_sequences: 4096` in the expanded RunSpec is the synthetic source's default. The `fixed_tokens` kind reads the manifest
  (`driver._fixed_tokens_source`), so it has no effect here.
- H06's R4 stays on v1 (`base.yaml` unchanged). RV-0054 note 2: `test_prefix` asserts `r4.data.manifest == v1`, which is opposite
  to the RQ-0004 answer for R4. That is outside R1 and I did not change it (protected files).

## Where and what

| item | value |
| --- | --- |
| task / attempt / result | T-0043 / ATT-0369-1 (RUN-0369) / RES-0355 |
| code commit (run registered and run at) | `04b620e6ecb2ebb2a87f9680701c1456d8447fe3`, `dirty: False` (the run manifest and the three replay manifests all say so) |
| run directory | `/home/yu/workspace/llm-opt-runs/p1-shared/R1/20261202T035859-p1-prefix-r1-18a50f4a-3834` |
| RunSpec digest | `18a50f4a49818f28244ca0a6c9105d6f` |
| command | the manifest's `r1` arm: `physopt run --config src/physopt/configs/p1_prefix/r1.yaml --set protocol.log_every=1 --set runtime.track_update_norm=true`, run through `scripts/run_r1.sh` |
| started / ended (UTC) | 2026-12-02T03:58:59Z / 2026-12-02T05:09:33Z |
| driver exit code | 0 |

Not committed (about 3.5 GB). The checkpoints stay until H-0039 (H07-P1) and H-0031 have final verdicts.

## Checks

| check (r1_arms.yaml) | expected | observed | ok |
| --- | --- | --- | --- |
| exit_reason | steps_reached | steps_reached | yes |
| final_successful_steps | 12207 | 12207 | yes |
| final_committed_main_tokens | 199,999,488 | 199,999,488 (consumed 199,999,488) | yes |
| checkpoints | 2731, 3052, 5783, 6104, 8834, 9155, 12207 | all 7 present | yes |
| nonfinite_steps | 0 | 0 (12,207 metric lines, steps 1..12207 contiguous, all `accepted`, reason `ok`, loss, lr, grad norm and update norm finite; rejected 0) | yes |
| replay_bitwise 2731 -> 3052 | identical | `compare-states --require-equal` exit 0 | yes |
| replay_bitwise 5783 -> 6104 | identical | exit 0 | yes |
| replay_bitwise 8834 -> 9155 | identical | exit 0 | yes |
| replay per-step loss / grad / update norms equal R1's | equal | equal over 321 steps in each replay (loss, lr, grad_norm, update_norm, clip_coef; 0 differing, 0 missing) | yes |

Trajectory: loss 10.4549 (step 1) to 3.5371 (step 12207); final lr 3.0000e-05 (10 % of the 3e-4 peak); final grad norm 0.8708; clipped steps
690 / 12,207.

## Replay checks

Each replay used `--resume <R1>/checkpoints/step-<early> --stop-after-steps <fork>` with the same two `--set` flags, on the same L4,
right after R1. Reports are in `replay-check/` (full copies stay in
`/home/yu/workspace/llm-opt-runs/p1-shared/R1-replay-check`, kept with their compare reports).

| pair | replay run | steps | wall | tensors compared | differing | max abs / rel | data cursor, RNG, optimizer private, clock, schedule |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 2731 -> 3052 | `20261202T051007-p1-prefix-r1-18a50f4a-4fa4` | 321 | 120.5 s | 310 | 0 | 0 / 0 | all equal |
| 5783 -> 6104 | `20261202T051219-p1-prefix-r1-18a50f4a-b580` | 321 | 119.2 s | 310 | 0 | 0 / 0 | all equal |
| 8834 -> 9155 | `20261202T051429-p1-prefix-r1-18a50f4a-5b67` | 321 | 119.4 s | 310 | 0 | 0 / 0 | all equal |

`compare-states` also reports equal dtypes and no tensor present in only one checkpoint. The replays carry the checkpoint's own RunSpec
digest (`18a50f4a49818f28244ca0a6c9105d6f`).

## Checkpoints (`checkpoints/step-NNNNNN`, each with `dcp/__0_0.distcp` 500,764,326 B, `dcp/.metadata`, `rank-0000/state.pt`, `manifest.json`)

Digests are `rl digest` (blake2b) of the whole directory.

| step | committed tokens | role | digest |
| ---: | ---: | --- | --- |
| 2731 | 44,744,704 | early replay start, 50M | `blake2b:ba4a14ee9b580239a145f42fb97c65036cee83e9df24c64033dda533e78a435a` |
| 3052 | 50,003,968 | 50M fork | `blake2b:b077c9fb8ae2fc1c6fb6edd90ef0997c5257069b54ba524c095654aa7465b3ba` |
| 5783 | 94,748,672 | early replay start, 100M | `blake2b:eb107f7a094d9cbbdd6426874ef33a8afd10b470ca8522368e40a2fc107b6382` |
| 6104 | 100,007,936 | 100M fork | `blake2b:27bf3a393e190bb80d281a6d2b51f9b83601be9f6cf80754ee215e2175a7c0be` |
| 8834 | 144,736,256 | early replay start, 150M | `blake2b:0b4e0a38d18f7708e740ed6c82a9e8997176ab58f732841203e877f9eef91218` |
| 9155 | 149,995,520 | 150M fork | `blake2b:91046922fb9f6e7917f709828bc40220af5395a3ccecc770b113813d0ddc8b45` |
| 12207 | 199,999,488 | final | `blake2b:26516636a6e88d3d91fa18d4f589760fb750acd37a7c9fb6e363897ced24c137` |

(7 x 500,764,326 B = 3.51 GB of model and optimizer data, as the brief estimated.)

## Cost

- Ledger: wall 4,235.26 s = 1.1765 L4-hours, 1 card, exclusive (card idle at launch, 0 MiB used; no other GPU process listed). Recorded as U-0030.
  The three replays added about 359 s (3 x about 2 min), not counted there.
- Average throughput 47,224 tokens/s over the whole run (the brief's short test saw 49.5k to 49.9k). Time by segment: forward/backward 3,815.5 s,
  optimizer 305.1 s, clip 37.4 s, data 17.5 s.
- Peak CUDA memory: max allocated 6,410,128,384 B, max reserved 7,191,134,208 B; CPU peak RSS 3,468,300,288 B.
- I checked the card was free before launch but did not log neighbours during the run. The 47.2k vs 49.5k tokens/s difference is
  small and I have no evidence of contention, but I cannot rule it out.

## Platform to match for replays (RV-0044 F2)

From the run's `manifest.json` (`provenance.env`) and determinism block:

| item | value |
| --- | --- |
| host | `fern02`, x86_64, 32 logical CPUs |
| GPU | NVIDIA L4 (compute capability 8.9), driver 580.178.04 |
| CUDA / cuDNN (torch build) | 13.0 / 92000, NCCL 2.29.7 |
| torch | 2.12.1+cu130 |
| Python | 3.13.14 |
| transformers / datasets / tokenizers | 5.24.1 / 5.2.0 / 0.23.3 |
| emerging_optimizers | 0.5.0 at `78d0548380adb01fcb62455dff0586c5b7a4a32e` (vendor head `7c5c66a7bbb36efcd8f036b931fc2018c8cc1f7d`) |
| uv.lock | last changed at `f3adb7c` (`uv run --frozen`); unchanged between f3adb7c and the run commit `04b620e` |
| `CUBLAS_WORKSPACE_CONFIG` | `:4096:8` |
| `OMP_NUM_THREADS` | 2 |
| determinism | `deterministic_algorithms` true, `cudnn_deterministic` true, `allow_tf32` false, `float32_matmul_precision` highest |
| precision | FP32 parameters, BF16 autocast |
| microbatch layout | `microbatch_size` 8 sequences, accumulation 2 (8 x 2 = 16 sequences x 1,024 tokens per step); single GPU, world size 1 |

Every CLI replay or resume must pass the same two flags, `--set protocol.log_every=1 --set runtime.track_update_norm=true` (RV-0044 F4).
They are stored in each checkpoint's RunSpec (`runtime.track_update_norm: true`, `protocol.log_every: 1`), so `load_checkpoint(expected_runspec_digest)`
refuses `r1.yaml` without them. Replays take the RunSpec from the checkpoint manifest (T-0034 BRIEF). The flags only add logging: the
24-step trial ATT-0349-1 gave identical checkpoints with and without them.

## Process notes

- One evidence attempt (ATT-0369-1), no deviation, no override of the manifest's configuration, no retry.
- The wrapper (`scripts/run_r1.sh`) recorded `running` and the end through `rl run record`. `rl` warned that the bare PID I gave as
  `--exec-id` is not unique across hosts or boots; the record was applied anyway.
- The replays are checks, not registered runs; they ran on the same commit (`dirty: False`) and wrote only under the R1-replay-check directory.
- Scripts and the result manifest imported as RES-0355 are in `scripts/`.
