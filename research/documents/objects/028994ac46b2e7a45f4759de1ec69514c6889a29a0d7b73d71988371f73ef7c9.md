# E-0030 · R1 JVP throughput on one GH200

The measured implementation exceeds the remaining R1 budget. The fastest observed cells project **7.412 GH200·h for measured tiles** and **7.078 GH200·h for JVP computation alone**, with **3.961 GH200·h remaining**. At the observed rates, the pilot leaves the original R1 loss-related gate unevaluated.

## Run and accounting

The sealed `gh200_pilot` arm ran once with seed `7301`, split `text.train`, and zero training tokens. Miyabi `debug-g` job `4367452.opbs` requested one GH200 for seven minutes and finished with exit 0. PBS recorded **141 s** of occupancy, charged once to the four-hour N3-P0 R1 pool as `U-0056` (0.039167 GH200·h). The eight invocation wall times sum to 138.24 s. The earlier L4 compatibility trial was outside this pool.

The run used commit `2fee23d63ff18643b213d83c75a8a7323153f40b`, environment `0c24bf4b58d2-cu130`, PyTorch `2.12.1+cu130`, and NVIDIA driver `615.71.09` on `mg0022`. The checkpoint state digests were `9420ed57e98ced77e48be01f195abf39` at step 6104 and `38225e1de9442df3e590234766b73b85` at step 12207. Each invocation verified the checkpoint's metadata and model and buffer tensor digests before timing.

## Complete-cell rates

All eight invocations and all 20 cells completed. Each cell measured 24 distinct 1,024-token training sequences with its designated two, four, or eight generated directions. The audit verified exact tile coverage, finite NLLs and derivatives, the sample and direction layout, and individual tile digests. The 362 journal entries include 20 warmups. The measured work totaled 1,376,256 directional tokens. There were no OOMs or scheduler cutoffs. Local analysis reproduced the PBS summary byte for byte.

Rates are in thousands of directional tokens per second. Tile time includes reading, staging, JVP computation, transfer back, and output write and digest. It excludes setup, warmup, reference work, and direction generation. The JVP column uses only the synchronized JVP interval. The block sizes are sequences × directions.

| Mode | Block | Step 6104 tile | Step 6104 JVP | Step 12207 tile | Step 12207 JVP | Peak allocated / reserved GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Serial | 1 × 1 | 15.07 | 15.85 | 15.19 | 15.97 | 1.39 / 2.46 |
| Serial | 2 × 1 | 28.48 | 29.70 | 30.13 | 31.51 | 2.12 / 3.19 |
| Serial | 4 × 2 | 59.78 | 61.48 | 61.36 | 63.15 | 3.74 / 5.63 |
| Serial | 8 × 2 | 111.41 | 114.38 | 113.38 | 116.51 | 6.67 / 10.52 |
| vmap | 1 × 1 | 15.86 | 16.61 | 14.77 | 15.42 | 1.39 / 2.70 |
| vmap | 2 × 1 | 30.84 | 32.35 | 28.73 | 30.03 | 2.12 / 3.19 |
| vmap | 4 × 2 | 101.45 | 106.64 | 95.51 | 99.98 | 4.99 / 8.08 |
| vmap | 8 × 2 | 162.73 | 169.33 | 162.46 | 169.40 | 9.14 / 15.42 |
| vmap | 4 × 4 | 182.88 | 195.40 | 178.64 | 190.71 | 7.93 / 11.29 |
| vmap | 8 × 8 | **237.81** | **252.59** | **245.19** | **253.08** | 25.29 / 41.57 |

The projection uses 3,221,225,472 directional tokens per checkpoint (`96 × 32,768 × 1,024`). For each timing basis, it divides each checkpoint's work by that checkpoint's fastest measured rate and adds the two times. The fastest cell at both checkpoints was the 8 × 8 vmap block, with three measured tiles per checkpoint. At 3.961 hours, the two-checkpoint workload would require an effective rate of about 451,816 directional tokens/s. The projected JVP time alone is 1.79× the remaining budget, before historical replay, causal-basis construction, feature extraction, or cross-fit analysis. The projection assumes the pilot's best rates carry over to production. It leaves the performance of other implementations or tile shapes open.

## FP32 comparison

Each narrow invocation compared BF16-autocast JVPs to serial FP32 forward AD using math SDPA and disabling TF32 for the reference. Serial and vmap agreed exactly on the two timed-policy values within each checkpoint. The input was the same first training sequence in both modes at each checkpoint (`4398046996925` at step 6104 and `4398046513332` at step 12207).

| Step | Direction | Signed FP32 derivative | Signed BF16-autocast derivative | Absolute error | Relative error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6104 | 0 | +2.1712366e-4 | +2.1319727e-4 | 3.9264e-6 | 1.8084% |
| 6104 | 1 | +4.1225972e-4 | +4.0992338e-4 | 2.3363e-6 | 0.5667% |
| 12207 | 0 | +3.8247433e-4 | +3.5802647e-4 | 2.4448e-5 | 6.3920% |
| 12207 | 1 | +6.4030365e-4 | +6.3890242e-4 | 1.4012e-6 | 0.2188% |

Relative L2 error was 0.9806% at step 6104 and 3.2833% at step 12207. The comparison covers two generated coordinates on one sequence per checkpoint. The four- and eight-direction shapes had no FP32 reference. Relative error is sensitive to small reference values.

The ordinary BF16 SDPA comparison gave the following single-sequence primal differences across all invocations at each step.

| Step | Math path | Maximum absolute logit difference | RMS logit difference | Absolute sequence NLL difference |
| --- | --- | ---: | ---: | ---: |
| 6104 | Standalone | 0.125 | 0.01878 | 2.680e-4 |
| 6104 | Dual | 0.15625 | 0.02026 | 4.439e-4 |
| 12207 | Standalone | 0.125 | 0.02244 | 2.551e-4 |
| 12207 | Dual | 0.1875 | 0.02325 | 1.107e-3 |

## Records and raw outputs

`RUN-0438`, `ATT-0438-1`, and `RES-0401` contain the run identity, resolved settings, audit, and accounting. The result manifest addresses the verified local archive at `/home/yu/workspace/llm-opt/research/artifacts/ATT-0438-1/gh200-4367452.opbs.tar.gz` and its Miyabi copy at `/work/xg24i002/x10041/llm-opt/runs/adc92785db89/ATT-0438-1/gh200-4367452.opbs.tar.gz`. Both have SHA-256 `0c8fe2fef707ce77abdda685ac00f7381649d8d32716cf93a415ccaa716b0122`. The archive preserves all invocation reports, statuses, tile journals and arrays, process logs, and the PBS-side summary. These measurements supply throughput and limited numerical comparisons. R² and the loss benefit in nats require the original causal direction groups and full sequence sets.
