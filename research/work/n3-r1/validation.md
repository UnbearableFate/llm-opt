# T-0073 compatibility checks

The local setup used Python 3.13.14, PyTorch 2.12.1+cu130, Transformers 5.24.1 and one CPU worker. The real probes used the locked R1 model and v2 `text.train` cursor, 1,024-token sequences, the math SDPA backend, and generated FP32 directions (seed 7301). The done check and L4 smoke reserved disjoint sample IDs for the SDPA comparison, warmup and measurement. Parameters were FP32 with autocast disabled in the CPU done check and BF16 autocast on CUDA. Model, optimizer and dataset artifacts were read-only inputs.

## CPU

The initial wrapper passed all four contracts in 4.19 s of pytest wall time and passed both serial `1 × 1` real checkpoint probes. The contracts cover patching the tied parameter once, every sequence and direction against independent reverse-mode gradients, a zero direction, masked loss, output order, weight and gradient isolation, external matrix input and short-edge work counts. That wrapper took 57.27 s wall time and 54.97 CPU-seconds.

| R1 step | CLI wall time after imports | CPU time after imports | Measured tile wall | Dual JVP compute | Effective directional tokens | Max dual logits difference vs. ordinary SDPA | Max dual NLL difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6104 | 21.81 s | 21.77 s | 5.769 s | 5.561 s | 1,024 | 1.53e-5 | 0 |
| 12207 | 22.55 s | 22.50 s | 5.902 s | 5.684 s | 1,024 | 1.62e-5 | 0 |

Standalone math SDPA produced the same max logits and NLL differences as the dual primal, and took 1.44 s and 1.46 s for logits at the two steps. The successful bring-up probes used 3.81 CPU-seconds for tiny FP32 and BF16 forward AD and 25.37 CPU-seconds for step 6104 in FP32. The first tiny oracle test used 4.09 CPU-seconds and found a maximum derivative discrepancy of 2.38e-7. The original comparison used a float64-level bound. Llama RMSNorm computes in FP32 even in the float64 fixture, so the passing tolerance accounts for that internal precision.

## Direction batching and BF16 precision

RV-0092's independent CPU check used one real sequence at step 6104. The two FP32 serial JVPs agreed with reverse-mode gradient dots to relative errors of 3.8e-4 and 1.0e-4. The same directions under BF16 autocast differed from FP32 forward AD by 0.46% and 6.9%. The probe details are in DOC-0130@1.

A follow-up one-worker CPU probe used one real sequence at step 12207 (sample ID 4398046513332) and two generated directions with the same seed policy. The FP32 `vmap(jvp)` and serial results were elementwise equal on this probe. The observed dual compute times were 9.80 s batched and 10.99 s serial. Batched BF16 autocast changed the two derivatives by 6.49% and 0.40% relative to FP32 and took 6.63 s in dual execution. The process used 36.32 s wall time and 33.74 CPU-seconds. A global derivative bound and CUDA rate require separate measurements.

The updated wrapper passed in 65.91 s wall time and 63.66 CPU-seconds. The four contracts passed in 3.49 s and now compare both modes to independent gradients. The real step-6104 serial tile took 5.980 s wall time, including 5.753 s in the JVP, for 1,024 directional tokens. The real step-12207 batched tile took 9.634 s wall time, including 9.244 s in the JVP, for 2,048 directional tokens. The initial batching test failed on a tiny three-sequence block after 7.78 s wall time and 4.15 CPU-seconds. The vmap output now puts the direction dimension first inside vmap and transposes after the transform.

## Single L4 smoke

One NVIDIA L4 (compute capability 8.9, driver 580.178.04) ran step 6104 from commit `205cace02ea3c38c6f46b9a753f8ceab07c223bc`. The resolved CLI arguments were `--step 6104 --device cuda --grid first --sequences 2 --directions 1 --direction-seed 7301`. The process completed in 7.74 s wall time and 5.79 CPU-seconds. Charging the entire process wall time bounds the smoke at 0.00215 L4-hours. The harness wall was 3.34 s after imports, including 1.37 s setup and 1.52 s standalone/dual reference evaluation.

After one warmup tile, two fresh sequences yielded 2,048 effective directional tokens with finite derivatives. They took 0.1666 s total (0.1320 s in synchronized dual execution), or 12,293 directional tokens/s over those two tiles. Peak allocated/reserved VRAM was 1.49/1.94 GB. The output digest was `cc22d9c513cca20956854d99fe67e8c3`. These measurements characterize the compatibility smoke only.

| Comparison with ordinary R1 SDPA | Max absolute logit difference | RMS logit difference | Absolute sequence NLL difference |
| --- | ---: | ---: | ---: |
| Standalone math SDPA | 0.125 | 0.01929 | 3.86e-4 |
| Dual primal with math SDPA | 0.125 | 0.02081 | 1.48e-4 |

The L4 primal comparison used one real sequence. The CPU probes above describe the observed derivative sensitivity to BF16 autocast. CUDA derivative error, CUDA direction batching, real sequence blocks larger than one, and GH200 compatibility and throughput remain unverified. GH200 usage was zero. The pilot command and artifact contract are in [README.md](README.md).
