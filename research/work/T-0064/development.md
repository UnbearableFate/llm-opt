# T-0064 · Development smoke and checks

Two single-worker CPU smokes ran all seven development families with Python 3.13.14 and NumPy 2.5.5. The code was run at `6b24a37c7550e5147cac4d918c5bde00c49b6034`. Each command had a 300 s wall timeout, single-threaded BLAS and OpenMP, and the task-specific temporary and compiler cache directories in [harness.md](harness.md).

| Dimension | Development seed | Wall, s | CPU user + system, s | Peak RSS, KiB |
| --- | --- | ---: | ---: | ---: |
| 16 | 640016 | 1.55 | 1.51 | 48672 |
| 128 | 640128 | 2.12 | 2.07 | 48552 |

The two jobs used 3.58 CPU seconds total. At the observed rate, 20 instances per family and dimension would take about 72 CPU seconds for these cells alone. Sealing, aggregate uncertainty calculations and changes to the design are outside that estimate. The unchanged task check ran 17 semantic tests under its 900 s timeout. The timed CLI invocation of the check on the smoke commit took 1.36 s wall and 2.39 s total CPU, including CLI overhead.

## Raw artifacts

| Dimension | JSON report | Raw arrays | Timing |
| --- | --- | --- | --- |
| 16 | `/home/yu/workspace/llm-opt-runs/T-0064/d16/report.json` | `/home/yu/workspace/llm-opt-runs/T-0064/d16/raw.npz` | `/home/yu/workspace/llm-opt-runs/T-0064/d16.time` |
| 128 | `/home/yu/workspace/llm-opt-runs/T-0064/d128/report.json` | `/home/yu/workspace/llm-opt-runs/T-0064/d128/raw.npz` | `/home/yu/workspace/llm-opt-runs/T-0064/d128.time` |

```text
31e3766c76a93ad67e0eb108d4276e67e45bfb17b9dec3a9a89325ea72901615  d16/report.json
2b0af5b5955b8a6248b5b7f0f9ffe29df016d6c00c4ebf9c28ddccc3a662ca5c  d16/raw.npz
8cf4b930d7bf018918ac503efd828a25260fe1f4a61861397b2310935f3a6b59  d128/report.json
a74d595524cdd9c146b1b08955eda8ae757d05ae331f05e5df58304cb067b076  d128/raw.npz
```

To replay, use the invocation in [harness.md](harness.md) with `smoke --dimension 16 --seed 640016` or `smoke --dimension 128 --seed 640128` and a new output directory.

## Observed development behavior

An independent readback of the 112 held-out waveforms and 672 model predictions recomputed paired differences, NRMSE and direction thresholds from the saved arrays. All scores were finite or explicit zero-response scores. The instantaneous affine comparator fit each memoryless waveform to NRMSE below 5e-8 and matched or improved on the primary kernel. The null fixture had exact zero response and no resolvable directions. Each balanced action in the no-benefit fixture had a transient greater than 0.1 in absolute loss change, terminal loss exactly 0.5, and zero oracle improvement over the matched baseline. The tests separately perturb the learning-rate budget, step count, gradient call count and draws and check rejection.

| Family | Kernel mean NRMSE, d16 | Kernel mean NRMSE, d128 | Direction correct/resolvable across both cells |
| --- | ---: | ---: | ---: |
| Slow | 0.157 | 0.137 | 16/16 |
| Multiscale | 0.050 | 0.018 | 16/16 |
| Inverse | 0.163 | 0.150 | 16/16 |
| Switch | 0.581 | 0.661 | 16/16 |
| Memoryless | 8.7e-8 | 7.0e-8 | 16/16 |
| Null | 0 | 0 | 0/0 |
| No benefit | 0.536 | 0.514 | 16/16 |

The three stationary positive families showed descriptive improvements over the strongest memoryless comparator at these development seeds. The switch fixture showed substantially higher prediction error. The inverse cells had realized oracle improvements of 2.69% and 3.10% for this menu. These observations use one development instance per family and dimension, with no fresh confirmation instances or inferential intervals.
