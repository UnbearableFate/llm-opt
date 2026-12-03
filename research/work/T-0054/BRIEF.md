# T-0054 · H07-P1 gate 1 on Miyabi-G

## Staged inputs

SHA-256 matched between the local sources and Miyabi for all 30 files. The paths below are relative to their Miyabi destinations.

**R1** — `/work/xg24i002/x10041/llm-opt/runs/p1-shared/R1/20261202T035859-p1-prefix-r1-18a50f4a-3834/`

```text
4d8548417f3c1c7ac1fbe38245a6e369345abf4cbe1d197d86811de4e97175bd  checkpoints/step-002731/dcp/.metadata
1fe302771eec1987979ce0a043cf4376a573e2aa8a4972b3f1978dcfae8c6a94  checkpoints/step-002731/dcp/__0_0.distcp
c7834bd2b8e8cb53221098acab959ebe951a6cd96eaad0e33b552c59a3323901  checkpoints/step-002731/manifest.json
58e31f9445d30f47817941c3168c7e540090bf354b228b41be844336ad4c99b4  checkpoints/step-002731/rank-0000/state.pt
5c80858716f1f167965cac286b6471500574ce66033a6d2795f5c08b135a05b4  checkpoints/step-003052/dcp/.metadata
20c81dc606268a97208cd887d9f68936e6ac9e196cc0a08f81238a15dc4ad5a8  checkpoints/step-003052/dcp/__0_0.distcp
f95a9ac548c41b0f7c63a83109f584b69946936961295291b0f2b89e161bb6d9  checkpoints/step-003052/manifest.json
e1325e3c1f90152286cecc9727098d00f431b734111262d9c4487960910d99be  checkpoints/step-003052/rank-0000/state.pt
17e2f988eb2ec8ee85fade612c7f9206eb51ce8f3f44f09e0fe288ad091b6803  checkpoints/step-005783/dcp/.metadata
d13325312cb003db2e31fd7df1763aac8b32952aef5bad8bd79ffb5b4d731fa6  checkpoints/step-005783/dcp/__0_0.distcp
ddd0cbd80fe63f3831e9a06143597e2fbcb6b547b939ec3a6532697227709220  checkpoints/step-005783/manifest.json
81301ff81cdecaab967b8bf746ca7feed90ef1092eae6bf764b5a9bed5d22b59  checkpoints/step-005783/rank-0000/state.pt
4914b1c6921d3e7fe0f869dbb1a7632df0aada8b506d55e444b179226cf614fc  checkpoints/step-006104/dcp/.metadata
f243302f25e2c1665449cca92713c486eb11d93541d7a24dd67a7a65fed72290  checkpoints/step-006104/dcp/__0_0.distcp
8247667cdf613d7311063547f92f407ba0949a7a7c0f1da741f1cc89810011f1  checkpoints/step-006104/manifest.json
496252bb2f3167ede097d70c780e83b7a62da8a47e71340621f657d566171c94  checkpoints/step-006104/rank-0000/state.pt
9bb3302964b243188e6c608b329a9810f8f8288f23923806cbf9b9c1ac3d58e6  checkpoints/step-008834/dcp/.metadata
72b83f868a9aec4c46c234750929278a397f29336947581476822af6aa12f95a  checkpoints/step-008834/dcp/__0_0.distcp
5163c3dbb308b1c2f16e46ed9bf2c93267f91be370e8fa605e3278f192a72ee2  checkpoints/step-008834/manifest.json
f81d4ff376a8bb9b1f3917960036efbcafdcb6c9507cb380f1c7e488fb373c48  checkpoints/step-008834/rank-0000/state.pt
fb40827e6486cb845765cb76647ed86f141f6eee4b80a9dc07a09d0d32359bf8  checkpoints/step-009155/dcp/.metadata
4ee0fe6f8dead485e309a6e38bff9da2f5b9a08d4f69a9ff8fb5e0a1c4cddbea  checkpoints/step-009155/dcp/__0_0.distcp
49135eb94aa214b2051ef3623e2b072fc0aa3824859512873f0bcbd5e6e87243  checkpoints/step-009155/manifest.json
0930f8256c5ebc58bbca3c9b2343b65f295b9250b1c843f6370cf05421ece279  checkpoints/step-009155/rank-0000/state.pt
40a1501f0abaf55348527ee1d68a481f138497196688a5105101143141899126  events.jsonl
324643ec4c00ca271ede31c7e1cbc7abe69ba44ab4bbf1cc00201608f48a4758  manifest.json
bbb7c4d90fb58671e7aa888729e460037cb8aac97196babe6fdc9730a383a789  metrics.jsonl
e24604c40c145bdfd8ad6290700382e30786c1d73a16b99bf9dc4c1d235cb877  summary.md
```

**L4 fixed bases at 50M** — `/work/xg24i002/x10041/llm-opt/runs/T-0047/l4-ref/50M/`

```text
78270c3d16923f801944b379b9f018cfe80222ba23d1a8a66e6be82519229a47  fixed_r8.npy
d2415a29d2d56491307f5dda3a76069925dd77ebd125a0f614a83e7598ef317f  fixed_r16.npy
```

## PBS usage

Connect with `ssh miyabi-g` and submit from a clean, read-only detached worktree of the registered commit. The wrapper uses one GH200 and one process with the `nvidia/25.9` and `nv-hpcx/25.9` modules. It uses the existing aarch64 environment `0c24bf4b58d2-cu130`, keyed by the committed `uv.lock`, at `/work/xg24i002/x10041/llm-opt/envs/0c24bf4b58d2-cu130`. The data loader resolves v2 at `/work/xg24i002/x10041/llm-opt/data/59c327ffc4cf/v2`.

Primary, extension and analysis use `/work/xg24i002/x10041/llm-opt/runs/T-0047/e16` by default and share its `ledger.jsonl`. An extension requires the fork's existing replay. Submit it for a fork when the experiment calls for an extension. Each job writes the staged commit, Git status and environment name to `pbs/<job-id>/provenance.txt` under its output directory. Supply the walltime for the requested mode with `qsub -l walltime=...`.

```bash
# Run these from the staged checkout on Miyabi-G.
commit=$(git rev-parse HEAD)
fork=50M  # Also accepts 100M or 150M.
primary_walltime=00:06:00
extension_walltime=00:06:00
gate_root=/work/xg24i002/x10041/llm-opt/runs/T-0047/e16
mkdir -p "$gate_root/pbs"
logs=$(mktemp -d "$gate_root/pbs/submission.XXXXXX")
qsub -q regular-g -W group_list=xg24i002 -l "walltime=$primary_walltime" -o "$logs/primary.log" \
  -v "SR_COMMIT=$commit,H07_MODE=run-fork,H07_FORK=$fork,H07_TAG=primary" ops/miyabi_h07_gate1.pbs
qsub -q regular-g -W group_list=xg24i002 -l "walltime=$extension_walltime" -o "$logs/ext.log" \
  -v "SR_COMMIT=$commit,H07_MODE=run-fork,H07_FORK=$fork,H07_TAG=ext" ops/miyabi_h07_gate1.pbs
qsub -q regular-g -W group_list=xg24i002 -l walltime=00:03:00 -o "$logs/analyze.log" \
  -v "SR_COMMIT=$commit,H07_MODE=analyze" ops/miyabi_h07_gate1.pbs
```

`H07_MODE=smoke` trains the short `smoke_prefix.yaml` prefix and runs fork `S` with `smoke_gate1.yaml` through analysis. `H07_MODE=replay` runs the 50M prefix from step 2,731 through 3,052 and writes `50M/replay/replay.json` with the drift diagnostics. Both trial modes require a fresh output directory and default to job-specific directories under the same gate root.

## GH200 engine smoke

ATT-0383-1 / PBS 4361655.opbs / RES-0358 completed in 128 PBS seconds. The job ran one rank on one NVIDIA GH200 with aarch64 Python 3.13.13, Torch 2.12.1+cu130, CUDA 13.0, and driver 615.71.09. The staged commit was `5f886c4e37a85585b3e7a164af62529efb181eab` and Git status was clean. The source was staged with a Git bundle over SSH.

The short prefix completed 101 steps. Its 81-step replay took 25.50 s and matched the smoke fork checkpoint bitwise across 310 tensors. The five smoke arms completed 24 updates each. Their step-24 dev evaluations covered 980 sequences and 1,003,520 tokens per evaluation. The full arm also ran two fork-state evaluations and one `Runner.evaluate` cross-check. The fork repeats agreed bitwise and the per-sequence total differed from the Runner total by (3.13 × 10⁻¹⁰) relative. Analysis emitted both summaries and returned `undetermined` for the one-fork smoke configuration.

| Replay timing | Mean seconds per step | Scope |
| --- | ---: | --- |
| Train | 0.07512 | Runner segments |
| Train and displacement tap | 0.07811 | Synchronized wall time |
| Sketch r8 | 0.01465 | Append |
| Sketch r16 | 0.02032 | Append |

| Smoke arm | Train s/step | Projection s/step | Metered dev evaluations | Mean s/evaluation | Peak CUDA allocated / reserved GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| full | 0.07251 | 0.00000 | 3 | 1.710 | 10.15 / 19.17 |
| proj8 | 0.07436 | 0.01131 | 1 | 1.786 | 7.82 / 8.31 |
| proj16 | 0.07375 | 0.01484 | 1 | 1.803 | 9.06 / 9.56 |
| comp8 | 0.07286 | 0.01219 | 1 | 1.749 | 7.82 / 8.31 |
| fresh16 | 0.07263 | 0.01483 | 1 | 1.735 | 9.06 / 9.56 |

The projection column measures coefficients, application and write-back. The full arm's basis observations took another 0.01197 s/step. Dev evaluation timers cover the seven per-sequence forwards through the full dev set. The `Runner.evaluate` cross-check is included in the full arm's wall time. The replay peaked at 17.91 GiB CUDA allocated, 19.14 GiB CUDA reserved and 17.01 GiB process RSS. RSS is a process high-water mark and stayed at 17.01 GiB through the arm grid. The separate prefix process peaked at 5.96 GiB CUDA allocated, 6.14 GiB reserved and 4.40 GiB RSS.

Smoke outputs are at `/work/xg24i002/x10041/llm-opt/runs/T-0047/e16/t0054-ATT-0383-1/` on Miyabi. The imported artifacts are at `/home/yu/workspace/llm-opt/research/artifacts/ATT-0383-1/`.

## Cross-platform replay at 50M

ATT-0385-1 / PBS 4361676.opbs / RES-0359 used the same commit and one rank on one GH200. It completed 321 replay updates from the R1 checkpoint at step 2,731 to step 3,052 in **66.75 s**, including 1.52 s for the cross-platform diagnostics. PBS charged 87 s. The replay ran zero branch arms and zero branch dev evaluations. R1 and GH200 matched on the fork clock, data cursor and RNG digests.

Per-step drift is the absolute difference divided by the absolute value logged by R1 for that step. The update norm is the Runner's norm of the actual optimizer update, including weight decay. It differs from the de-decayed displacement used by the sketches.

| Replay index | R1 step | Loss relative difference | Grad-norm relative difference | Update-norm relative difference |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2,732 | 2.62737e-6 | 7.94265e-5 | 8.23705e-7 |
| 64 | 2,795 | 3.51735e-6 | 8.52249e-4 | 4.89177e-5 |
| 321 | 3,052 | 2.08487e-6 | 2.41300e-4 | 2.93459e-4 |
| Maximum over all 321 | per metric | **1.32185e-4** at index 86 | **5.28601e-3** at index 86 | **6.37206e-4** at index 291 |

The maximum loss difference was 0.000132185 against the prespecified per-step limit of 0.01. The grad-norm and update-norm differences are diagnostics.

Fork-state relative L2 divides the norm of each concatenated difference by the corresponding R1 norm. This includes all unique parameters for the parameter row and all corresponding optimizer tensors for each AdamW moment. The table shows all three values alongside the stated fork-state relative L2 bound of 0.01.

| Fork-state group | Relative L2 | Max absolute difference | Relative L2 vs 0.01 |
| --- | ---: | ---: | --- |
| Parameters | **0.00213110** | 0.01671244 | Below |
| AdamW `exp_avg` | **0.01988837** | 0.0000407677 | Above |
| AdamW `exp_avg_sq` | **0.00612917** | 0.000000815024 | Below |

The principal-angle products and SVD ran in FP64 on the compute node's GPU. Each comparison used the GH200 and L4 fixed bases from their respective 64-step windows.

| Rank | Max angle | Mean angle | Prespecified max limit |
| --- | ---: | ---: | ---: |
| 8 | **0.97969°** | 0.80499° | 10° |
| 16 | **0.98788°** | 0.82130° | 10° |

The replay averaged 0.08464 s per Runner step, 0.01291 s for the rank-8 sketch append, and 0.02117 s for the rank-16 sketch append. Its peaks were 17.91 GiB CUDA allocated, 19.18 GiB CUDA reserved and 17.49 GiB process RSS.

All 321 drift rows, the state aggregates and both full angle arrays are in `/work/xg24i002/x10041/llm-opt/runs/T-0047/e16/t0054-ATT-0385-1/50M/replay/replay.json`. The imported copy is at `/home/yu/workspace/llm-opt/research/artifacts/ATT-0385-1/50M/replay/replay.json`. All 321 rows were also recomputed from the raw GH200 and R1 metrics and matched the saved report.

## Walltime and usage

Request **6 min per primary fork**, **6 min per extension** with the replay already present, and **3 min for analysis**. For each primary, the estimate uses about 65 s for replay, 142 s for six 128-step arms and their evaluations, and 30 s for launch and basis verification. The extension estimate uses about 205 s for three 512-step arms and their evaluations, plus 30 s of overhead. Six minutes is approximately 1.5 times the estimates. The model uses measured smoke step, evaluation and per-arm fixed costs, adds the 50M replay's measured training-step time increment to the smoke branch rates, and uses rank-8 projection timing for fresh rank 8. These are projections for all three production forks from the only measured fork, 50M, and the short smoke grid.

| Trial | Attempt | PBS job | Result | PBS wall seconds |
| --- | --- | --- | --- | ---: |
| Smoke | ATT-0378-1 | 4361456.opbs | Regular queue, withdrawn before allocation | 0 |
| Replay | ATT-0379-1 | 4361457.opbs | Regular queue, withdrawn before allocation | 0 |
| Smoke | ATT-0383-1 | 4361655.opbs | Debug queue, completed | 128 |
| Replay | ATT-0384-1 | 4361656.opbs | Debug queue, nine-minute request withdrawn before allocation | 0 |
| Replay | ATT-0385-1 | 4361676.opbs | Debug queue, four-minute request completed | 87 |

Total measured use was **0.05972 GH200·h** (U-0034 and U-0035), with two smoke and three replay PBS submissions. The two earlier registrations superseded by the local done check never reached PBS. Local work used the test suite. Miyabi uses about 2.9 GiB for R1, 3.8 GiB for the staged L4 bases, 11 GiB for smoke outputs and 7.5 GiB for replay outputs.
