# T-0045 L4 smoke and timing of `shampoo_refresh` (Dense42M, from scratch)

* Commit: 11bd6edd5071ea2ccce360caec5fbf4e21734062
* Command: `research/work/T-0045/smoke-l4/run_all.sh` (one process per mode: `python -m physopt.methods.h02_refresh.smoke --mode <mode> --untimed 20 --timed 200`)
* Environment: torch 2.12.1+cu130, CUDA 13.0, NVIDIA L4, deterministic mode on; the card and host are shared with other sessions (utilisation / memory used / load average per mode below).
* Recipe: the `configs/h02_p1/l4_dense42m_shampoo_refresh.yaml` prefix recipe (matrix lr 0.01 placeholder, momentum 0.9, shampoo_beta 0.95, block_size 1024), diagnostics `timing` and `r_t` on, `update_rms` off. Trial runs (registered with `--trial`): not evidence.
* Window: 20 untimed steps (compilation and allocator warm-up), then 200 timed steps; events are counted in the timed window only. Optimizer sections are CUDA-event times inside the optimizer; tokens/s is the wall time of the whole step (forward, backward, clip, optimizer).

## Numbers

| mode | tokens/s | step s | optimizer s/step | share of wall | events | s/event | repair steps | s/repair step | peak alloc MB | state MB | losses finite | loss first -> last |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F_K8 | 41026 | 0.399 | 0.070 | 17.6 % | 25 | 0.378 | 0 | - | 6678 | 755 | yes | 10.46 -> 5.81 |
| F_K64 | 45959 | 0.356 | 0.028 | 7.8 % | 3 | 0.369 | 0 | - | 6677 | 755 | yes | 10.46 -> 6.67 |
| P_K16 | 43404 | 0.377 | 0.049 | 12.9 % | 12 | 0.424 | 0 | - | 6677 | 755 | yes | 10.46 -> 6.02 |
| J_K16 | 43845 | 0.374 | 0.048 | 12.8 % | 14 | 0.363 | 0 | - | 6678 | 755 | yes | 10.46 -> 6.21 |
| S_K16 | 43632 | 0.376 | 0.045 | 12.1 % | 12 | 0.366 | 0 | - | 6897 | 755 | yes | 10.46 -> 6.15 |
| qr_full_K16 | 21631 | 0.757 | 0.433 | 57.2 % | 12 | 0.379 | 188 | 0.414 | 6678 | 755 | yes | 10.46 -> 5.66 |
| qr_basis_K16 | 21630 | 0.757 | 0.433 | 57.2 % | 12 | 0.380 | 188 | 0.414 | 6678 | 755 | yes | 10.46 -> 5.70 |
| every | 22146 | 0.740 | 0.413 | 55.8 % | 200 | 0.383 | 0 | - | 6678 | 755 | yes | 10.46 -> 5.66 |

### Optimizer time split over the timed window (seconds)

| mode | factor (m, L, R) | eigh (events) | qr (repair) | apply | steps timed | timed steps' events (schedule steps) |
|---|---|---|---|---|---|---|
| F_K8 | 2.457 | 9.450 | 0.000 | 2.156 | 200 | 24, 32, 40, 48, 56, 64, 72, 80 ... |
| F_K64 | 2.430 | 1.108 | 0.000 | 2.006 | 200 | 64, 128, 192 |
| P_K16 | 2.529 | 5.093 | 0.000 | 2.112 | 200 | 32, 44, 64, 76, 96, 108, 128, 140 ... |
| J_K16 | 2.409 | 5.084 | 0.000 | 2.052 | 200 | 24, 44, 56, 68, 88, 108, 120, 132 ... |
| S_K16 | 2.426 | 4.394 | 0.000 | 2.262 | 200 | 32, 48, 64, 80, 96, 112, 128, 144 ... |
| qr_full_K16 | 2.392 | 4.546 | 77.885 | 1.780 | 200 | 32, 48, 64, 80, 96, 112, 128, 144 ... |
| qr_basis_K16 | 2.400 | 4.560 | 77.857 | 1.781 | 200 | 32, 48, 64, 80, 96, 112, 128, 144 ... |
| every | 2.496 | 76.534 | 0.000 | 3.592 | 200 | 20, 21, 22, 23, 24, 25, 26, 27 ... |

### R_t at events (direction jump `||(P_new - P_old) m|| / ||P_old m||` per block; range over the events of the timed window)

| mode | events with R_t | median over blocks: min / median / max | max over blocks: min / median / max |
|---|---|---|---|
| F_K8 | 25 | 0.154 / 0.190 / 0.755 | 0.241 / 0.446 / 1.094 |
| F_K64 | 3 | 0.451 / 0.617 / 0.798 | 0.860 / 1.477 / 3.243 |
| P_K16 | 12 | 0.188 / 0.278 / 0.829 | 0.450 / 0.594 / 1.335 |
| J_K16 | 14 | 0.200 / 0.252 / 0.844 | 0.373 / 0.495 / 1.480 |
| S_K16 | 12 | 0.206 / 0.324 / 0.799 | 0.397 / 0.681 / 1.343 |
| qr_full_K16 | 12 | 0.051 / 0.070 / 0.279 | 0.098 / 0.163 / 0.524 |
| qr_basis_K16 | 12 | 0.064 / 0.107 / 0.316 | 0.147 / 0.310 / 0.697 |
| every | 200 | 0.037 / 0.071 / 0.346 | 0.076 / 0.185 / 0.662 |

### Shared hardware

`nvidia-smi` utilisation % / MiB used on the whole card and the host load average (1, 5, 15 min). Results written by `smoke.py` at commit 11bd6ed sampled this once, **after the timed window** (so the MiB include this process itself: peak allocated 6.7 GB plus the CUDA context and cache) under the keys `nvidia_smi_at_start` / `loadavg_at_start`, which is a misnomer; later versions sample before the model is built (`environment`) and after the window (`environment_end`).

| mode | sampled | nvidia-smi | host load average | attempt |
|---|---|---|---|---|
| F_K8 | after the timed window | 0, 8237 | 12.6, 12.4, 14.9 | ATT-0358-1 |
| F_K64 | after the timed window | 0, 8237 | 10.8, 11.8, 14.4 | ATT-0359-1 |
| P_K16 | after the timed window | 0, 8237 | 12.0, 11.7, 14.0 | ATT-0360-1 |
| J_K16 | after the timed window | 0, 8237 | 15.4, 12.5, 14.0 | ATT-0361-1 |
| S_K16 | after the timed window | 0, 8237 | 11.6, 12.2, 13.7 | ATT-0362-1 |
| qr_full_K16 | after the timed window | 0, 8237 | 11.0, 11.9, 13.4 | ATT-0363-1 |
| qr_basis_K16 | after the timed window | 0, 8237 | 8.7, 10.6, 12.6 | ATT-0366-1 |
| every | after the timed window | 0, 8237 | 8.1, 9.4, 11.8 | ATT-0367-1 |

Total wall time of all modes (including warm-up): 16.1 min.

## What the numbers say, and what they do not

* **Smoke**: every mode ran 220 steps from scratch (20 untimed + 200 timed), all 220 steps accepted, every loss finite (10.46 at step 0, 5.7-6.7 at step 219), no eigh FP64 fallback, no `RefreshError`.
  Event counts in the timed window are those of the schedules: F K=8 25, F K=64 3, P K=16 12, J K=16 14, S K=16 12, `qr_*` K=16 12 events + 188 repair steps, `every` 200.
* **Cost of the refresh** (one event = batched eigh of 160 block factors + root-inverse rebuild): 0.36-0.42 s on the L4, the same in every mode. Share of the step wall time: F K=64 7.8 %, F K=8 17.6 %,
  `every` 55.8 %. Non-event steps cost about 0.022 s of optimizer time (momentum/factors 12 ms, apply 10 ms); the rest of the 0.36 s step is forward/backward and AdamW.
* **QR repair is not cheaper than an event here**: 0.414 s per repair step against 0.38 s per eigh event, so `qr_full` / `qr_basis` at K=16 run at the speed of `every` (21.6k vs 22.1k tokens/s).
  This is the cost of `torch.linalg.qr` on the 160 factors (1024-wide blocks dominate) plus the rebuild of `P` at every step, in an implementation that batches same-shaped blocks; a cheaper
  repair would need another formulation, which is outside this task. `qr_full` and `qr_basis` have the same cost (the same operations; they differ in `lam`).
* **S** adds the old preconditioners while blending: `old_p_bytes_peak` 230 MB (peak allocated 6897 vs 6677 MB) and no measurable step time.
* **Memory**: peak allocated 6.7 GB at microbatch 8 (`shape_l4_dense42m.yaml`); optimizer state 755 MB (momentum, L, R, Q, lam, P for 80 blocks, FP32).
* **R_t** (direction jump at an event, per block): the longer the gap, the larger the jump: median over blocks 0.07 at `every` (events at every step), 0.19 at K=8, 0.25-0.32 at K=16 (P, J, S), 0.62 at K=64;
  the maximum block reaches 1.1 at K=8 and 3.2 at K=64. With `qr_full` / `qr_basis` the jump is smaller (median 0.07-0.11) because the basis is repaired between events. These are single runs
  in the first 220 steps of training (warm-up not finished: LR still rising), so they say the diagnostic works and show its scale, not how it behaves later in a run.
* **Single run per mode, one seed, no repeats**: timing noise is not quantified. `qr_full` and `qr_basis` (same operations) agree to 3 digits, which suggests low noise on an unshared card.
* **Cost of the smoke**: the eight loops took 16.1 min, about 18 min with process start-up, i.e. about 0.3 L4·h (card exclusive to this task during the run), within the 0.5 L4·h of the card.
* Not measured: an AdamW or stock-EO-Shampoo throughput baseline (the `every` mode is the reference for the refresh cost), GH200, a longer horizon, the effect of `update_rms` (off here).
* The harness was first tried on a loaded card and ran out of memory once, and one pilot ran on the CPU by mistake (the environment object `DistEnv()` is a CPU one; `smoke.py` now builds it with `init_dist` and refuses a device that
  differs from the RunSpec). Neither is part of these numbers; none was registered.
* `run_all.sh` records the wrapper's PID as the executor id; `rl run record` warns that a bare PID is not unique. Harmless for trial runs.
