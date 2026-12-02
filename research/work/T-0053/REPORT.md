# E-0021 revision 2 smoke trial

The five-arm L4 smoke was stopped after 180 seconds at the scientist's instruction because the projected runtime exceeded the five-minute L4 limit. One of five arms completed. T-0053 awaits a revised local smoke design.

## Inputs and validation

- Trial commit `0f677fef935e3bf939d570a3df66910603192c01` includes accepted T-0052 at `7aefd00ad5da` and the separately priced refresh-grid and ramp-end estimates from `805a304`.
- The L4 trial used T-0052's step-100 smoke R4. The accepted formal step-6103 R4 and freeze were verified to exist on Miyabi. The freeze used for the trial matched the accepted `frozen.json` byte for byte, with SHA-256 `0043fb19a865727705862109dee57ca530ba5d966692521b7a7ea47184682716`.
- The local data verification passed for the train, dev, probe and tokenizer files. All 33 semantic tests passed at the trial commit.

## L4 trial outcome

`ATT-0439-1` ended with SIGTERM (exit 143). Partial result `RES-0411` records the logs, resolved configs and checkpoint files.

| Arm | Outcome | Last logged step | Completed dev evaluations |
| --- | --- | ---: | --- |
| slow | Complete in 88.63 driver seconds | 96 | 0, 48, 96 |
| fast | Interrupted at 66.33 logged driver seconds | 86 | 0, 48 |
| ctrl | Not started | — | — |
| rand | Not started | — | — |
| extra | Not started | — | — |

Slow spent 39.77 seconds in three dev evaluations, 33.11 seconds in main updates and 13.18 seconds in checkpoint writes. This timing and T-0052's earlier L4 smoke timings put the five-arm trial beyond the local allowance.

The five-arm smoke checker did not run. Pairing, both refresh grids, ramp-only motion and matched ctrl/extra units remain unchecked. The GH200 smoke and formal job were not submitted. The test split was not accessed. Raw trial outputs remain at `/home/yu/workspace/llm-opt-runs/T-0053/smoke_l4`.
