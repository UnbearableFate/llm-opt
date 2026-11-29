# T-0006 done check

`uv run --frozen pytest -q tests/moe tests/runtime` -> 204 passed in 188 s (0 skipped; CPU, gloo 2-rank, and the L4 GPU smoke ran).
Recorded again by `rl task test T-0006` at the delivered commit. tests/moe covers the seven items of the task book
(unique roles, global counts for 1/2/4 microbatches and W=2 incl. an empty microbatch, mode protection, reference
parity with tfg logits / `update_biases` / clipping / `train_step`, hash routing, W=1 vs W=2 FP64 <= 1e-12 over 5 steps,
`save_pretrained` round trip) plus the aux-loss objective, shadow / reject / resume, data adapter and recipe configs.
