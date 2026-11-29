# Run 20261129T112158-smoke-dense42m-6124655d-556e

- experiment: `smoke-dense42m` (matched baseline `smoke-dense42m`)
- RunSpec digest: `6124655d201222006ff6874b949f37b3`; code commit `93fbc3269c33afa4596e4dd413eb297606b3a10d` (dirty: False)
- platform: L4, world size 1
- exit reason: **steps_reached**
- resumed from: /home/yu/workspace/llm-opt-runs/20261129T112150-smoke-dense42m-6124655d-283d/checkpoints/step-000005
- LR horizon: 30000 committed tokens (budget cap 100000)

## Progress

- successful steps 10, rejected 0, shadow 0, macro 0
- consumed tokens 25484, committed main tokens 25484, param version 10
- loss: first 10.4693, last 10.4562 (over 5 logged accepted steps)
- final lr 2.221e-04, grad norm 0.952, clipped steps 3/5

## Cost

- wall 9.5 s, GPU seconds 9.5 (1 card(s))
- time by segment (s, rank 0): clip 0.01, data 0.01, forward_backward 0.42, optimizer 0.10, other 0.00
- peak memory per rank: [{'rank': 0, 'max_allocated': 1974454272, 'max_reserved': 2113929216, 'cpu_peak_rss': 2490294272}]

## Events

- rejected steps: 0 
- checkpoints written: ['step-000010']
- resume verification of `step-000005` (resume): 310 tensors + 14 scalars checked, mismatches 0

_written 2026-11-29T11:22:07Z_
