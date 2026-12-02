# Run 20261129T163127-e2-l4-dense42m-soap_eo_stock-5e01b10d-c8dc

- experiment: `e2-l4-dense42m-soap_eo_stock` (matched baseline `adamw_torch`)
- RunSpec digest: `5e01b10d1423b6c8ec5a715b4cbe733d`; code commit `51b921fb9428f70a48ee89067bb36fccb449c67c` (dirty: False)
- platform: L4, world size 1
- exit reason: **steps_reached**
- resumed from: None
- LR horizon: 1638400 committed tokens (budget cap 1638400)

## Progress

- successful steps 5, rejected 0, shadow 0, macro 0
- consumed tokens 81920, committed main tokens 81920, param version 5
- loss: first 10.4595, last 9.8230 (over 5 logged accepted steps)
- final lr 9.991e-04, grad norm 2.612, clipped steps 5/5

## Cost

- wall 21.8 s, GPU seconds 21.8 (1 card(s))
- time by segment (s, rank 0): clip 0.06, data 0.01, forward_backward 1.66, optimizer 5.02, other 0.00
- peak memory per rank: [{'rank': 0, 'max_allocated': 6924323840, 'max_reserved': 7363100672, 'cpu_peak_rss': 3113877504}]

## Events

- rejected steps: 0 
- checkpoints written: ['step-000005']

_written 2026-11-29T16:31:48Z_
