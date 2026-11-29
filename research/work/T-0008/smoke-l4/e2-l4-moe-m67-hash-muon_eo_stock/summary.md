# Run 20261129T163110-e2-l4-moe-m67-hash-muon_eo_stock-7267ba19-4004

- experiment: `e2-l4-moe-m67-hash-muon_eo_stock` (matched baseline `adamw_torch`)
- RunSpec digest: `7267ba1994e237bb8d398554b44a5ac7`; code commit `51b921fb9428f70a48ee89067bb36fccb449c67c` (dirty: False)
- platform: L4, world size 1
- exit reason: **steps_reached**
- resumed from: None
- LR horizon: 1638400 committed tokens (budget cap 1638400)

## Progress

- successful steps 5, rejected 0, shadow 0, macro 0
- consumed tokens 81920, committed main tokens 81920, param version 5
- loss: first 10.4736, last 9.4689 (over 5 logged accepted steps)
- final lr 9.991e-04, grad norm 3.266, clipped steps 5/5

## Cost

- wall 11.4 s, GPU seconds 11.4 (1 card(s))
- time by segment (s, rank 0): clip 0.07, data 0.01, forward_backward 1.88, optimizer 0.36, other 0.00
- peak memory per rank: [{'rank': 0, 'max_allocated': 3958517760, 'max_reserved': 4487905280, 'cpu_peak_rss': 2836791296}]

## Events

- rejected steps: 0 
- checkpoints written: ['step-000005']

_written 2026-11-29T16:31:21Z_
