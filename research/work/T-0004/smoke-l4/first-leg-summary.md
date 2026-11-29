# Run 20261129T110901-smoke-dense42m-6124655d-74f7

- experiment: `smoke-dense42m` (matched baseline `smoke-dense42m`)
- RunSpec digest: `6124655d201222006ff6874b949f37b3`; code commit `ba5d9ab6066a16c4d1809c60912ba6f690467d68` (dirty: False)
- platform: L4, world size 1
- exit reason: **stop_after_steps**
- resumed from: None

## Progress

- successful steps 5, rejected 0, shadow 0, macro 0
- consumed tokens 13218, committed main tokens 13218, param version 5
- loss: first 10.4897, last 10.4678 (over 5 logged accepted steps)
- final lr 7.643e-04, grad norm 1.469, clipped steps 5/5

## Cost

- wall 8.5 s, GPU seconds 7.9 (1 card(s))
- time by segment (s, rank 0): clip 0.06, data 0.01, forward_backward 0.69, optimizer 0.16, other 0.00
- peak memory per rank: [{'rank': 0, 'max_allocated': 1479224320, 'max_reserved': 1616904192, 'cpu_peak_rss': 2297163776}]

## Events

- rejected steps: 0 
- checkpoints written: ['step-000005']

_written 2026-11-29T11:09:09Z_
