# R4 on data v1: repetition of the code split (trial RUN-0350, dev pilot)

Run: research/work/T-0040/pilot/pilot.py prefix at 928b044 (r4.yaml unchanged: Dense 42M, AdamW 3e-4, 5 % warmup,
cosine to 10 % over 100M, A/B half each, loss 0.8·A + 0.2·B), local L4, 2026-12-02 00:36–01:16 UTC, 6103 steps
(99.99M tokens), 2,327 s wall incl. evaluations. Not the formal R4; no method arm; dev split only.

Evaluation: full v1 dev A (980 seqs) and dev B (978 seqs); "train-sub" = the first 256 sequences of each train
split in fixed order (all of them are seen once per epoch). Mean token NLL (nats).

| step | tokens | B epochs | dev A | dev B | train-sub A | train-sub B | gap A | gap B |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 10.462 | 10.467 | 10.462 | 10.462 | 0.000 | 0.005 |
| 610 | 10M | 1 | 5.652 | 4.326 | 5.538 | 4.219 | 0.114 | 0.107 |
| 1220 | 20M | 2 | 5.001 | 3.738 | 4.845 | 3.426 | 0.156 | 0.313 |
| 1830 | 30M | 3 | 4.634 | 3.106 | 4.464 | 2.756 | 0.170 | 0.351 |
| 2440 | 40M | 4 | 4.392 | 2.694 | 4.217 | 2.306 | 0.175 | 0.388 |
| 3050 | 50M | 5 | 4.252 | 2.528 | 4.069 | 2.089 | 0.182 | 0.439 |
| 3660 | 60M | 6 | 4.161 | 2.440 | 3.947 | 1.947 | 0.213 | 0.493 |
| 4270 | 70M | 7 | 4.090 | 2.387 | 3.864 | 1.833 | 0.226 | 0.554 |
| 4880 | 80M | 8 | 4.043 | 2.365 | 3.804 | 1.761 | 0.239 | 0.604 |
| 5490 | 90M | 9 | 4.010 | 2.354 | 3.760 | 1.713 | 0.250 | 0.641 |
| 6100 | 100M | 10 | 3.991 | 2.356 | 3.736 | 1.683 | 0.255 | 0.673 |

Reading: with B weighted only 0.2, code dev NLL stops improving after about 9 epochs of the 5.0M-token code
train split (2.354 → 2.356 between 90M and 100M) while the train subset keeps falling; the train/dev gap grows
by about 0.05 nats per epoch from 0.11 to 0.67. Text A (2 epochs) has a smaller, slower-growing gap (part of it
is a set difference: 0.11 already after the first 10M tokens).

Consequence for H06-P1: the forks raise B's weight to 0.8 and add 2.5 more B epochs per 12.5M B tokens
(5 more epochs per 50M fork). The primary metric V_end = 0.2·V_A + 0.8·V_B on dev would then measure
memorization of the code split as much as tracking of the switch; a method that tracks the training objective
faster could look worse on dev. One lineage (R4 + one fork) needs 75M unique tokens per domain to avoid
repetition (text.train ≥ 80M and code.train ≥ 80M with margin).
