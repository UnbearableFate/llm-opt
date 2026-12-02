# Prep 1 · H08 optimizer, compressed-history modes and the offline shadow observer

For H-0031 (H08-P1). Read first: docs/start/H08_information_budget_transition.md § 2.1–2.2 and § 4 (the
algorithm is specified there), research/work/T-0039/plan.md (design facts), src/physopt/services/low_rank.py
(T-0035, reuse what fits), src/physopt/p0/h08/{core,alloc,analysis}.py (P0 reference for features, CountSketch
and controller), research/work/T-0034/BRIEF.md (P1 prefix entry, checkpoints, replay).

No controller and no fork arms in this task (a later task); this task gives the optimizer, the observer and the
configs needed for the L4 screen and the R5 prefixes.

## 1. Optimizer (a research implementation registered under its own name, e.g. `h08_rowcol`)

Applies to every trainable parameter of the run (it replaces AdamW; no composite with EO). All hyper-parameters
explicit in the RunSpec, no silent defaults (follow registry conventions).

- Second moment. Matrices (2-D, including embeddings): R_i = EMA_j(G_ij²), C_j = EMA_i(G_ij²), β2 = 0.95,
  bias correction 1/(1−β2^t); ṽ_ij = R̂_i Ĉ_j / (mean R̂ + ε1); P = 1/(sqrt(ṽ) + ε). Vectors (1-D): full
  v = EMA(G²) with the same β2/bias correction, P = 1/(sqrt(v̂) + ε). ε1, ε configurable (e.g. 1e-30, 1e-8).
- Momentum, no bias correction: full V_t = (1−β1) G_t + β1 M_{t−1}, M_t = V_t, β1 = 0.9.
- Update W ← W − lr·(P ⊙ V) − lr·wd·W (decoupled; the framework's decay_rule for which params decay). The
  Runner keeps its LR schedule and global clip.
- Selected matrices (config list; default `layers.{1,4,7}.mlp.down_proj.weight`, i.e. layers 2/5/8 of 8)
  may use a history mode instead of full; all other params always full:
  - `lowrank(r)`, r ∈ {8,16,32,64}: orient so m ≤ n (transpose otherwise; down_proj is 512×1376 → U is 512×r,
    M is r×1376). V = (1−β1) G + β1 U M_{t−1}; M_t = Uᵀ V; update uses P ⊙ V (the full current gradient always
    enters). Refresh every K = 128 real updates at global steps ≡ 0 mod K: Ω ∈ R^{n×(r+8)} Gaussian from a
    generator seeded by (base seed, parameter index, refresh index); Y = GΩ; Q = qr(Y) (sketch width ≤ min(m,n));
    small SVD of QᵀG; U_new = Q·Ũ[:, :r] (exactly r columns); transport M ← U_newᵀ U_old M; then the step's V
    with U_new. No power iteration. Order in a refresh step: G → R/C update → refresh+transport → V, M, update.
  - `none` (r = 0): V = (1−β1) G (no history).
  - `mlorc(r)`: momentum stored as a rank-r randomized SVD (factors U S Vᵀ, oversampling 8, seeded likewise);
    each step V = (1−β1) G + β1 Ũ S Ṽᵀ, then V is recompressed by randomized SVD to rank r and stored.
  - Mode/rank changes: an API to request a new mode/rank for a selected matrix; a rank change takes effect at
    the next refresh step (new basis at the new rank from the current G; history transported, nothing restored).
    full → lowrank conversion at a refresh step = projection M ← U_newᵀ M_full (U_old = I); an option to start
    the compressed state from zero instead.
- Persistent-state bytes per parameter and total, from actual tensor storage (numel × element size), which for
  FP32 state equal 4[r(m+n)+m+n] (lowrank), 4[mn+m+n] (full), 4[r(m+n)+r+m+n] (mlorc); expose them as metrics.
  Report temporary refresh workspace (QR/SVD) separately; refresh wall time (ms, CUDA-synced) per refresh.
- State dict / checkpoint: variable-shaped U, M (or MLorc factors), current mode/rank, pending request, refresh
  counter, R, C, v, step. Resume must be bitwise identical to an uninterrupted run (CPU and L4), including after
  a rank change and from a checkpoint taken between refreshes.

## 2. Offline shadow observer (label collection; measurement only, never feeds the update)

For each selected matrix, alongside whatever the run's own mode is:
- a full-momentum reference following the run's gradient flow (in a full-momentum run, it equals the run's own
  momentum; in a compressed run it is extra state, measurement only);
- one compressed shadow per rank r ∈ {8,16,32,64}, each with its own basis built by exactly the refresh rule
  and seeds the online lowrank(r) mode would use (not a prefix of a rank-64 basis), initialised by projecting
  the reference at the first refresh (option: from zero).
- Every step, with the optimizer's own P_t for that matrix: cos(P⊙V_ref, P⊙V_r), relerr
  ‖P⊙(V_r − V_ref)‖/‖P⊙V_ref‖, residual e_r = ‖G − U_r U_rᵀ G‖/‖G‖ against the basis in use for that step
  (also the value just before each refresh), ‖G‖_F, ‖P⊙V_ref‖, a fixed 16-d CountSketch of G (fixed hash/sign
  seeds) and its direction change vs the previous step (define it as in P0 core.py), and at refreshes
  lost_history_norm (‖U_old M − U_new U_newᵀ U_old M‖) and refresh ms.
- Write compact per-run arrays (e.g. npz/parquet: step × matrix × rank × field) into the run directory, plus a
  128-step window table builder (decision points t0 ≡ 0 mod 128 from t0 ≥ 512: e_now = residual at t0−1,
  e_4 = mean e_now over t0, t0−128, t0−256, t0−384, dsk = mean CountSketch change over [t0−128, t0),
  log2(r/512), ‖G‖ at t0−1, label inputs: window-mean cos and relerr on [t0, t0+128)). The label threshold is
  not fixed here.
- The observer can be switched off (and must be off in memory/timing runs); its cost is reported.

## 3. Configs

- `src/physopt/configs/p1_h08/`: R5 prefix base (Dense42M, v1 `text.train`, seq 1024, 16 × 1024 per update,
  8 × 2 accumulation on L4 / whatever fits on GH200 with the same global batch, deterministic, warmup 5 %,
  cosine to 10 %, horizon 0.1B tokens = 6,103 steps, all selected matrices in full mode, observer on),
  seed variants `r5_cal` and `r5_hold` (two distinct seeds), checkpoint steps configurable (default
  1536, 2560, 3584 and final); a screen config (3,052 steps ≈ 0.05B, same schedule shape over its own horizon)
  and LR variants 3e-4 / 1e-3 for a short LR check. Same CUDA/L4 and aarch64/GH200 entry as T-0034.

## 4. Tests (tests/p1_h08, CPU unless marked)

- U = I (lowrank with r = m) reproduces full momentum; r = 0 equals `none`; full-mode update matches a direct
  reference implementation of § 2.1 on a tiny model to FP32 tolerance; factored P matches a hand computation.
- Refresh: basis has exactly r orthonormal columns, is reproducible from seeds, transport formula, rank change
  at the next refresh, full→lowrank projection, from-zero option; lost-history norm correct.
- Byte accounting equals the formulas; MLorc reconstruction error small on a low-rank matrix.
- Shadow cos = 1 when r = m; the shadow at rank r equals an online lowrank(r) run's momentum on the same
  gradient stream (same seeds) — this is the offline/online consistency the label relies on.
- Checkpoint/resume bitwise (mid-window, after a rank change), on Dense tiny CPU; an L4 smoke of ~200 steps of
  Dense42M with the observer on (throughput with and without observer, peak memory) — report it.

Done check: `env -u PYTEST_ADDOPTS OMP_NUM_THREADS=2 TMPDIR=<llm-opt-runs tmp dir> uv run --frozen pytest -q
tests/p1_h08`. Temporary files under /home/yu/workspace/llm-opt-runs/tmp/ (constraints), not /tmp.
