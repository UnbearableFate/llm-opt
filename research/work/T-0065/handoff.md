# N3-P0 quadratic cell handoff

T-0065 implements DOC-0111 and the CPU cell interface for AD-0001 §4. All validation used
tiny synthetic fixtures on one CPU thread. The recorded timing uses the following fixture.

```bash
cd /home/yu/workspace/llm-opt-worktrees/T-0065
fixture_dir=/home/yu/workspace/llm-opt-runs/tmp/n3-cpu-prep-test
mkdir -p "$fixture_dir"
TMPDIR="$fixture_dir" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src \
  /usr/bin/time -f 'cli_wall_seconds=%e cli_user_seconds=%U cli_system_seconds=%S cli_peak_rss_kib=%M' \
  /home/yu/workspace/llm-opt/.venv/bin/python -m physopt.experiments.n3_p0 cell \
    --seed 65001 --dimension 2 --condition-number 10 --r2 0.1 --curvature-contrast 0.4 \
    --batch-size 4 --batches-per-buffer 16 --band-periods 4 16 --optimizer adam \
    --predictor-replicates 4 --outcome-replicates 4 --out "$fixture_dir/cell-fixture.json"
```

Python callers can use `physopt.experiments.n3_p0.design.Cell` and
`physopt.experiments.n3_p0.cell.run_cell`. Use `cell --help` for the full settings.
The CLI writes JSON to stdout unless an output file is supplied. The result includes
the resolved learning rate, NumPy version, seed namespaces, paired observations,
and wall and process CPU timings per phase.

## Population and gradient units

- Each example has label $c \in \{-1,+1\}$ drawn with equal probability and gradient
  $(1+\delta c) H x + a c\mathbf{1} + \epsilon$. $H$ is diagonal with geometrically
  spaced entries from 1 to the condition number. $\delta$ is the curvature contrast.
  Zero contrast gives the shared-curvature case. $0 < \delta < 1$ gives strictly
  positive cluster-dependent curvature. The population excess loss is
  $F(x) = x^\mathsf{T} H x/2$, with minimizer $x=0$. Coordinate 0 is the slow coordinate.
- At the minimizer, the per-coordinate signal variance is $a^2=s^2R^2$, and marginal
  residual variance is $\sigma^2=s^2(1-R^2)$, where $s$ is gradient scale. Each residual
  draw is independent of the public labels, and draws use independent Gaussian coordinates
  and buffers. The default `fixed-buffer-mean` law centers independent raw example draws
  within each buffer and scales them by $\sqrt{N/(N-1)}$. This fixes the residual pool's
  mean while preserving marginal example variance. `iid` uses independent residuals across
  examples as well. At nominal zero the additive feature term vanishes. Use shared curvature
  for a null in which the feature has zero effect along the entire optimizer path.
- The JSON reports nominal example and ordinary random batch $R^2$ at the minimizer.
  Random batches of size $b$ have nominal signal variance $a^2/b$. The residual variance
  is $\sigma^2/b$ for iid and $\sigma^2(N-b)/(b(N-1))$ for fixed buffer mean.
  The oracle per-layout ratio substitutes the empirical variance of the batch feature means
  scaled by $a^2$. The measured per-replicate $R^2$ is $1-\mathrm{SSE}/\mathrm{TSS}$ with
  coordinate-wise centering of the realized offsets and of their oracle residuals. It can be
  negative in finite samples. Zero observed variation gives JSON null.
- $x$ is in parameter units and gradients are in objective units per parameter unit.
  Endpoint excess loss uses objective units and slow-coordinate variance uses squared
  parameter units. The spectral power uses squared gradient units. The synthetic scale
  is arbitrary.

## Pairing and estimands

- Four arms share immutable packed batches. Blue minimizes absolute cumulative imbalance
  against the buffer's feature mean, red maximizes the same score, the matched random
  arm permutes those batch IDs uniformly, and shuffled-feature blue permutes the batch
  feature sums before choosing the order. These three greedy schedules break ties using
  one independently sampled priority order per buffer.
- Ordinary random construction allocates the same example IDs to freshly randomized
  batches. Stratification spreads shuffled members of each cluster round robin over
  batches, then randomizes batch order. Per-buffer exposure, unordered membership,
  and ordered membership have separate digests. Each outcome also has a fixed-probe
  gradient digest in canonical batch ID order.
- Momentum uses $m_t=\beta_1 m_{t-1}+g_t$ and $x_t=x_{t-1}-\eta m_t$.
  Adam uses bias-corrected first and second moments, with epsilon outside the square root.
  Every arm starts from the same scalar displacement broadcast to all coordinates and zero
  optimizer state. One path consumes all buffers in sequence, carrying optimizer state
  across their boundaries.
- The exact momentum predictor conditions on the public labels, batch IDs and schedules.
  It propagates the finite impulse response backward using each batch's known curvature.
  Distinct disjoint batches in the same fixed-mean buffer have conditional covariance
  $-\sigma^2/(N-1)$ per coordinate. The impulse calculation includes these cross-time
  entries, with zero covariance across buffers. Conditional mean includes the
  schedule's deterministic offsets. Expected excess loss combines squared mean and
  variance for each coordinate. Adam estimates the same conditional moments using
  independent Monte Carlo draws. The synthetic law and curvature parameters are oracle-known.
- One seed defines one instance. Each predictor or outcome replicate draws one residual field
  shared across all six arms. Predictor and outcome fields use separate seed namespaces.
  Replicate indices align the arms for paired uncertainty. The mean loss and sample
  variance of terminal coordinate 0 estimate moments within an instance. Replicates,
  time steps and buffers belong to that instance.
- Fixed-probe spectra use one demeaned DFT per buffer at the common frozen parameter.
  The one-sided Parseval convention doubles interior bins, counts Nyquist once and
  excludes DC. Weights are $H_{jj}/\mathrm{tr}(H)$ in all arms. The default inclusive
  band spans 16–128 optimizer steps. Buffers must span at least the maximum period and
  contain a nonzero bin in-band. The result retains band and full nonzero power per
  buffer and per outcome. A fractional reduction is $1-\mathrm{arm}/\mathrm{reference}$
  using the same-batch random arm and the reported per-instance means or variances.
  Zero denominators give JSON null.

## Cost and sealing

The single timing used 64 examples, 16 steps, two coordinates and four draws in each
of the Adam streams, for 768 optimizer updates across six arms. It took 0.11 s CLI wall
time, 0.08 s user plus 0.01 s system CPU, and 38,144 KiB peak RSS. Cell internals took
18.59 ms wall and 17.49 ms CPU. Setup, prediction and measurement took 5.58, 4.60 and
7.98 ms wall, respectively. This timing characterizes the tiny fixture.

For budget planning, Adam optimizer work scales with six arms times the horizon times the sum
of both replicate counts. Exact momentum replaces predictor paths with one backward pass per
arm. Greedy scheduling scans remaining batches at each position. Residual generation and batch
gathering scale with example count times dimension per replicate, and spectra add a DFT per
coordinate, buffer and arm. A later development timing on the sealed-size shapes can price
the intended replicate counts.

The later manifest must freeze independent instance seeds and any reuse across cells,
the shape and parameter grid, residual law, cluster curvature contrast, initial point, optimizer
settings, fixed probe, spectral band and coordinate weights, and predictor and measurement
replication. It must also freeze positive and null families, pairing, aggregation, prediction
error and zero-denominator policy, instance-based uncertainty, failure handling, stopping
rules and compute budget before confirmation.
