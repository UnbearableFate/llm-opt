# H05-P0 run brief (E-0007, for the researcher who runs it)

Pure CPU numpy; nothing touches the GPU. Run from the repository root of this worktree at the sealed commit with
a clean tree. OUT is a fresh directory per attempt outside the repository. `run` refuses to overwrite a cell
result; the sequence stops at the first failure, so nothing is summarized or copied from a failed attempt.

```bash
set -euo pipefail
test -z "$(git status --porcelain)"    # clean tree, else stop
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SHA=$(git rev-parse --short HEAD)
mkdir -p /home/yu/workspace/llm-opt-runs
OUT=$(mktemp -d /home/yu/workspace/llm-opt-runs/h05-p0-$SHA-XXXXXX)
for s in main iso n2 n3; do
  uv run --frozen python -m physopt.p0.h05.run run --set "$s" --out "$OUT" --workers 3
done
uv run --frozen python -m physopt.p0.h05.run summarize --out "$OUT"
mkdir -p research/work/T-0020/e7
cp "$OUT"/summary.json "$OUT"/summary.md "$OUT"/per_cell.csv.gz "$OUT"/runs.csv.gz research/work/T-0020/e7/
echo "$OUT" > research/work/T-0020/e7/OUT.txt
```

- At most 3 cores (`--workers 3`, one thread each): the machine is shared with H00 and other P0 work.
  Expected about 10 minutes wall in total (main is most of it).
- Do not change code, constants, criteria, seeds or tolerances. One retry for an infrastructure crash only, in a
  new OUT (all four sets again); any other failure is a result.
- Register one run per set (main, iso, n2, n3; seeds 0-19 = instance index per cell, split none). Commit
  research/work/T-0020/e7/ (not the per-cell json files).
- Report in the delivery: the printed verdict (status of the primary arm est_doc and of each pulse arm with its
  kappas_with_S, n2/n3 qualified counts, execution shares and refusal rates), the summary.md tables (rejection
  reasons per set and arm; context arms; descriptive S_fixed counts), and the S-cells, as they come out, pass
  or fail.

Interpretation limits (state them in the report): `open` relaxes the doc's cap and transient gate and uses the
lowest controllability check; it is a mechanism probe, not the doc's algorithm. `doc_cur` is the stricter cap
reading (current norm only), reported beside the primary `doc`. S_fixed is descriptive, not part of the rule. Anderson is uncapped. Only the
fixed-preconditioner momentum stage is run here; Adam's second moment is a later step.
