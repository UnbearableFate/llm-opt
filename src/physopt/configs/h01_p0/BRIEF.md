# H01-P0 dual-clock regression brief (for the researcher who runs it)

Pure CPU numpy (FP64); nothing touches the GPU. Run from the root of this worktree at the sealed commit with a clean
tree. OUT is a fresh directory per attempt under the NFS runs root, outside the repository; every stage refuses to
overwrite existing results and the command stops at the first failure, so nothing is summarized or copied from a
failed attempt. Design and decision rule: `src/physopt/configs/h01_p0/arms.yaml`; plan
`research/work/T-0025/plan.md` on branch sr/T-0025 (`git show sr/T-0025:research/work/T-0025/plan.md`).

```bash
set -euo pipefail
test -z "$(git status --porcelain)"    # clean tree, else stop
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SHA=$(git rev-parse --short HEAD)
OUT=$(mktemp -d /home/yu/workspace/llm-opt-runs/h01-p0-$SHA-XXXXXX)
uv run --frozen python -m physopt.p0.h01.run all --out "$OUT" --workers 4 2>&1 | tee "$OUT/log.txt"
D=research/work/T-0030/h01_p0
mkdir -p "$D"
cp "$OUT"/{summary.json,summary.md,selection.json,per_cell.csv,recovery.csv,dev_meta.json,eval_meta.json,log.txt} "$D"/
echo "$OUT" > "$D/OUT.txt"
```

- Expected wall time about 20-25 min with 4 worker processes (about 1.2 CPU hours: dev tuning on 5 seeds, then
  evaluation on 20 seeds, 32 cells each; uniform and skew cells are the slowest, about 1-2.5 min each per stage).
  Do not use more than 4 cores: the machine is shared with H00 work.
- A run that hits a non-finite value is stopped by the code itself (state saved to `OUT/<stage>/<cell>_failures.npz`,
  counted in `*_meta.json` as failed_runs); that is a result, not an infrastructure failure. Report the counts.
- Do not change code, constants, grids, seeds, criteria or tolerances. One retry for an infrastructure crash only,
  in a new OUT (the whole `all` command again); any other failure is a result.
- Register one run per evidence arm of the manifest (F, S, D, SD, U, H, Hp, C_lo, C_hi; seeds 0-19, split
  synthetic). The single `all` command produces all of them (and the dev tuning) in one process tree; register them
  against the same attempt as the manifest allows and say so in the delivery. Commit `research/work/T-0030/h01_p0/`
  (not the npz files under OUT).
- Report `criteria.status` and `criteria.reasons`, then G0, G1 (state), G2, G3, G4 (delta and interval), STEP (state,
  q interval, phi), NOGAIN and DOMINATED with their numbers as they come out, pass or fail; lambda*; the P-cell
  classes for SD vs S (CEL and FE_r); S1 by arrival; S2 shares on the advantage cells; the number of edge lr
  selections and tuning failures; failed runs per stage.

Interpretation limits (state them in the report):
- In P0 the drift is a constant rotation speed, so the measured D is nearly constant within a cell; the drift clock
  therefore acts as a per-cell constant extra forgetting whose size is set by D. P0 cannot separate "measured drift"
  from "a constant discount tuned to the drift level"; G1 (forced discount without drift) is the null check that
  it does not help when nothing drifts.
- The conditional-mean normalization (1/n_e) equals the global one (1/N) whenever an active expert receives all N
  samples, i.e. in every burst cell; G4 therefore tests it only in the skew cells, where n varies between 40 and 8.
- U (Excitation Phi_PS) multiplies the active expert's update by 4 in burst arrival and by 1 in uniform arrival;
  with lr tuned per cell it is close to F at a different lr.
- FE_r reads one expert (the last active one) at one step in burst cells; FE_all (reported) is dominated by the
  idle experts' drift, which no arm acts on.
