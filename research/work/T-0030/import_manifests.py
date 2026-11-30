# Builds the 180 per-(arm, seed) result manifests imported with `rl run import-result` for T-0030/E-0012.
# Reads OUT/eval/*.npz + OUT/selection.json at the dev-selected lr (no new computation); usage: python -I mk_manifests.py <dir with manifests/>.
# Cross-check: pooled SD/S ratios rebuilt from the manifests = 0.930 (CEL), 0.384 (FE_r), as in summary.md.
import json, sys, math
from pathlib import Path
import numpy as np, yaml
sys.path.insert(0, "/home/yu/workspace/llm-opt-worktrees/T-0030/src")
from physopt.p0.h01 import run as R

OUT = Path("/home/yu/workspace/llm-opt-runs/h01-p0-ad64d6c-t59T1U")
SC = Path(sys.argv[1])
D = "research/work/T-0030/h01_p0"
COMMIT = "ad64d6c0697b4ac8b035a29788d1e95871e95841"
arms_yaml = yaml.safe_load(open("src/physopt/configs/h01_p0/arms.yaml"))
cfg = {a["name"]: a["config"] for a in arms_yaml["arms"]}
sel = json.loads((OUT / "selection.json").read_text())
cells = R.all_cells()
pkeys = {c.key for c in R.p_cells()}
z = {c.key: R.load(OUT, "eval", c.key) for c in cells}
assert all(list(z[k]["seeds"]) == list(range(20)) for k in z)
n = 0
for arm in cfg:
    for si, seed in enumerate(range(20)):
        m = {"lam_star": float(sel["lam"])}
        lc, lf, lcp, lfp = [], [], [], []
        for c in cells:
            if arm not in set(z[c.key]["arm"].tolist()):
                continue
            cel = float(R.arm_values(z[c.key], sel["lr_index"][c.key], arm, "cel")[si])
            fer = float(R.arm_values(z[c.key], sel["lr_index"][c.key], arm, "fe_r")[si])
            assert math.isfinite(cel) and math.isfinite(fer), (arm, seed, c.key)
            m[f"cel/{c.key}"] = cel
            m[f"fe_r/{c.key}"] = fer
            lc.append(math.log(cel)); lf.append(math.log(fer))
            if c.key in pkeys:
                lcp.append(math.log(cel)); lfp.append(math.log(fer))
        m["cel_gm_all_cells"] = math.exp(np.mean(lc))
        m["fe_r_gm_all_cells"] = math.exp(np.mean(lf))
        if lcp:
            assert len(lcp) == 12
            m["cel_gm_P"] = math.exp(np.mean(lcp))
            m["fe_r_gm_P"] = math.exp(np.mean(lfp))
        man = {"status": "complete", "arm": arm, "seed": seed, "commit": COMMIT,
               "config": cfg[arm], "split": "synthetic", "metrics": m,
               "artifacts": [{"path": f"{D}/summary.json"}, {"path": f"{D}/per_cell.csv"},
                             {"path": f"{D}/selection.json"}, {"path": f"{D}/eval_meta.json"}]}
        (SC / "manifests" / f"{arm}_s{seed}.json").write_text(json.dumps(man, indent=1))
        n += 1
print("wrote", n)
