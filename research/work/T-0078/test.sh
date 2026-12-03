#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PYTHONPATH=src CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
scratch=$(mktemp -d /home/yu/workspace/llm-opt-runs/tmp/T-0078-design.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
/home/yu/workspace/llm-opt/.venv/bin/python -B - <<'PY'
import json
from collections import Counter
from pathlib import Path
import yaml
from physopt.experiments.h07_a.study import config, fixture
from physopt.experiments.h07_a.system import STRATA

arm, = yaml.safe_load(Path("research/work/T-0078/arms.yaml").read_text())["arms"]
cfg = config(json.loads(Path(arm["config"]["input"]).read_text()))
assert cfg.stage == arm["config"]["stage"] == "development"
assert cfg.groups == arm["config"]["groups"] == {"fit": 64, "tune": 32, "score": 32}
assert (cfg.probes, cfg.probe_sd, cfg.gap_tolerance) == tuple(arm["config"][k] for k in ("probes", "probe_sd", "gap_tolerance"))
assert Counter((i.family, i.setting) for i in cfg.instances) == {(f, s): 2 for f in STRATA for s in STRATA[f]}
assert {i.seed for i in cfg.instances} == set(range(arm["seeds"][0], arm["seeds"][0]+18))
assert {i.seed for i in cfg.instances}.isdisjoint(i.seed for i in fixture().instances)
print("Development manifest validated: 18 independent IDs, nine settings, fixed group and probe counts")
PY
bash -n research/work/T-0078/run.sh
bash research/work/T-0077/test.sh
