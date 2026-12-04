#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
scratch=$(mktemp -d /home/yu/workspace/llm-opt-runs/tmp/T-0098-test.XXXXXXXX)
trap 'python3 -c "import shutil,sys; shutil.rmtree(sys.argv[1])" "$scratch"' EXIT
export TMPDIR="$scratch" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
export PHYSOPT_DATA_ROOT=/home/yu/workspace/llm-opt-data
export H06_PYTHON=/home/yu/workspace/llm-opt/.venv/bin/python
"$H06_PYTHON" -B - <<'PY'
import yaml
from pathlib import Path
m=yaml.safe_load(Path("research/work/T-0098/arms.yaml").read_text())
assert [(a["name"], a["seeds"], a["split"], a["config"]) for a in m["arms"]] == [
    (f"parent{i}", [700100+i], "dev", dict(parent_index=i, init_seed=700100+i, data_seed=710100+i))
    for i in range(1,6)
]
assert m["limits"]["train_tokens_per_job"] == (6103+2*1781+2*(181+256))*16384
assert m["limits"]["score_tokens_per_job"] == 18*(980+978)*1024
assert m["limits"]["total_node_seconds"] == 5*2100
assert m["protocol"]["lower_bound_strictly_above"] == 0.00002
PY
bash research/work/h06-replication/test.sh
