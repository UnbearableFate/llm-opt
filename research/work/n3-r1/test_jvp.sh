#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."

parent=/home/yu/workspace/llm-opt-runs/tmp
mkdir -p "$parent"
export TMPDIR
TMPDIR=$(mktemp -d "$parent/T-0073-test.XXXXXXXX")
trap 'rm -rf -- "$TMPDIR"' EXIT
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS=
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=
python_bin=${T0073_PYTHON:-/home/yu/workspace/llm-opt/.venv/bin/python}
checkpoints=${T0073_R1_CHECKPOINTS:-/home/yu/workspace/llm-opt-runs/p1-shared/R1/20261202T035859-p1-prefix-r1-18a50f4a-3834/checkpoints}

timeout 90 "$python_bin" -B -m pytest -q -p no:cacheprovider --basetemp "$TMPDIR/pytest" tests/n3_r1
for step in 6104 12207; do
    checkpoint=$(printf '%s/step-%06d' "$checkpoints" "$step")
    shape=(--grid first --directions 1 --direction-mode serial)
    if [[ "$step" == 12207 ]]; then
        shape=(--grid pair --directions 2 --direction-mode vmap)
    fi
    /usr/bin/time -f "R1 step $step process wall=%e s user=%U s sys=%S s" \
        timeout 150 "$python_bin" -B -m physopt.experiments.n3_r1 \
        --checkpoint "$checkpoint" --step "$step" --device cpu "${shape[@]}" \
        --sequences 1 --output "$TMPDIR/check-$step"
done

"$python_bin" -B - "$TMPDIR" <<'PY'
import json
import math
import sys
from pathlib import Path

import numpy as np

for step in (6104, 12207):
    root = Path(sys.argv[1]) / f"check-{step}"
    report = json.loads((root / "report.json").read_text())
    assert report["status"] == "complete", report
    ref = report["ordinary_sdpa_agreement"]
    for kind in ("standalone_math", "dual_math"):
        assert ref[kind]["logits_max_abs"] < 1e-3, ref
        assert ref[kind]["sequence_nll_max_abs"] < 1e-5, ref
    warm, measured = map(json.loads, (root / "tiles.jsonl").read_text().splitlines())
    assert warm["phase"] == "warmup" and measured["phase"] == "measured"
    width = 1 if step == 6104 else 2
    assert measured["effective_directional_tokens"] == 1024 * width
    with np.load(root / measured["output"]) as out, np.load(root / warm["output"]) as warm_out:
        ids = {ref["sample_id"], int(out["sample_ids"][0]), int(warm_out["sample_ids"][0])}
        assert len(ids) == 3 and all(sample >> 32 == 1024 for sample in ids)
        assert out["loss_mask"].shape == (1, 1024) and out["loss_mask"].all()
        assert out["direction_indices"].tolist() == list(range(width))
        assert out["derivatives"].shape == (1, width) and np.isfinite(out["derivatives"]).all()
        assert math.isfinite(out["mean_nll"].item())
    print(json.dumps({
        "step": step, "resolved_config": report["resolved_config"],
        "setup_seconds": report["setup_seconds"], "wall_seconds": report["wall_seconds"],
        "process_cpu_seconds": report["process_cpu_seconds"], "measured": measured,
        "ordinary_sdpa_agreement": ref, "output_blake2b_128": report["output_blake2b_128"],
    }), flush=True)
PY
