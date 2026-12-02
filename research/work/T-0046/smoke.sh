#!/usr/bin/env bash
# Run the five real-model trial arms from the repository root on an idle local L4.
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: $0 R4_CHECKPOINT NEW_OUTPUT_DIR SMOOTH_RESEARCH_RL" >&2
    exit 2
fi
parent=$1
root=$2
rl=$3
test -s "$parent/manifest.json"
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
    echo "The local GPU is occupied" >&2
    exit 78
fi
repo=$(git rev-parse --show-toplevel)
commit=$(git rev-parse HEAD)
stamp=$(basename "$root")
mkdir "$root"
mkdir "$root/configs"
export PHYSOPT_LEDGER="$root/ledger.jsonl"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2

for arm in ctrl extra rand fast slow; do
    printf '\n%s smoke starts at %s\n' "$arm" "$(date -u +%FT%TZ)"
    config="$root/configs/$arm.yaml"
    cat > "$config" <<EOF
extends: $repo/src/physopt/configs/h06_p1/$arm.yaml
smoke: true
steps: 48
refresh_every: 2
checkpoint_steps: [20, 48]
EOF
    uv run --frozen python - "$config" "$root/configs/$arm.json" <<'PY'
import json
import sys
from dataclasses import asdict
from pathlib import Path

from physopt.experiments.h06_p1_runner import ForkSpec

Path(sys.argv[2]).write_text(json.dumps(asdict(ForkSpec.load(Path(sys.argv[1])))))
PY
    registered=$("$rl" run register --task T-0046 --request-id "$stamp-$arm" \
        --arm "$arm" --seed 0 --commit "$commit" --resource local \
        --trial --split dev --config "@$root/configs/$arm.json" --minutes 3)
    printf '%s\n' "$registered"
    attempt=$(rg -o 'ATT-[0-9]+-[0-9]+' <<<"$registered" | head -1)
    extra=()
    if [[ "$arm" == extra ]]; then
        extra=(--match-control "$root/ctrl")
    fi
    uv run --frozen python -m physopt.experiments.h06_p1 run --config "$config" \
        --parent "$parent" --out "$root/$arm" "${extra[@]}" > "$root/$arm.log" 2>&1 &
    pid=$!
    "$rl" run record --attempt "$attempt" --state running --source local-shell \
        --exec-kind local_process --exec-namespace "$(hostname)" --exec-id "$pid"
    if wait "$pid"; then
        outcome=success
    else
        outcome=failed
    fi
    "$rl" run record --attempt "$attempt" --state ended --outcome "$outcome" --source local-shell
    if [[ "$outcome" == failed ]]; then
        tail -60 "$root/$arm.log"
        exit 1
    fi
done

uv run --frozen python - "$root" <<'PY'
import json
import sys
from pathlib import Path

from physopt.experiments.evidence import read_jsonl
from physopt.experiments.h06_p1 import summarize
from physopt.experiments.h06_p1_runner import ARMS

root = Path(sys.argv[1])
# Exercise the summary and pairing checks with a smoke-only threshold.
paired = summarize([root / arm for arm in ARMS], target=0)
report = {"sample_sequence_digest": paired["sample_sequence_digest"], "arms": {}}
for arm in ARMS:
    steps = read_jsonl(root / arm / "metrics.jsonl")
    totals = json.loads((root / arm / "result.json").read_text())
    if totals["committed_main_tokens"] != 48 * 16384:
        raise SystemExit(f"{arm}: unexpected main token count")
    if any(row["delta_norm"] and not row["delta_lambda"] for row in steps):
        raise SystemExit(f"{arm}: displacement outside the ramp")
    displacements = sum(row["delta_norm"] > 0 for row in steps)
    if bool(displacements) != (arm in ("ctrl", "rand")):
        raise SystemExit(f"{arm}: unexpected number of control displacements")
    refresh = []
    for row in steps:
        info = row["refresh"]
        if info:
            if info["disable_reason"] is not None or not 0 < info["products"] == info["rank"] <= 8:
                raise SystemExit(f"{arm}: invalid refresh at step {row['step']}")
            refresh.append({
                "step": row["step"],
                "products": info["products"],
                "h_s": row["times_s"]["h"],
                "ggn_s": row["times_s"]["ggn"],
                "solve_s": row["times_s"]["solve"],
                "derivative_units": info["units"],
                "peak_allocated": row["peaks"]["max_allocated"],
            })
        elif row["extra_updates"]:
            refresh.append({
                "step": row["step"],
                "extra_updates": row["extra_updates"],
                "extra_updates_s": row["times_s"]["extra_updates"],
                "peak_allocated": row["peaks"]["max_allocated"],
            })
    expected = [21, 23, 25] if arm in ("ctrl", "extra", "rand") else []
    if [row["step"] for row in refresh] != expected:
        raise SystemExit(f"{arm}: unexpected refresh steps")
    committed = totals["committed_main_tokens"]
    report["arms"][arm] = {
        "main_tokens": committed,
        "overall_main_tokens_per_s": committed / totals["wall_seconds"],
        "main_step_tokens_per_s": committed / totals["times_s"]["main"],
        "wall_seconds": totals["wall_seconds"],
        "peaks_bytes": totals["peaks"],
        "control_units": totals["control_units"],
        "extra_units": totals["extra_units"],
        "ctrl_overhead_over_extra": totals["ctrl_overhead_over_extra"],
        "displacements": displacements,
        "refreshes": refresh,
    }
report["wall_seconds_sum"] = sum(arm["wall_seconds"] for arm in report["arms"].values())
(root / "smoke-report.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
PY
