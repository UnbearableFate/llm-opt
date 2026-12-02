#!/bin/bash
# E-0018 (H08-P1 experiment A): one R5 prefix arm on a Miyabi GH200 node, called from the rl job wrapper
# (`rl compute steps --attempt ATT` prints it) after it has entered the staged, read-only source.
#   usage: bash ops/miyabi_h08_r5.sh r5_cal|r5_hold
#   needs: run_dir (outputs, set by the wrapper), SR_ATTEMPT_ID, SR_SPEC_DIGEST
# Writes $run_dir/runs/<physopt run>/ (checkpoints, metrics, observer arrays) and $run_dir/manifest.json.
set -uo pipefail
arm="${1:?r5_cal or r5_hold}"
case "$arm" in r5_cal) seed=1 ;; r5_hold) seed=2 ;; *) echo "unknown arm $arm" >&2; exit 2 ;; esac
: "${run_dir:?}" "${SR_ATTEMPT_ID:?}" "${SR_SPEC_DIGEST:?}"
ws=/work/xg24i002/x10041/llm-opt
config="src/physopt/configs/p1_h08/${arm}_gh200.yaml"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/modules.sh; fi
module load nvidia/25.9 nv-hpcx/25.9
lock_id="$(git rev-parse --short=12 HEAD:uv.lock)"
python="$ws/envs/$lock_id-cu130/bin/python"
[ -x "$python" ] || { echo "missing frozen environment $python" >&2; exit 2; }
export PYTHONPATH="$PWD/src:$PWD/vendor/muon-moe-routing/code"
# data manifest named by the resolved RunSpec; host data root <ws>/data/<first 12 hex of its fingerprint>
read -r data_manifest data_version data_fp < <("$python" -c '
import sys
from physopt.experiments.runspec import load_runspec
from physopt.data.manifest import fingerprint, load_manifest
path = load_runspec(sys.argv[1]).data.manifest
m = load_manifest(path)
print(path, m["version"], fingerprint(m)[:12])' "$config") || exit 1
export PHYSOPT_DATA_ROOT="$ws/data/$data_fp"
export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$run_dir/tmp/inductor" "$run_dir/runs"
export TMPDIR="$run_dir/tmp" TORCHINDUCTOR_CACHE_DIR="$run_dir/tmp/inductor"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$run_dir/gpu.csv" || exit 1
"$python" -m physopt.experiments.h08_p1a check-data "$data_manifest" || exit 1
"$python" -m physopt.cli run --config "$config" --runs-root "$run_dir/runs" --ledger "$run_dir/runs/ledger.jsonl" || exit 1
rm -rf "$run_dir/tmp"
"$python" - "$run_dir" "$arm" "$seed" "$config" "$data_version" <<'PY' || exit 1
import glob, hashlib, json, os, platform, sys

import torch

from physopt.optim.h08_windows import load_observer

rd, arm, seed, config, data_version = sys.argv[1:6]
runs = sorted(glob.glob(os.path.join(rd, "runs", "2*")))
assert len(runs) == 1, runs
run = runs[0]
man = json.load(open(os.path.join(run, "manifest.json")))
rows = [r for r in map(json.loads, open(os.path.join(run, "metrics.jsonl"))) if "loss" in r]
cost = json.load(open(os.path.join(run, "cost.json")))
tokens = cost["tokens"]
exit_reason = man.get("exit_reason") or (man.get("result") or {}).get("exit_reason")
successful_steps = tokens["successful_steps"]
committed_main_tokens = tokens["committed_main_tokens"]
if (exit_reason, successful_steps, committed_main_tokens) != ("steps_reached", 6103, 99991552):
    sys.exit(f"incomplete {arm}: exit={exit_reason}, steps={successful_steps}, tokens={committed_main_tokens}")

steps = load_observer([run]).steps
if (len(steps), steps[0], steps[-1]) != (6103, 0, 6102):
    sys.exit(f"incomplete {arm}: {len(steps)} observer rows span updates {steps[0]}..{steps[-1]}")


def digest(p):
    h = hashlib.blake2b(digest_size=32)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return "blake2b:" + h.hexdigest()


small = [os.path.join(run, n) for n in ("manifest.json", "metrics.jsonl", "cost.json", "summary.md", "events.jsonl")]
small += sorted(glob.glob(os.path.join(run, "observer", "*")))
arts = [{"uri": "miyabi:" + p, "digest": digest(p)} for p in small if os.path.exists(p)]
arts += [{"uri": "miyabi:" + p} for p in sorted(glob.glob(os.path.join(run, "checkpoints", "*")))]
out = {
    "status": "complete",
    "commit": os.popen("git rev-parse HEAD").read().strip(),
    "arm": arm,
    "seed": int(seed),
    "split": "text.train",
    "config": {"config": config, "data": data_version},
    "metrics": {
        "exit_reason": exit_reason,
        "successful_steps": successful_steps,
        "committed_main_tokens": committed_main_tokens,
        "observer_updates": len(steps),
        "observer_first_update": int(steps[0]),
        "observer_last_update": int(steps[-1]),
        "final_logged_step": rows[-1].get("step") if rows else None,
        "final_loss": rows[-1].get("loss") if rows else None,
        "gpu_seconds": cost.get("gpu_seconds"),
        "run_dir": run,
    },
    "artifacts": arts,
    "environment": {"python_prefix": sys.prefix, "torch": torch.__version__, "cuda": torch.version.cuda,
                    "machine": platform.machine()},
    "attempt_id": os.environ["SR_ATTEMPT_ID"],
    "spec_digest": os.environ["SR_SPEC_DIGEST"],
}
json.dump(out, open(os.path.join(rd, "manifest.json.part"), "w"), indent=1)
os.replace(os.path.join(rd, "manifest.json.part"), os.path.join(rd, "manifest.json"))
print("manifest written", out["metrics"])
PY
