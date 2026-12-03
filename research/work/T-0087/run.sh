#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
out=${1:?new absolute output directory required}
[[ "$out" == /* ]] || exit 2
mkdir -- "$out"
launcher=research/work/h06-momentum/cpu.sh
unset PYTHONOPTIMIZE
bash "$launcher" -m physopt.experiments.h06_momentum --seed 87 --out "$out/raw.jsonl"
bash "$launcher" research/work/T-0087/check_trace.py --seed 87 "$out/raw.jsonl" > "$out/summary.json"
