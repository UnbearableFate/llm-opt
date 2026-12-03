#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
output=${1:?new absolute run directory required}
if [[ $output != /* ]]; then
    printf 'Use an absolute run directory.\n' >&2
    exit 2
fi
mkdir -- "$output"

scratch_root=/home/yu/workspace/llm-opt-runs/tmp
mkdir -p "$scratch_root"
scratch=$(mktemp -d "$scratch_root/E-0033.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src
python=/home/yu/workspace/llm-opt/.venv/bin/python
core=$("$python" -B -c 'import os; print(min(os.sched_getaffinity(0)))')
cap_seconds=720

cp src/physopt/configs/n9_extensions/arms.yaml uv.lock "$output"
taskset -c "$core" "$python" -B research/work/T-0084/record_inputs.py "$output" "$cap_seconds"

status=0
/usr/bin/time -v -o "$output/time.log" timeout --verbose --signal=KILL "$cap_seconds" \
    taskset -c "$core" "$python" -B research/work/T-0084/run.py "$output/cases" \
    >"$output/stdout.log" 2>"$output/stderr.log" || status=$?
printf '%s\n' "$status" >"$output/exit_status.txt"
if ((status == 128 + 9)); then
    # After a group kill timeout can die before it reaps the workload.
    printf 'cpu_time=unavailable\npeak_rss=unavailable\none_core_upper_bound_cpu_seconds=%s\n' \
        "$cap_seconds" >"$output/metering_status.txt"
else
    printf 'cpu_time=time.log\npeak_rss=time.log\n' >"$output/metering_status.txt"
fi
(
    cd "$output"
    shopt -s nullglob
    sha256sum -- arms.yaml uv.lock provenance.json resolved-inputs.json time.log \
        stdout.log stderr.log exit_status.txt metering_status.txt cases/*.json >SHA256SUMS
)
exit "$status"
