#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../.." && pwd)
python=${S0_PYTHON:-/home/yu/workspace/llm-opt/.venv/bin/python}
allowed=$(taskset -pc "$$")
cpu=${allowed##* }
cpu=${cpu%%[,-]*}
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec /usr/bin/time -f 'S0 resources: user=%U s system=%S s elapsed=%e s peak_RSS=%M KiB' \
    taskset -c "$cpu" "$python" "$here/audit.py" "$@"
