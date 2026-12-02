#!/usr/bin/env bash
set -euo pipefail
parent=/home/yu/workspace/llm-opt-runs/tmp
mkdir -p "$parent"
TMPDIR=$(mktemp -d "$parent/T-0069.XXXXXXXX")
export TMPDIR
trap 'rm -rf -- "$TMPDIR"' EXIT
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src PYTEST_ADDOPTS=
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
python_bin=/home/yu/workspace/llm-opt/.venv/bin/python
case "${1:-}" in
  test) "$python_bin" -B -m pytest -q -ra -p no:cacheprovider --basetemp="$TMPDIR/pytest" tests/n3_p0 ;;
  analyze) timeout -k 2 900 "$python_bin" -B -m physopt.experiments.n3_p0.heldout "$@" ;;
  run) "$python_bin" -B -m physopt.experiments.n3_p0.heldout "$@" ;;
  *) exit 2 ;;
esac
