#!/usr/bin/env bash
set -eu
cd "$(git rev-parse --show-toplevel)"
parent=/home/yu/workspace/llm-opt-runs/tmp
mkdir -p "$parent"
export TMPDIR
TMPDIR=$(mktemp -d "$parent/T-0061-test.XXXXXXXX")
trap 'rm -rf -- "$TMPDIR"' EXIT
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src PYTEST_ADDOPTS=
timeout 600 /home/yu/workspace/llm-opt/.venv/bin/python -B -m pytest -q -ra -p no:cacheprovider tests/n1_valley
