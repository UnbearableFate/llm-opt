"""Shared setup for the driver tests (CPU, gloo; one GPU smoke that runs when CUDA is present)."""

import os
import sys
from pathlib import Path

# Fixed small thread count: fast on the tiny models and reproducible across processes (CPU bit-for-bit
# comparisons depend on it). Set before torch is imported anywhere; subprocesses and spawned ranks inherit it.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

# the MoE tests' gloo multi-rank launcher (``run_ranks``) and tiny-model factories are reused as they are
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "moe"))

import pytest
import torch

torch.set_num_threads(2)


@pytest.fixture(autouse=True)
def isolated_runs_root(tmp_path, monkeypatch):
    """Nothing in these tests may touch the real runs root or ledger."""
    monkeypatch.setenv("PHYSOPT_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.delenv("PHYSOPT_LEDGER", raising=False)
    return tmp_path / "runs"
