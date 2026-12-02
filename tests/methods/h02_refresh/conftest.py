"""Shared fixtures for the H02-P1 tests (CPU always; CUDA cases run when a GPU exists)."""

import os

# fixed small thread count: fast on the tiny models and reproducible. Set before torch is imported.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import pytest
import torch

torch.set_num_threads(2)

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device"),
    ),
]


@pytest.fixture(autouse=True)
def isolated_runs_root(tmp_path, monkeypatch):
    """Nothing in these tests may touch the real runs root or ledger."""
    monkeypatch.setenv("PHYSOPT_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.delenv("PHYSOPT_LEDGER", raising=False)
    return tmp_path / "runs"
