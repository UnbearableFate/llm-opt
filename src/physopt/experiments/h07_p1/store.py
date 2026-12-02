"""Fixed bases on disk: ``.npy`` (``D x r`` FP32, row-major) with a recorded blake2b digest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from physopt.runtime.checkpoint import file_digest


def save_basis(path: Path, basis: torch.Tensor) -> str:
    """Write ``basis`` (``D x r``) to ``path`` atomically; return the file digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:
        np.save(f, basis.detach().contiguous().cpu().numpy(), allow_pickle=False)
    tmp.replace(path)
    return file_digest(path)


def load_basis(
    path: Path, device: torch.device | str, *, expected_digest: str | None = None
) -> torch.Tensor:
    """Read a basis onto ``device``; check the digest first when one is given."""
    if expected_digest is not None and file_digest(path) != expected_digest:
        raise ValueError(f"{path}: digest differs from the recorded {expected_digest}")
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.dtype != np.float32 or array.ndim != 2:
        raise ValueError(f"{path}: expected a float32 matrix, found {array.dtype} {array.shape}")
    out = torch.empty(array.shape, dtype=torch.float32, device=device)
    for a in range(0, array.shape[0], 1 << 20):  # row chunks: no second host copy of the file
        out[a : a + (1 << 20)].copy_(torch.from_numpy(np.array(array[a : a + (1 << 20)])))
    return out
