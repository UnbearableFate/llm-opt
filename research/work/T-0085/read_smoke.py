"""Read the RES-0360 smoke checkpoint on CPU and verify its recorded contents."""

import json
import sys
from pathlib import Path

from physopt.runtime.checkpoint import (
    file_digest,
    load_rank_state,
    load_tensors,
    read_manifest,
    tensor_digest,
)
from physopt.runtime.clock import rng_digests


def verify(directory):
    manifest = read_manifest(directory)
    for name, spec in manifest["files"].items():
        path = directory / name
        if path.stat().st_size != spec["size"] or file_digest(path) != spec["blake2b"]:
            raise ValueError(f"File mismatch: {name}")
    tensors = load_tensors(directory)
    for name, tensor in tensors.items():
        if tensor_digest(tensor) != manifest["tensors"][name]["blake2b"]:
            raise ValueError(f"Tensor mismatch: {name}")
    step = manifest["clock"]["successful_steps"]
    for param in manifest["params"]:
        prefix = "opt/" + param["name"]
        for slot in ("exp_avg", "exp_avg_sq"):
            if list(tensors[f"{prefix}/{slot}"].shape) != param["shape"]:
                raise ValueError(f"AdamW shape mismatch: {prefix}/{slot}")
        if tensors[f"{prefix}/step"].item() != step:
            raise ValueError(f"AdamW counter mismatch: {prefix}")
    rank = load_rank_state(directory, 0)
    expected = manifest["rank_state"]["0"]
    if rank["data_cursor"] != expected["data_cursor"] or rank["data_cursor"]["step"] != step:
        raise ValueError("Rank cursor mismatch")
    if rng_digests(rank["rng"]) != expected["rng"]:
        raise ValueError("Rank RNG mismatch")
    if step != 100 or manifest["state_digest"] != "442573b62bbfdbc4d292fcb410b53720":
        raise ValueError("Expected RES-0360 smoke state")
    return {
        "checkpoint": str(directory),
        "step": step,
        "state_digest": manifest["state_digest"],
        "files_verified": len(manifest["files"]),
        "replicated_tensors_verified": len(tensors),
        "adamw_parameter_triplets": len(manifest["params"]),
        "rng_digests_verified": sorted(expected["rng"]),
        "cursor_step": rank["data_cursor"]["step"],
    }


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
