"""Time a bounded prefix of the R1 sequence x direction grid."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
import transformers

from physopt.data.dataset import SampleReader, SequenceDataset
from physopt.data.manifest import data_root, default_manifest_path
from physopt.data.runtime_source import FixedTokenSource
from physopt.experiments.n3_r1.jvp import SequenceBatch, SequenceJVP, parameter_layout
from physopt.models.dense import build_dense
from physopt.models.spec import ModelAdapter
from physopt.runtime.checkpoint import file_digest, load_tensors, read_manifest, tensor_digest
from physopt.runtime.dist import apply_determinism

SEQ_LEN = 1024
R1_RUNSPEC_DIGEST = "18a50f4a49818f28244ca0a6c9105d6f"
R1_STATE_DIGESTS = {
    6104: "9420ed57e98ced77e48be01f195abf39",
    12207: "38225e1de9442df3e590234766b73b85",
}
V2_FINGERPRINT = "59c327ffc4cf89970eb88f185a3593469d7af4c53103d20d3f1de41c18917c72"
PILOT_GRID = ((1, 1), (2, 1), (4, 2), (8, 2))
GRIDS = {"first": PILOT_GRID[:1], "pair": ((1, 2),), "pilot": PILOT_GRID,
         "wide4": ((4, 4),), "wide8": ((8, 8),)}
FULL_DIRECTIONAL_TOKENS = 2 * 32_768 * 96 * SEQ_LEN


def load_r1(checkpoint: Path, step: int, device: torch.device):
    """Reconstruct and verify only the model and buffers of the locked R1 checkpoint."""
    manifest = read_manifest(checkpoint)
    if (
        manifest["runspec_digest"] != R1_RUNSPEC_DIGEST
        or manifest["state_digest"] != R1_STATE_DIGESTS[step]
        or manifest["clock"]["successful_steps"] != step
    ):
        raise ValueError(f"{checkpoint} is not the locked R1 checkpoint at step {step}")
    adapter = build_dense("dense_42m", attn_implementation="sdpa")
    buffers = [
        {"name": name, "shape": list(b.shape), "dtype": str(b.dtype)}
        for name, b in adapter.named_buffers()
    ]
    config = json.loads(json.dumps(adapter.model.config.to_dict()))
    if (
        parameter_layout(adapter) != manifest["params"]
        or adapter.shared_map() != manifest["shared_params"]
        or buffers != manifest["buffers"]
        or config != manifest["model_config"]
    ):
        raise ValueError("reconstructed R1 model metadata differs from the checkpoint")

    destinations = {
        **{f"model/{name}": p for name, p in adapter.named_parameters()},
        **{f"buffer/{name}": b for name, b in adapter.named_buffers()},
    }
    with torch.no_grad():
        for name, saved in load_tensors(checkpoint, list(destinations)).items():
            if tensor_digest(saved) != manifest["tensors"][name]["blake2b"]:
                raise ValueError(f"R1 checkpoint tensor digest mismatch for {name}")
            destinations[name].copy_(saved)
    device_adapter = ModelAdapter(adapter.model.eval().to(device))
    if parameter_layout(device_adapter) != manifest["params"]:
        raise ValueError("device move changed the verified R1 tangent layout or aliases")
    return device_adapter, manifest


def r1_inputs(manifest: dict, root: Path, count: int) -> tuple[SampleReader, list[int]]:
    """Read an ordered prefix of R1's train stream immediately after the checkpoint."""
    dataset = SequenceDataset.open(
        domain="text",
        split="train",
        seq_len=SEQ_LEN,
        manifest=default_manifest_path("v2"),
        data_root_dir=root,
    )
    if dataset.fingerprint != V2_FINGERPRINT:
        raise ValueError("unexpected v2 train manifest fingerprint")
    cursor = manifest["rank_state"]["0"]["data_cursor"]
    source = FixedTokenSource(dataset, seed=cursor["seed"], global_batch=cursor["global_batch"])
    if source.fingerprint() != manifest["data_fingerprint"]:
        raise ValueError("R1 checkpoint stream fingerprint differs from the v2 train stream")
    source.load_state_dict(cursor)
    ids = []
    while len(ids) < count:
        ids.extend(source.next_global_batch())
    ids = ids[:count]
    if len(set(ids)) != count:
        raise ValueError("R1 timing windows require distinct train sample IDs")
    return SampleReader([dataset]), ids


def read_batch(reader: SampleReader, ids: list[int]) -> SequenceBatch:
    batch = reader.read(ids)
    if not np.array_equal(batch["sample_id"], ids):
        raise ValueError("R1 sample IDs returned out of order")
    return SequenceBatch(
        *(
            torch.from_numpy(batch[name])
            for name in ("input_ids", "targets", "loss_mask", "sample_id")
        )
    )


class DirectionSource:
    def __init__(self, args: argparse.Namespace, kernel: SequenceJVP) -> None:
        self.seed = args.direction_seed
        self.width = kernel.width
        self.dtype = kernel.dtype
        self.layout = kernel.layout
        self.matrix = None
        if args.direction_matrix is not None:
            self.layout = json.loads(args.direction_layout.read_text())
            kernel.validate_layout(self.layout)
            matrix = np.load(args.direction_matrix, mmap_mode="r", allow_pickle=False)
            if (
                not isinstance(matrix, np.ndarray)
                or matrix.ndim != 2
                or matrix.shape[0] < args.directions
                or matrix.shape[1] != self.width
                or matrix.dtype != np.float32
            ):
                raise ValueError("expected an FP32 .npy matrix with ordered direction rows")
            self.matrix = matrix

    def read(self, start: int, end: int) -> torch.Tensor:
        if self.matrix is not None:
            return torch.from_numpy(self.matrix[start:end].copy())
        rows = torch.empty(end - start, self.width, dtype=self.dtype)
        for index, row in enumerate(rows, start):
            generator = torch.Generator(device="cpu").manual_seed(self.seed + index)
            row.normal_(std=self.width**-0.5, generator=generator)
        return rows


def compare_precision(adapter, kernel: SequenceJVP, directions: torch.Tensor,
                      batch: SequenceBatch) -> dict:
    reference = SequenceJVP(adapter, bf16=False, batch_directions=False)
    expected = reference.project_chunk(batch, directions, layout=kernel.layout).derivatives.double()
    observed = kernel.project_chunk(batch, directions, layout=kernel.layout).derivatives.double()
    error = (observed - expected).abs()
    relative = [float(e / abs(x)) if x != 0 else None
                for e, x in zip(error.flatten(), expected.flatten(), strict=True)]
    norm = expected.norm().item()
    return {"sample_ids": batch.sample_ids.tolist(), "direction_indices": list(range(len(directions))),
            "reference_policy": "FP32 serial, math SDPA, autocast and TF32 disabled",
            "reference": expected.tolist(), "timed_policy_values": observed.tolist(),
            "absolute_error": error.tolist(), "relative_error_row_major": relative,
            "relative_l2_error": error.norm().item() / norm if norm else None}


def _vram(device: torch.device) -> dict | None:
    if device.type == "cpu" or not torch.cuda.is_initialized():
        return None
    return {
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def _write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def time_grid(
    args: argparse.Namespace,
    report: dict,
    kernel: SequenceJVP,
    source: DirectionSource,
    reader: SampleReader,
    warm_ids: list[int],
    sample_ids: list[int],
    grid: list[tuple[int, int]],
    journal,
    digest,
) -> None:
    for sequence_block, direction_block in grid:
        cell_start = perf_counter()
        cell = {
            "sequence_block": sequence_block,
            "direction_block": direction_block,
            "direction_source_seconds": 0.0,
            "warmup_tiles": 0,
            "measured_tiles": 0,
            "measured_tile_seconds": 0.0,
            "measured_component_seconds": dict.fromkeys(
                ("read", "staging", "jvp", "return", "write_and_digest"), 0.0
            ),
            "measured_input_tokens": 0,
            "measured_effective_tokens": 0,
            "distinct_sequences_measured": 0,
            "measured_sequence_direction_pairs": 0,
            "measured_directional_tokens": 0,
            "measured_effective_directional_tokens": 0,
        }
        report["grid"].append(cell)
        for d0 in range(0, args.directions, direction_block):
            d1 = min(d0 + direction_block, args.directions)
            report["active"] = {"phase": "direction_source", "directions": [d0, d1]}
            start = perf_counter()
            directions = source.read(d0, d1)
            direction_seconds = perf_counter() - start
            cell["direction_source_seconds"] += direction_seconds
            windows = [
                ("measured", s, sample_ids[s : s + sequence_block])
                for s in range(0, len(sample_ids), sequence_block)
            ]
            if d0 == 0:
                windows.insert(0, ("warmup", 0, warm_ids[:sequence_block]))
            for phase, s0, ids in windows:
                tile = {
                    "phase": phase,
                    "stage": "read",
                    "sequence_block": sequence_block,
                    "direction_block": direction_block,
                    "directions": [d0, d1],
                    "window": [s0, s0 + len(ids)],
                }
                report["active"] = tile
                tile_start = perf_counter()
                batch = read_batch(reader, ids)
                read_seconds = perf_counter() - tile_start
                tile["stage"] = "project"
                tile["seconds"] = {"read": read_seconds}
                projected = kernel.project_chunk(batch, directions, layout=source.layout)
                return_start = perf_counter()
                tile["stage"] = "write"
                tile["seconds"].update(projected.seconds)
                output = args.output / f"s{sequence_block}-d{direction_block}-{phase}-{s0}-{d0}.npz"
                np.savez(
                    output,
                    sample_ids=projected.sample_ids.numpy(),
                    loss_mask=projected.loss_mask.numpy(),
                    effective_tokens=projected.effective_tokens.numpy(),
                    mean_nll=projected.mean_nll.numpy(),
                    derivatives=projected.derivatives.numpy(),
                    direction_indices=np.arange(d0, d1, dtype=np.int64),
                )
                output_digest = file_digest(output)
                digest.update(bytes.fromhex(output_digest))
                count = projected.loss_mask.numel()
                effective_count = int(projected.effective_tokens.sum())
                width = d1 - d0
                del tile["stage"]
                tile.update(
                    sequences=len(ids),
                    input_tokens=count,
                    effective_tokens=effective_count,
                    directional_tokens=count * width,
                    effective_directional_tokens=effective_count * width,
                    seconds={
                        "read": read_seconds,
                        **projected.seconds,
                        "write_and_digest": perf_counter() - return_start,
                        "wall": perf_counter() - tile_start,
                    },
                    output=output.name,
                    blake2b_128=output_digest,
                )
                journal.write(json.dumps(tile, allow_nan=False) + "\n")
                journal.flush()
                cell[f"{phase}_tiles"] += 1
                if phase == "measured":
                    cell["measured_tile_seconds"] += tile["seconds"]["wall"]
                    for part in cell["measured_component_seconds"]:
                        cell["measured_component_seconds"][part] += tile["seconds"][part]
                    if d0 == 0:
                        cell["distinct_sequences_measured"] += len(ids)
                        cell["measured_input_tokens"] += count
                        cell["measured_effective_tokens"] += effective_count
                    cell["measured_sequence_direction_pairs"] += len(ids) * width
                    cell["measured_directional_tokens"] += tile["directional_tokens"]
                    cell["measured_effective_directional_tokens"] += tile[
                        "effective_directional_tokens"
                    ]
                report["active"] = None
        cell["measured_directional_tokens_per_second"] = (
            cell["measured_directional_tokens"] / cell["measured_tile_seconds"]
        )
        cell["jvp_only_directional_tokens_per_second"] = (
            cell["measured_directional_tokens"] / cell["measured_component_seconds"]["jvp"]
        )
        cell["end_to_end_seconds"] = perf_counter() - cell_start
        cell["vram"] = _vram(kernel.device)
        # PBS can end the process before the invocation-level finalizer runs.
        _write_json(args.output / "report.json", report)
        if kernel.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(kernel.device)


def _args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--step", type=int, choices=R1_STATE_DIGESTS, required=True)
    p.add_argument("--data-root", type=Path, default=data_root())
    p.add_argument("--output", type=Path, required=True, help="new output directory")
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    p.add_argument(
        "--sequences", type=int, default=24, help="measured sequence prefix per grid cell"
    )
    p.add_argument(
        "--directions", type=int, default=2, help="number of ordered directions per cell"
    )
    p.add_argument(
        "--grid",
        choices=GRIDS,
        default="pilot",
        help="first=1x1; pair=1x2; pilot=1x1,2x1,4x2,8x2 (sequence x direction block)",
    )
    p.add_argument(
        "--direction-mode",
        choices=("serial", "vmap"),
        default="serial",
        help="project directions serially or batch multi-direction blocks with vmap",
    )
    p.add_argument("--fp32-reference", action="store_true",
                   help="also compare the first two timing directions to FP32 serial forward AD")
    p.add_argument("--direction-seed", type=int, default=7301)
    p.add_argument(
        "--direction-matrix", type=Path, help="optional FP32 .npy matrix [direction, parameter]"
    )
    p.add_argument(
        "--direction-layout", type=Path, help="required JSON layout for an external matrix"
    )
    args = p.parse_args()
    if (args.direction_matrix is None) != (args.direction_layout is None):
        p.error("--direction-matrix and --direction-layout must be supplied together")
    if not (1 <= args.sequences <= 32_768 and 1 <= args.directions <= 96):
        p.error("expected 1–32,768 sequences and 1–96 directions")
    if not 0 <= args.direction_seed <= 2**64 - 96:
        p.error("--direction-seed is out of bounds")
    if args.fp32_reference and args.directions < 2:
        p.error("--fp32-reference requires at least two directions")
    for name in ("checkpoint", "data_root", "output", "direction_matrix", "direction_layout"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.resolve())
    if any(args.output.is_relative_to(root) for root in (args.checkpoint, args.data_root)):
        p.error("--output must be outside the checkpoint and data directories")
    return args


def main() -> None:
    start, cpu_start = perf_counter(), process_time()
    args = _args()
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    digest = hashlib.blake2b(digest_size=16)
    report = {
        "schema": 1,
        "status": "running",
        "active": {"phase": "setup"},
        "grid": [],
        "resolved_config": {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "dtype_parameters_and_directions": "torch.float32",
            "autocast": "torch.bfloat16" if device.type == "cuda" else None,
            "jvp_autocast_cache": False,
            "attention": "sdpa_math",
            "cpu_threads": 1,
            "direction_origin": (
                "generated_timing_only"
                if args.direction_matrix is None
                else "external_ordered_matrix"
            ),
            "sequence_length": SEQ_LEN,
            "domain_split": "text.train",
            "manifest_fingerprint": V2_FINGERPRINT,
            "checkpoint_state_digest": R1_STATE_DIGESTS[args.step],
            "runspec_digest": R1_RUNSPEC_DIGEST,
            "warmup_tiles_per_cell": 1,
            "dry_reference_sequences": 1,
        },
        "environment": {
            "host": platform.node(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda_build": torch.version.cuda,
            "environment": os.environ.get("SR_ENVIRONMENT"),
            "commit": os.environ.get("SR_COMMIT"),
        },
        "planning_only": {
            "full_directional_tokens": FULL_DIRECTIONAL_TOKENS,
            "four_hour_break_even_directional_tokens_per_second": FULL_DIRECTIONAL_TOKENS / 14_400,
        },
    }
    _write_json(args.output / "report.json", report)
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        report["resolved_config"]["determinism"] = apply_determinism(True)
        if device.type == "cuda":
            props = torch.cuda.get_device_properties(device)
            report["environment"]["gpu"] = {
                "name": props.name,
                "cc": [props.major, props.minor],
                "total_bytes": props.total_memory,
            }
        adapter, manifest = load_r1(args.checkpoint, args.step, device)
        kernel = SequenceJVP(
            adapter, bf16=device.type == "cuda", batch_directions=args.direction_mode == "vmap"
        )
        source = DirectionSource(args, kernel)
        _write_json(args.output / "layout.json", source.layout)
        grid = GRIDS[args.grid]
        warm_count = max(s for s, _ in grid)
        reader, ids = r1_inputs(manifest, args.data_root, 1 + warm_count + args.sequences)
        kernel.synchronize()
        report["setup_seconds"] = perf_counter() - start
        report["active"] = {"phase": "ordinary_sdpa_agreement"}
        ref_start = perf_counter()
        report["ordinary_sdpa_agreement"] = kernel.compare_to_sdpa(
            read_batch(reader, ids[:1]),
            source.read(0, 1)[0],
        )
        report["ordinary_sdpa_agreement"]["sample_id"] = ids[0]
        if args.fp32_reference:
            report["derivative_reference"] = compare_precision(
                adapter, kernel, source.read(0, 2), read_batch(reader, ids[:1])
            )
        report["reference_seconds"] = perf_counter() - ref_start
        report["setup_and_reference_vram"] = _vram(device)
        report["active"] = {"phase": "grid"}
        _write_json(args.output / "report.json", report)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with (args.output / "tiles.jsonl").open("x") as journal:
            time_grid(
                args,
                report,
                kernel,
                source,
                reader,
                ids[1 : 1 + warm_count],
                ids[1 + warm_count :],
                list(grid),
                journal,
                digest,
            )
        report["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        report["status"] = "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        report["partial_vram"] = _vram(device)
        raise
    finally:
        report["wall_seconds"] = perf_counter() - start
        report["process_cpu_seconds"] = process_time() - cpu_start
        report["output_blake2b_128"] = digest.hexdigest()
        _write_json(args.output / "report.json", report)


if __name__ == "__main__":
    main()
