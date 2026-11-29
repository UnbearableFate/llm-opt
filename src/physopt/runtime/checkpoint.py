"""Checkpoints on ``torch.distributed.checkpoint`` (H00 section 7.1).

Layout of one checkpoint directory::

    <dir>/manifest.json          completion marker, written last by rank 0
    <dir>/dcp/                   replicated state (DCP): model, buffers, optimizer, clocks, schedule
    <dir>/rank-0000/state.pt     rank-private state: RNG (python/numpy/torch cpu/cuda), data cursor
    <dir>/rank-0001/state.pt     ...

Saving: a temporary sibling directory is written and every file is hashed; all ranks pass a
barrier; rank 0 writes ``manifest.json`` (``"complete": true``) last and renames the directory
atomically. A directory without a complete manifest is never loaded.

Loading checks *identity first* (parameter logical names, shapes, order, buffers, optimizer group
order, topology), then loads, then compares every persistent tensor (with dtype) and scalar against
the digests recorded at save time and reports the result as an event (``resume_verification``).

Launch modes: ``resume`` (full, same world size), ``weights_only`` (model + buffers only) and
``branch`` (an explicit inherit list; only ``model``, ``buffers``, ``optimizer`` are implemented,
an empty or unknown list is refused).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import time
import uuid
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import torch.distributed.checkpoint as dcp

from physopt.runtime.clock import CosineSchedule, capture_rng, restore_rng, rng_digests
from physopt.runtime.dist import decide_on_rank0
from physopt.runtime.runner import Runner

FORMAT = "physopt-checkpoint-v1"
MANIFEST = "manifest.json"

BRANCH_IMPLEMENTED = ("model", "buffers", "optimizer")
BRANCH_KNOWN = (
    "model",
    "buffers",
    "optimizer",
    "clock",
    "schedule",
    "modules",
    "rng",
    "data_cursor",
)


class CheckpointError(RuntimeError):
    pass


class CheckpointMismatchError(CheckpointError):
    """Identity (names/shapes/order/topology) or content (digest) mismatch."""


# ---------------------------------------------------------------------------------------------
# digests
# ---------------------------------------------------------------------------------------------
def tensor_digest(t: torch.Tensor) -> str:
    flat = t.detach().contiguous().reshape(-1).cpu()
    h = hashlib.blake2b(digest_size=16)
    h.update(memoryview(flat.view(torch.uint8).numpy()))
    return h.hexdigest()


def file_digest(path: Path) -> str:
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def _dtype_name(dt: torch.dtype) -> str:
    return str(dt)


def _dtype(name: str) -> torch.dtype:
    dt = getattr(torch, name.split(".", 1)[1], None)
    if not isinstance(dt, torch.dtype):
        raise CheckpointError(f"unknown dtype {name!r}")
    return dt


@contextlib.contextmanager
def _quiet_single_process():
    """DCP warns that it assumes a single process even when ``no_dist=True`` was passed on purpose."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=".*assuming the intent is to .* in a single process.*"
        )
        yield


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_file(path: Path) -> None:
    with open(path, "rb") as f:
        os.fsync(f.fileno())


@lru_cache(maxsize=1)
def collect_provenance() -> dict[str, Any]:
    """Code commit + dirty flag, upstream SHAs and the environment summary (from ``doctor``)."""
    from physopt import doctor

    rep = doctor.collect()
    repo = rep.get("repo") or {}
    return {
        "code": {"commit": repo.get("commit"), "dirty": repo.get("dirty")},
        "upstream": {
            "emerging_optimizers": rep.get("emerging_optimizers"),
            "vendor_muon_moe_routing": repo.get("vendor_head"),
        },
        "env": rep,
    }


# ---------------------------------------------------------------------------------------------
# what the state is made of
# ---------------------------------------------------------------------------------------------
@dataclass
class _Collected:
    tensors: dict[str, torch.Tensor]  # DCP key -> live tensor
    opt_meta: dict[str, Any]  # optimizer class, groups (names, hyper-parameters), scalar state
    parts: dict[str, list[str]]  # part name -> DCP keys


def _jsonable_hyper(g: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in g.items():
        if k == "params":
            continue
        if isinstance(v, tuple):
            v = list(v)
        out[k] = v
    json.dumps(out)  # must be serialisable
    return out


def _collect(runner: Runner) -> _Collected:
    tensors: dict[str, torch.Tensor] = {}
    parts: dict[str, list[str]] = {k: [] for k in BRANCH_KNOWN}

    def put(part: str, key: str, t: torch.Tensor) -> None:
        tensors[key] = t.detach()
        parts[part].append(key)

    for n, p in runner.adapter.named_parameters():
        put("model", f"model/{n}", p)
    for n, b in runner.adapter.named_buffers():
        put("buffers", f"buffer/{n}", b)

    opt = runner.optimizer
    by_id = {id(p): n for n, p in runner.adapter.named_parameters()}
    sd = opt.state_dict()
    idx_to_name: dict[int, str] = {}
    groups_meta = []
    for g_live, g_sd, gs in zip(
        opt.param_groups, sd["param_groups"], runner.group_specs, strict=True
    ):
        names = [by_id[id(p)] for p in g_live["params"]]
        for i, n in zip(g_sd["params"], names, strict=True):
            idx_to_name[i] = n
        groups_meta.append(
            {"name": gs.name, "param_names": names, "hyper": _jsonable_hyper(g_live)}
        )
    scalar_state: dict[str, dict[str, Any]] = {}
    for idx, st in sd["state"].items():
        name = idx_to_name[idx]
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                put("optimizer", f"opt/{name}/{k}", v)
            elif isinstance(v, (int, float, bool)) or v is None:
                scalar_state.setdefault(name, {})[k] = v
            else:
                raise CheckpointError(
                    f"optimizer state {name}/{k} has unsupported type {type(v).__name__}"
                )
    for k, v in runner.clock.to_tensors().items():
        put("clock", f"clock/{k}", v)
    for k, v in runner.schedule.to_tensors().items():
        put("schedule", f"sched/{k}", v)
    for m in runner.modules:
        for k, v in m.state_dict().items():
            put("modules", f"module/{m.name}/{k}", v)
    opt_meta = {
        "class": type(opt).__name__,
        "param_groups": groups_meta,
        "scalar_state": scalar_state,
    }
    return _Collected(tensors, opt_meta, parts)


def _table(tensors: dict[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    return {
        k: {
            "dtype": _dtype_name(t.dtype),
            "shape": list(t.shape),
            "device": t.device.type,
            "blake2b": tensor_digest(t),
        }
        for k, t in tensors.items()
    }


def _state_digest(table: dict[str, dict[str, Any]], opt_meta: dict[str, Any]) -> str:
    h = hashlib.blake2b(digest_size=16)
    for k in sorted(table):
        h.update(json.dumps([k, table[k]], sort_keys=True).encode())
    h.update(json.dumps(opt_meta, sort_keys=True).encode())
    return h.hexdigest()


def _private_state(runner: Runner) -> dict[str, Any]:
    rng = capture_rng(runner.env.device)
    cursor = runner.source.state_dict()
    return {
        "rank": runner.env.rank,
        "world_size": runner.env.world_size,
        "rng": rng,
        "data_cursor": cursor,
        "modules": [m.rank_state_dict() for m in runner.modules],
        "digests": {"rng": rng_digests(rng), "data_cursor": json.dumps(cursor, sort_keys=True)},
    }


# ---------------------------------------------------------------------------------------------
# save
# ---------------------------------------------------------------------------------------------
def save_checkpoint(
    runner: Runner,
    directory: str | os.PathLike[str],
    *,
    runspec: dict[str, Any] | None = None,
    runspec_digest: str | None = None,
    provenance: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a complete checkpoint at ``directory`` (must not exist). Collective: every rank calls
    it at a step boundary (never inside ``shadow()``)."""
    if runner._in_shadow:
        raise CheckpointError("refusing to checkpoint inside shadow()")
    env = runner.env
    final = Path(directory)
    started = time.perf_counter()

    def make_tmp() -> dict[str, str]:
        if final.exists():
            return {"error": f"{final} already exists"}
        final.parent.mkdir(parents=True, exist_ok=True)
        tmp = final.parent / f".{final.name}.tmp-{uuid.uuid4().hex[:8]}"
        tmp.mkdir()
        return {"tmp": str(tmp)}

    made = decide_on_rank0(make_tmp, env)
    if "error" in made:
        raise FileExistsError(made["error"])
    tmp = Path(made["tmp"])
    try:
        col = _collect(runner)
        table = _table(col.tensors)
        digest = _state_digest(table, col.opt_meta)
        digests = env.all_gather_object(digest)
        if len(set(digests)) != 1:
            raise CheckpointError(
                f"replicated state differs between ranks at save time (digests {digests}); "
                "the checkpoint would not be a single consistent state"
            )

        with _quiet_single_process():
            dcp.save(col.tensors, checkpoint_id=str(tmp / "dcp"), no_dist=not env.is_distributed)

        rank_dir = tmp / f"rank-{env.rank:04d}"
        rank_dir.mkdir()
        priv = _private_state(runner)
        torch.save(priv, rank_dir / "state.pt")
        _fsync_file(rank_dir / "state.pt")
        _fsync_dir(rank_dir)
        rank_info = {
            "rng": priv["digests"]["rng"],
            "data_cursor": priv["data_cursor"],
            "state_blake2b": file_digest(rank_dir / "state.pt"),
        }
        infos = env.all_gather_object(rank_info)
        env.barrier()  # every rank has finished writing its files

        def finalise() -> str:
            # the DCP part must be readable and hold every tensor we meant to save
            written = set(
                dcp.FileSystemReader(str(tmp / "dcp")).read_metadata().state_dict_metadata
            )
            missing = sorted(set(col.tensors) - written)
            if missing:
                raise CheckpointError(
                    f"DCP metadata lacks {len(missing)} tensors, e.g. {missing[:3]}"
                )
            files: dict[str, dict[str, Any]] = {}
            for path in sorted(tmp.rglob("*")):
                if path.is_file():
                    rel = path.relative_to(tmp).as_posix()
                    files[rel] = {"size": path.stat().st_size, "blake2b": file_digest(path)}
            prov = provenance if provenance is not None else collect_provenance()
            src = runner.source
            manifest = {
                "format": FORMAT,
                "complete": True,
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "world_size": env.world_size,
                "topology": env.describe(),
                "params": [
                    {
                        "name": s.name,
                        "shape": list(s.shape),
                        "dtype": _dtype_name(p.dtype),
                        "aliases": list(s.aliases),
                    }
                    for s, p in zip(runner.adapter.specs, runner.adapter.params, strict=True)
                ],
                "shared_params": runner.adapter.shared_map(),
                "buffers": [
                    {"name": n, "shape": list(b.shape), "dtype": _dtype_name(b.dtype)}
                    for n, b in runner.adapter.named_buffers()
                ],
                "model_config": _model_config(runner),
                "optimizer": col.opt_meta,
                "tensors": table,
                "parts": col.parts,
                "state_digest": digest,
                "clock": runner.clock.as_dict(),
                "schedule": {
                    "base_lr": runner.schedule.base_lr,
                    "target_tokens": runner.schedule.target_tokens,
                    "warmup_fraction": runner.schedule.warmup_fraction,
                    "min_ratio": runner.schedule.min_ratio,
                },
                "runner_config": _config_dict(runner),
                "rank_state": {str(i): info for i, info in enumerate(infos)},
                "files": files,
                "runspec": runspec,
                "runspec_digest": runspec_digest,
                "provenance": prov,
                "data_fingerprint": src.fingerprint() if hasattr(src, "fingerprint") else None,
                "cost_at_save": {
                    "microbatches": runner.cost.microbatches,
                    "forward_tokens": runner.cost.forward_tokens,
                    "time_s": dict(runner.cost.time_s),
                },
                "extra": extra or {},
            }
            part = tmp / (MANIFEST + ".part")
            part.write_text(json.dumps(manifest, indent=1, sort_keys=True))
            _fsync_file(part)
            os.replace(part, tmp / MANIFEST)  # the completion marker is last
            _fsync_dir(tmp)
            os.rename(tmp, final)  # atomic publication
            _fsync_dir(final.parent)
            return str(final)

        decide_on_rank0(finalise, env)
    except BaseException:
        if env.is_main:
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    runner.emit(
        "checkpoint_save",
        path=str(final),
        successful_steps=runner.clock.successful_steps,
        seconds=time.perf_counter() - started,
        state_digest=digest,
    )
    return final


def _config_dict(runner: Runner) -> dict[str, Any]:
    import dataclasses

    return json.loads(json.dumps(dataclasses.asdict(runner.config), default=list))


# ---------------------------------------------------------------------------------------------
# inspection
# ---------------------------------------------------------------------------------------------
def read_manifest(directory: str | os.PathLike[str]) -> dict[str, Any]:
    """Manifest of a *complete* checkpoint; anything else is refused."""
    d = Path(directory)
    if d.name.startswith(".") and ".tmp-" in d.name:
        raise CheckpointError(f"{d} is an unfinished temporary checkpoint directory")
    path = d / MANIFEST
    if not path.is_file():
        raise CheckpointError(f"{d} has no {MANIFEST}: not a complete checkpoint")
    manifest = json.loads(path.read_text())
    if manifest.get("format") != FORMAT or manifest.get("complete") is not True:
        raise CheckpointError(f"{d}: manifest is not a complete {FORMAT} checkpoint")
    return manifest


def is_complete(directory: str | os.PathLike[str]) -> bool:
    try:
        read_manifest(directory)
    except (CheckpointError, json.JSONDecodeError):
        return False
    return True


def find_latest(root: str | os.PathLike[str]) -> Path | None:
    """The complete checkpoint with the most successful steps under ``root``."""
    best: tuple[int, Path] | None = None
    for d in Path(root).glob("*"):
        if d.is_dir() and is_complete(d):
            steps = int(read_manifest(d)["clock"]["successful_steps"])
            if best is None or steps > best[0]:
                best = (steps, d)
    return best[1] if best else None


def load_tensors(
    directory: str | os.PathLike[str], keys: list[str] | None = None
) -> dict[str, torch.Tensor]:
    """Read replicated tensors of a complete checkpoint into CPU tensors (no model needed)."""
    manifest = read_manifest(directory)
    table = manifest["tensors"]
    keys = list(table) if keys is None else keys
    out = {
        k: torch.empty(table[k]["shape"], dtype=_dtype(table[k]["dtype"]), device="cpu")
        for k in keys
    }
    with _quiet_single_process():
        dcp.load(out, checkpoint_id=str(Path(directory) / "dcp"), no_dist=True)
    return out


def load_rank_state(directory: str | os.PathLike[str], rank: int) -> dict[str, Any]:
    return torch.load(
        Path(directory) / f"rank-{rank:04d}" / "state.pt", map_location="cpu", weights_only=False
    )


# ---------------------------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------------------------
def _model_config(runner: Runner) -> dict[str, Any] | None:
    cfg = getattr(runner.adapter.model, "config", None)
    return json.loads(json.dumps(cfg.to_dict(), default=str)) if hasattr(cfg, "to_dict") else None


def _identity_config(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """The part of a model config that defines the architecture (a library upgrade is not one)."""
    return {k: v for k, v in (cfg or {}).items() if k != "transformers_version"}


def _identity_check(runner: Runner, manifest: dict[str, Any], parts: set[str]) -> None:
    saved = manifest["params"]
    cur = runner.adapter.schema()
    saved_names = [p["name"] for p in saved]
    cur_names = [c["name"] for c in cur]
    if saved_names != cur_names:
        if sorted(saved_names) == sorted(cur_names):
            raise CheckpointMismatchError("parameter order differs from the checkpoint")
        missing = sorted(set(saved_names) - set(cur_names))
        extra = sorted(set(cur_names) - set(saved_names))
        raise CheckpointMismatchError(
            f"parameter names differ from the checkpoint (renamed/missing: {missing[:5]}, "
            f"unexpected: {extra[:5]})"
        )
    for s, c, p in zip(saved, cur, runner.adapter.params, strict=True):
        if s["shape"] != c["shape"]:
            raise CheckpointMismatchError(
                f"shape of {s['name']} is {c['shape']}, checkpoint has {s['shape']}"
            )
        if s["dtype"] != _dtype_name(p.dtype):
            raise CheckpointMismatchError(
                f"dtype of {s['name']} is {p.dtype}, checkpoint has {s['dtype']}"
            )
    saved_cfg, cur_cfg = manifest.get("model_config"), _model_config(runner)
    if _identity_config(saved_cfg) != _identity_config(cur_cfg):
        a, b = _identity_config(cur_cfg), _identity_config(saved_cfg)
        keys = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        raise CheckpointMismatchError(
            f"model config differs from the checkpoint in {keys[:8]} "
            f"(this run {[a.get(k) for k in keys[:4]]}, checkpoint {[b.get(k) for k in keys[:4]]})"
        )
    if "data_cursor" in parts:
        src = runner.source
        current_fp = src.fingerprint() if hasattr(src, "fingerprint") else None
        if manifest.get("data_fingerprint") != current_fp:
            raise CheckpointMismatchError(
                f"data fingerprint {current_fp!r} differs from the checkpoint's "
                f"{manifest.get('data_fingerprint')!r}: the cursor would point into other data"
            )
    if "buffers" in parts:
        sb = [(b["name"], b["shape"]) for b in manifest["buffers"]]
        cb = [(n, list(b.shape)) for n, b in runner.adapter.named_buffers()]
        if sb != cb:
            raise CheckpointMismatchError("buffer names/shapes differ from the checkpoint")
    if "optimizer" in parts:
        saved_groups = [
            (g["name"], g["param_names"]) for g in manifest["optimizer"]["param_groups"]
        ]
        cur_groups = [(gs.name, list(gs.params)) for gs in runner.group_specs]
        if saved_groups != cur_groups:
            raise CheckpointMismatchError(
                "optimizer groups (names / order) differ from the checkpoint"
            )
        if manifest["optimizer"]["class"] != type(runner.optimizer).__name__:
            raise CheckpointMismatchError(
                f"optimizer is {type(runner.optimizer).__name__}, checkpoint has "
                f"{manifest['optimizer']['class']}"
            )


def _file_problem(directory: Path, manifest: dict[str, Any], hashes: bool) -> str | None:
    """First problem with the files of a checkpoint (None if every file is as recorded)."""
    for rel, info in manifest["files"].items():
        path = directory / rel
        if not path.is_file():
            return f"checkpoint file missing: {rel}"
        if path.stat().st_size != info["size"]:
            return f"checkpoint file {rel}: size {path.stat().st_size}, expected {info['size']}"
        if hashes and file_digest(path) != info["blake2b"]:
            return f"checkpoint file {rel}: content hash mismatch"
    return None


def load_checkpoint(
    runner: Runner,
    directory: str | os.PathLike[str],
    *,
    mode: str = "resume",
    inherit: list[str] | None = None,
    expected_runspec_digest: str | None = None,
    verify_files: bool = True,
) -> dict[str, Any]:
    """Restore ``runner`` from a checkpoint. Collective. Returns the verification report.

    ``mode``: ``resume`` | ``weights_only`` | ``branch`` (needs ``inherit``). Anything that does not
    verify raises :class:`CheckpointMismatchError` / :class:`CheckpointError` on every rank before
    training can continue.
    """
    env = runner.env
    d = Path(directory)
    manifest = read_manifest(d)  # refuses a directory without the completion marker

    if mode == "resume":
        parts = set(BRANCH_KNOWN)
    elif mode == "weights_only":
        parts = {"model", "buffers"}
    elif mode == "branch":
        if not inherit:
            raise CheckpointError("branch launch requires an explicit, non-empty inherit list")
        unknown = sorted(set(inherit) - set(BRANCH_KNOWN))
        if unknown:
            raise CheckpointError(f"unknown inherit items {unknown}; known: {list(BRANCH_KNOWN)}")
        unsupported = sorted(set(inherit) - set(BRANCH_IMPLEMENTED))
        if unsupported:
            raise NotImplementedError(
                f"branch inheritance of {unsupported} is not implemented yet "
                f"(implemented: {list(BRANCH_IMPLEMENTED)})"
            )
        parts = set(inherit)
    else:
        raise CheckpointError(f"unknown launch mode {mode!r}")

    if mode == "resume":
        if manifest["world_size"] != env.world_size:
            raise CheckpointMismatchError(
                f"checkpoint was written with world size {manifest['world_size']}, this run has "
                f"{env.world_size}: full resume across topologies is refused"
            )
        if (
            expected_runspec_digest is not None
            and manifest["runspec_digest"] != expected_runspec_digest
        ):
            raise CheckpointMismatchError(
                f"RunSpec digest {manifest['runspec_digest']} in the checkpoint differs from the "
                f"current {expected_runspec_digest}"
            )

    problem = decide_on_rank0(lambda: _file_problem(d, manifest, verify_files), env)
    if problem:
        raise CheckpointMismatchError(problem)
    _identity_check(runner, manifest, parts)

    table = manifest["tensors"]
    param_device = runner.adapter.params[0].device

    def fresh(key: str, like_device: torch.device | None = None) -> torch.Tensor:
        e = table[key]
        dev = torch.device("cpu") if e["device"] == "cpu" else (like_device or param_device)
        return torch.empty(e["shape"], dtype=_dtype(e["dtype"]), device=dev)

    # ---- destination tensors: live parameters / buffers, fresh tensors for the rest -----------
    live = _collect(runner)  # keys of the *current* state (optimizer state may still be empty)
    dest: dict[str, torch.Tensor] = {}
    for key in manifest["parts"]["model"] if "model" in parts else []:
        dest[key] = live.tensors[key]
    for key in manifest["parts"]["buffers"] if "buffers" in parts else []:
        dest[key] = live.tensors[key]
    for part in ("optimizer", "clock", "schedule", "modules"):
        if part in parts:
            for key in manifest["parts"][part]:
                dest[key] = fresh(key)
    if "modules" in parts:
        have = {m.name for m in runner.modules}
        saved_mods = {k.split("/")[1] for k in manifest["parts"]["modules"]}
        if not saved_mods <= have:
            raise CheckpointMismatchError(
                f"checkpoint holds state of modules {sorted(saved_mods - have)} that are not attached"
            )
    with _quiet_single_process():
        dcp.load(dest, checkpoint_id=str(d / "dcp"), no_dist=not env.is_distributed)

    # ---- apply ---------------------------------------------------------------------------------
    if "optimizer" in parts:
        _apply_optimizer(runner, manifest, dest)
    if "clock" in parts:
        runner.clock.load_tensors(
            {k.split("/", 1)[1]: v for k, v in dest.items() if k.startswith("clock/")}
        )
    if "schedule" in parts:
        runner.schedule = CosineSchedule.from_tensors(
            {k.split("/", 1)[1]: v for k, v in dest.items() if k.startswith("sched/")}
        )
    if "modules" in parts:
        for m in runner.modules:
            prefix = f"module/{m.name}/"
            m.load_state_dict(
                {k[len(prefix) :]: v for k, v in dest.items() if k.startswith(prefix)}
            )
    private = None
    if parts >= {"rng", "data_cursor"}:
        private = load_rank_state(d, env.rank)
        if private["world_size"] != env.world_size or private["rank"] != env.rank:
            raise CheckpointMismatchError("rank-private state belongs to a different rank/topology")
        restore_rng(private["rng"], env.device)
        runner.source.load_state_dict(private["data_cursor"])
        for m, st in zip(runner.modules, private["modules"], strict=True):
            m.load_rank_state_dict(st)

    # ---- verification: every persistent tensor and scalar, with dtype ---------------------------
    report = _verify_loaded(runner, manifest, parts, private)
    runner.emit("resume_verification", path=str(d), mode=mode, **report)
    env.barrier()
    if report["mismatches"]:
        raise CheckpointMismatchError(
            f"{len(report['mismatches'])} item(s) differ after loading: {report['mismatches'][:5]}"
        )
    return report


def _apply_optimizer(
    runner: Runner, manifest: dict[str, Any], dest: dict[str, torch.Tensor]
) -> None:
    opt = runner.optimizer
    cur = opt.state_dict()
    meta = manifest["optimizer"]
    state: dict[int, dict[str, Any]] = {}
    groups = []
    for gi, (g_cur, g_meta) in enumerate(
        zip(cur["param_groups"], meta["param_groups"], strict=True)
    ):
        hyper = dict(g_meta["hyper"])
        for k, v in hyper.items():  # JSON turned tuples (betas) into lists: restore them
            if isinstance(opt.param_groups[gi].get(k), tuple) and isinstance(v, list):
                hyper[k] = tuple(v)
        groups.append({**hyper, "params": list(g_cur["params"])})
        for pos, name in enumerate(g_meta["param_names"]):
            prefix = f"opt/{name}/"
            entry: dict[str, Any] = {
                key[len(prefix) :]: t for key, t in dest.items() if key.startswith(prefix)
            }
            entry.update(meta["scalar_state"].get(name, {}))
            if entry:
                state[g_cur["params"][pos]] = entry
    opt.load_state_dict({"state": state, "param_groups": groups})


def _verify_loaded(
    runner: Runner, manifest: dict[str, Any], parts: set[str], private: dict[str, Any] | None
) -> dict[str, Any]:
    live = _collect(runner)
    wanted = {k: live.tensors[k] for p in parts for k in live.parts[p]}
    table = _table(wanted)
    mismatches: list[str] = []
    checked = 0
    for part in parts:
        saved_keys = manifest["parts"][part]
        live_keys = live.parts[part]
        if saved_keys != live_keys:
            if sorted(saved_keys) != sorted(live_keys):
                mismatches.append(f"{part}: set of persistent tensors differs")
            else:
                mismatches.append(f"{part}: order of persistent tensors differs")
            continue
        for key in saved_keys:
            checked += 1
            want, got = manifest["tensors"][key], table[key]
            for field in ("dtype", "shape", "blake2b"):
                if want[field] != got[field]:
                    mismatches.append(f"{key}: {field} {got[field]} != saved {want[field]}")
                    break
    scalars = 0
    if "optimizer" in parts:
        scalars += 1 + len(manifest["optimizer"]["scalar_state"])
        if live.opt_meta["param_groups"] != manifest["optimizer"]["param_groups"]:
            mismatches.append("optimizer: group hyper-parameters differ from the checkpoint")
        if live.opt_meta["scalar_state"] != manifest["optimizer"]["scalar_state"]:
            mismatches.append("optimizer: scalar state differs from the checkpoint")
    if "clock" in parts:
        scalars += len(manifest["clock"])
        if runner.clock.as_dict() != manifest["clock"]:
            mismatches.append(f"clock: {runner.clock.as_dict()} != saved {manifest['clock']}")
    if private is not None:
        saved = manifest["rank_state"][str(runner.env.rank)]
        cur_rng = rng_digests(capture_rng(runner.env.device))
        scalars += len(cur_rng) + 1
        if cur_rng != saved["rng"]:
            mismatches.append("rng: generator states differ from the checkpoint")
        if json.dumps(runner.source.state_dict(), sort_keys=True) != json.dumps(
            saved["data_cursor"], sort_keys=True
        ):
            mismatches.append("data cursor differs from the checkpoint")
    return {
        "tensors_checked": checked,
        "scalars_checked": scalars,
        "mismatches": mismatches,
        "ok": not mismatches,
    }
