"""Builders for the tiny CPU tests of the H07-P1 gate-1 engine: data with train and dev splits,
an R1-like prefix spec with scheduled early / fork checkpoints, a small configuration."""

from __future__ import annotations

import json

import numpy as np

from physopt.experiments.evidence import RunDir
from physopt.experiments.h07_p1.config import Gate1Config, config_from_dict
from physopt.experiments.h07_p1.evaluation import DevSource
from physopt.experiments.h07_p1.replay import build_runner
from physopt.experiments.runspec import CONFIGS_DIR, RunSpec, load_runspec
from physopt.runtime.checkpoint import load_checkpoint

SEQ_LEN = 8
BASIS_STEPS, WINDOW_STEPS = 4, 6
EARLY = 3
FORK = EARLY + BASIS_STEPS + WINDOW_STEPS + 1
RANKS = (2, 4)


def write_tiny_data(root, monkeypatch):
    """A v-tiny manifest: text/train (60 sequences) and text/dev (12 sequences) of random tokens."""
    monkeypatch.setenv("PHYSOPT_DATA_ROOT", str(root))
    splits = {}
    folder = root / "tiny" / "text"
    folder.mkdir(parents=True)
    for split, count, seed in (("train", 60, 1), ("dev", 12, 2)):
        n = SEQ_LEN * count + 1
        tokens = np.random.default_rng(seed).integers(0, 512, size=n).astype(np.uint16)
        np.save(folder / f"{split}.tokens.npy", tokens)
        np.save(folder / f"{split}.offsets.npy", np.array([0, n]))
        np.save(folder / f"{split}.group_idx.npy", np.array([0]))
        (folder / f"{split}.groups.json").write_text(json.dumps(["text"]))
        files = {
            name: {"path": f"text/{split}.{name}.{ext}"}
            for name, ext in (
                ("tokens", "npy"),
                ("offsets", "npy"),
                ("group_idx", "npy"),
                ("groups", "json"),
            )
        }
        splits[split] = {"n_tokens": n, "files": files}
    path = root / "manifest.json"
    path.write_text(
        json.dumps({"version": "tiny", "result": {"domains": {"text": {"splits": splits}}}})
    )
    return path


def tiny_spec(manifest, *, steps=FORK, precision="fp32", clip_norm=1.0, checkpoints=(EARLY, FORK)):
    raw = load_runspec(CONFIGS_DIR / "p1_prefix" / "r1.yaml").to_dict()
    raw["model"].update(name="tiny", precision=precision)
    raw["runtime"].update(device="cpu", microbatch_size=2, timing=False, track_update_norm=True)
    raw["data"].update(manifest=str(manifest), sequence_length=SEQ_LEN, global_batch_sequences=4)
    raw["optimizer"].update(lr=3e-3, clip_norm=clip_norm)
    raw["protocol"].update(
        steps=steps,
        target_main_tokens=steps * 32,
        checkpoint_steps=list(checkpoints),
        log_every=1,
    )
    raw["resources"].update(max_main_tokens=steps * 32)
    return RunSpec.from_dict(raw)


def tiny_config(r1_run, **overrides) -> Gate1Config:
    raw = {
        "r1_run": str(r1_run),
        "forks": [{"name": "T", "early_step": EARLY, "fork_step": FORK}],
        "ranks": list(RANKS),
        "basis_steps": BASIS_STEPS,
        "window_steps": WINDOW_STEPS,
        "arms": [
            {"name": "full", "kind": "full"},
            {"name": "proj2", "kind": "proj", "rank": 2},
            {"name": "proj4", "kind": "proj", "rank": 4},
            {"name": "comp2", "kind": "comp", "rank": 2},
            {"name": "fresh2", "kind": "fresh", "rank": 2},
            {"name": "fresh4", "kind": "fresh", "rank": 4},
        ],
        "horizon": 8,
        "eval_steps": [2, 4, 8],
        "extension": {"arms": ["full", "proj2", "proj4"], "horizon": 12, "eval_steps": [4, 8, 12]},
        "residual_every": 1,
        "bootstrap_resamples": 200,
    }
    raw.update(overrides)
    return config_from_dict(raw)


def fresh_runner(tiny, checkpoint_key="fork", spec=None):
    """A Runner restored from one of the tiny prefix's checkpoints."""
    spec = spec or tiny["spec"]
    evidence = RunDir(tiny["root"] / "scratch" / f"ev-{id(object())}", writer=True)
    runner = build_runner(spec, tiny["env"], evidence)
    load_checkpoint(
        runner, tiny[checkpoint_key], mode="resume", expected_runspec_digest=spec.digest()
    )
    return runner, evidence


def dev_source(tiny, limit=None) -> DevSource:
    return DevSource.open(tiny["manifest"], sequence_length=SEQ_LEN, limit=limit)
