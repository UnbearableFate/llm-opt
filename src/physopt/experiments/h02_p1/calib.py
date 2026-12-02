"""E-0017 · H02-P1 calibration on one GH200: GPU tests, matrix-LR screen, per-mode timing.

    python -m physopt.experiments.h02_p1.calib run-arm --arm ARM --out OUT
    python -m physopt.experiments.h02_p1.calib next-arms --out OUT     # which LR arms the rule asks for now
    python -m physopt.experiments.h02_p1.calib summarize --out OUT     # summary.json / summary.md

Arms (manifest: src/physopt/configs/h02_p1/calib/arms.yaml):

* ``gpu_tests``: the CUDA cases of ``tests/methods/h02_refresh`` (``-k cuda``) on the GH200.
* ``lr_<value>`` (e.g. ``lr_3e-3``): Dense42M from scratch with the H02-P1 recipe (``shampoo_refresh`` F, K = 10,
  beta1 0.9, AdamW part at ``ADAMW_LR``, warmup 2 % of the 100M horizon, then constant), matrix LR ``value``,
  ``SCREEN_STEPS`` updates (20M tokens), dev NLL (all 980 text dev sequences) at ``EVAL_AT``.
  The values come from ``LADDER`` by the rule of :func:`next_lrs`; :func:`choose_lr` picks the LR.
* ``timing_<mode>``: :func:`physopt.methods.h02_refresh.smoke.run_mode` on the GH200 config (20 + 200 steps).

Every arm writes ``OUT/<arm>/result.json`` and ``OUT/<arm>/manifest.json`` (what ``rl run import-result`` reads).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[4]
GH200_CONFIG = "src/physopt/configs/h02_p1/gh200_dense42m_shampoo_refresh.yaml"

# --- the pre-registered constants of E-0017 (also in arms.yaml) -----------------------------------
LADDER: tuple[float, ...] = (
    1e-4,
    3e-4,
    1e-3,
    3e-3,
    1e-2,
    3e-2,
    1e-1,
)  # half-decade rungs in [1e-4, 1e-1]
ROUND1: tuple[float, ...] = (3e-4, 3e-3, 3e-2)  # one per decade
MAX_LR_RUNS = 8  # source § 4: at most 8 short trials per family and method
TIE = 0.01  # nats: within TIE of the best dev NLL, the smaller LR is chosen
ADAMW_LR = 1e-3  # fixed LR of the AdamW part (embedding, norms); not screened
SCREEN_STEPS = 1221  # ceil(20M / 16,384): 20,004,864 tokens
EVAL_AT: tuple[int, ...] = (0, 305, 610, 916, 1221)  # dev NLL after this many updates
TIMING_MODES: tuple[str, ...] = ("F_K8", "F_K64", "every", "qr_full_K16")
SPIKE_WINDOW = 50  # spike = loss minus the median of the previous SPIKE_WINDOW losses
# Where the fetched ``OUT/<arm>/`` directories live in the repository: the result manifests name their artifacts
# relative to it, so ``rl run import-result`` verifies the fetched copies (path and blake2b digest).
ARTIFACT_ROOT = "research/work/T-0048/e0017"


# --- arm names ---------------------------------------------------------------------------------------
def lr_name(lr: float) -> str:
    """``3e-3`` -> ``lr_3e-3`` (a ladder value, exactly one significant digit)."""
    mant, exp = f"{lr:.0e}".split("e")
    if float(f"{mant}e{exp}") != lr:
        raise ValueError(f"{lr!r} is not a one-digit value")
    return f"lr_{mant}e{int(exp)}"


def lr_of(arm: str) -> float:
    m = re.fullmatch(r"lr_(\d)e(-?\d+)", arm)
    if not m:
        raise ValueError(f"not an LR arm: {arm!r}")
    return float(f"{m.group(1)}e{m.group(2)}")


def all_arms() -> list[str]:
    return ["gpu_tests", *(lr_name(v) for v in LADDER), *(f"timing_{m}" for m in TIMING_MODES)]


# --- the LR rule ---------------------------------------------------------------------------------------
def next_lrs(results: Mapping[float, float | None]) -> list[float]:
    """The LR arms to run next, given ``{lr: final dev NLL, or None for a failed run}``.

    Round 1 is ``ROUND1``. Afterwards: the ladder neighbours of the best LR that are not tested yet. A failed run
    counts as tested and is never best. Stops (empty list) when both neighbours of the best are tested or outside
    the ladder, or when ``MAX_LR_RUNS`` runs exist (a list is cut to the remaining budget, lower LR first).
    """
    for lr in results:
        if lr not in LADDER:
            raise ValueError(f"{lr!r} is not on the ladder")
    left = MAX_LR_RUNS - len(results)
    if left <= 0:
        return []
    todo = [lr for lr in ROUND1 if lr not in results]
    if todo:
        return todo[:left]
    valid = {lr: v for lr, v in results.items() if v is not None and math.isfinite(v)}
    if not valid:  # every run failed: walk down the ladder below the smallest tested value
        lower = [lr for lr in LADDER if lr < min(results) and lr not in results]
        return lower[-1:][:left]
    best = min(valid, key=lambda lr: (valid[lr], lr))
    i = LADDER.index(best)
    neighbours = [LADDER[j] for j in (i - 1, i + 1) if 0 <= j < len(LADDER)]
    return [lr for lr in neighbours if lr not in results][:left]


def choose_lr(results: Mapping[float, float | None]) -> dict[str, Any]:
    """The chosen LR: the smallest LR whose final dev NLL is within ``TIE`` of the best finite one.

    ``bracketed`` says whether both ladder neighbours of the best were tested (or lie outside the ladder);
    ``at_edge`` whether the best is the lowest or highest ladder value (the optimum may lie outside the ladder);
    ``complete`` whether the rule asks for no further run.
    """
    valid = {lr: v for lr, v in results.items() if v is not None and math.isfinite(v)}
    if not valid:
        return {
            "chosen": None,
            "best": None,
            "best_nll": None,
            "bracketed": False,
            "at_edge": False,
            "complete": not next_lrs(results),
            "within_tie": [],
        }
    best = min(valid, key=lambda lr: (valid[lr], lr))
    within = sorted(lr for lr, v in valid.items() if v <= valid[best] + TIE)
    i = LADDER.index(best)
    bracketed = all(not (0 <= j < len(LADDER)) or LADDER[j] in results for j in (i - 1, i + 1))
    return {
        "chosen": within[0],
        "best": best,
        "best_nll": valid[best],
        "bracketed": bracketed,
        "at_edge": best in (LADDER[0], LADDER[-1]),
        "complete": not next_lrs(results),
        "within_tie": within,
    }


# --- helpers -----------------------------------------------------------------------------------------
def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=False
    ).stdout.strip()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, default=float) + "\n")


def _environment() -> dict[str, Any]:
    import torch

    env: dict[str, Any] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        env["gpu"] = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info()
        env.update(gpu_free_mb=free // 2**20, gpu_total_mb=total // 2**20)
    return env


def max_spike(losses: Sequence[float], window: int = SPIKE_WINDOW) -> dict[str, Any]:
    """Largest ``loss_t - median(loss_{t-window..t-1})`` over the run (``t >= window``)."""
    best: dict[str, Any] = {"value": None, "step": None}
    for t in range(window, len(losses)):
        v = losses[t] - statistics.median(losses[t - window : t])
        if best["value"] is None or v > best["value"]:
            best = {"value": v, "step": t}
    return best


def arm_identity(arm: str) -> dict[str, Any]:
    """What a run of ``arm`` reports about itself for ``rl run import-result``: exactly the seed, split and config
    its arm has in the manifest (arms.yaml), which the import compares with the registration and the sealed arm."""
    if arm == "gpu_tests":
        return {"seed": None, "split": "none", "config": {}}
    if arm.startswith("timing_"):
        mode = arm.removeprefix("timing_")
        if mode not in TIMING_MODES:
            raise ValueError(f"unknown timing arm {arm!r}")
        return {"seed": 0, "split": "train", "config": {"mode": mode}}
    return {
        "seed": 0,
        "split": "train (updates), dev (evaluation)",
        "config": {"matrix_lr": lr_of(arm)},
    }


def file_digest(path: Path) -> str:
    """``blake2b:<hex>`` with a 32-byte digest, the form ``rl run import-result`` verifies."""
    import hashlib

    h = hashlib.blake2b(digest_size=32)
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            h.update(chunk)
    return f"blake2b:{h.hexdigest()}"


def _manifest(
    out_dir: Path,
    arm: str,
    status: str,
    identity: Mapping[str, Any],
    run_config: dict[str, Any],
    metrics: dict[str, float],
    files: Sequence[str],
    *,
    artifact_root: str = ARTIFACT_ROOT,
    **extra: Any,
) -> None:
    """``out_dir/manifest.json`` for ``rl run import-result``. ``identity`` (seed, split, config) is the arm's as
    the manifest declares it; the full configuration of the run is ``run_config``. Artifacts are named
    ``<artifact_root>/<out_dir name>/<file>`` with their digest, where the fetched copies live."""
    _write_json(
        out_dir / "manifest.json",
        {
            "status": status,
            "arm": arm,
            **({"seed": identity["seed"]} if identity.get("seed") is not None else {}),
            "split": identity["split"],
            "config": dict(identity["config"]),
            "commit": _git("rev-parse", "HEAD"),
            "metrics": metrics,
            "run_config": run_config,
            "artifacts": [
                {"path": f"{artifact_root}/{out_dir.name}/{f}", "digest": file_digest(out_dir / f)}
                for f in files
                if (out_dir / f).is_file()
            ],
            **extra,
        },
    )


# --- what counts as a failed (unstable) run --------------------------------------------------------
def instability_types() -> tuple[type[BaseException], ...]:
    """Exceptions that end an LR arm as a failed run: non-finite steps or updates, a failed refresh."""
    import torch

    from physopt.methods.h02_refresh.shampoo import RefreshError
    from physopt.optim.composite import NonFiniteUpdateError
    from physopt.runtime.runner import NonFiniteStepError

    return (NonFiniteStepError, NonFiniteUpdateError, RefreshError, torch.linalg.LinAlgError)


def instability_cause(exc: BaseException) -> BaseException | None:
    """The instability behind ``exc``, or ``None`` when ``exc`` is a bug.

    ``CompositeOptimizer.step`` wraps any exception of a sub-optimizer into ``OptimizerStepError`` (``raise ...
    from failure``), so the chain of ``__cause__`` is followed through those wrappers only.
    """
    from physopt.optim.composite import OptimizerStepError

    kinds = instability_types()
    seen: set[int] = set()
    e: BaseException | None = exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, kinds):
            return e
        if not isinstance(e, OptimizerStepError):
            return None
        e = e.__cause__
    return None


# --- data check ----------------------------------------------------------------------------------
def check_data(
    manifest: str | Path, splits: Sequence[str] = ("text/train", "text/dev")
) -> dict[str, Any]:
    """Size and SHA256 of the data files of ``splits`` against the manifest (Miyabi holds only some splits,
    so the full ``physopt data verify`` does not apply there). Raises on any mismatch."""
    from physopt.data.manifest import fingerprint, load_manifest, sha256_file, version_dir
    from physopt.data.verify import _file_records

    path = Path(manifest) if Path(manifest).is_absolute() else REPO / manifest
    m = load_manifest(path)
    base = version_dir(m)
    checked, problems = [], []
    for label, rec in _file_records(m):
        if not any(label.startswith(s + "/") for s in splits):
            continue
        f = base / rec["path"]
        if not f.is_file():
            problems.append(f"{label}: missing {f}")
        elif f.stat().st_size != rec["bytes"] or sha256_file(f) != rec["sha256"]:
            problems.append(f"{label}: size or sha256 differs ({f})")
        else:
            checked.append(label)
    if problems or not checked:
        raise RuntimeError(f"data check failed: {problems or 'no file of ' + repr(splits)}")
    return {"manifest_fingerprint": fingerprint(m), "base": str(base), "files": checked}


# --- dev evaluation ------------------------------------------------------------------------------
def make_dev_evaluator(
    spec: Any, n_sequences: int | None = None
) -> Callable[[Any], dict[str, float]]:
    """Mean token NLL over the first ``n_sequences`` (all by default) text dev sequences, in EVAL mode."""
    import torch

    from physopt.data.dataset import SequenceDataset, iter_eval_batches
    from physopt.models.spec import ModelMode, model_mode
    from physopt.runtime.runner import masked_sum, token_nll

    ds = SequenceDataset.open(
        domain="text", split="dev", seq_len=spec.data.sequence_length, manifest=spec.data.manifest
    )
    k = ds.n_sequences if n_sequences is None else min(n_sequences, ds.n_sequences)

    @torch.no_grad()
    def evaluate(runner: Any) -> dict[str, float]:
        model = runner.adapter.logits_module()
        device = runner.env.device
        was_training = runner.adapter.model.training
        runner.adapter.model.eval()
        total, tokens = 0.0, 0
        try:
            with model_mode(ModelMode.EVAL):
                for batch in iter_eval_batches(ds, k, spec.runtime.microbatch_size):
                    x = torch.from_numpy(batch["input_ids"]).to(device, dtype=torch.long)
                    y = torch.from_numpy(batch["targets"]).to(device, dtype=torch.long)
                    mask = torch.from_numpy(batch["loss_mask"]).to(device)
                    with runner._autocast():
                        logits = model(x)
                    total += float(masked_sum(token_nll(logits, y), mask))
                    tokens += int(mask.sum())
                    del logits
        finally:
            runner.adapter.model.train(was_training)
        return {"nll": total / tokens, "tokens": tokens, "sequences": k}

    return evaluate


# --- arms ---------------------------------------------------------------------------------------------
def lr_overrides(lr: float, steps: int) -> list[str]:
    return [
        f"optimizer.matrix.lr={lr}",
        f"optimizer.lr={ADAMW_LR}",
        f"protocol.steps={steps}",
        "protocol.final_checkpoint=false",
        "experiment.seed=0",
    ]


def run_lr_arm(
    lr: float,
    out: Path,
    *,
    config: str = GH200_CONFIG,
    steps: int = SCREEN_STEPS,
    eval_at: Sequence[int] = EVAL_AT,
    dev_sequences: int | None = None,
    report_every: int = 10,
    evaluator_factory: Callable[..., Callable[[Any], dict[str, float]]] | None = None,
) -> dict[str, Any]:
    import torch

    from physopt.experiments import assemble, driver
    from physopt.experiments import models as model_registry
    from physopt.experiments.runspec import load_runspec
    from physopt.methods.h02_refresh.diagnostics import attach_diagnostics, find_optimizer
    from physopt.runtime.dist import apply_determinism, init_dist

    arm = lr_name(lr)
    out_dir = out / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    overrides = lr_overrides(lr, steps)
    spec = load_runspec(REPO / config if not Path(config).is_absolute() else config, overrides)
    cfg = {
        "arm": arm,
        "matrix_lr": lr,
        "adamw_lr": ADAMW_LR,
        "runspec": config,
        "overrides": overrides,
        "runspec_digest": spec.digest(),
        "steps": steps,
        "eval_at": list(eval_at),
        "dev_sequences": dev_sequences,
        "matrix": dict(spec.optimizer.matrix or {}),
    }
    data = check_data(spec.data.manifest) if spec.data.kind == "fixed_tokens" else None
    env = init_dist(spec.runtime.device)
    environment = {**_environment(), "data": data}
    determinism = apply_determinism(spec.runtime.deterministic)
    driver.seed_rank(spec.experiment.seed, env.rank)
    info = model_registry.model_info(spec.model.name)
    adapter = assemble.build_adapter(spec, seed=spec.experiment.seed, device=env.device)
    source = driver.SOURCE_FACTORIES[spec.data.kind](spec, info.vocab)
    optimizer = assemble.build_optimizer_for(spec, adapter, env)
    reports: list[dict[str, Any]] = []

    def sink(name: str, payload: dict[str, Any]) -> None:
        if name == "optimizer_report":
            reports.append(payload["reports"]["shampoo_refresh"])

    runner = assemble.build_runner(
        spec, env, adapter, source, optimizer, driver.runner_config(spec), event_sink=sink
    ).runner
    opt = find_optimizer(runner)
    attach_diagnostics(runner, timing=False, update_rms=True, r_t=True, report_every=report_every)
    evaluate = (evaluator_factory or make_dev_evaluator)(spec, dev_sequences)
    from physopt.optim.composite import OptimizerStepError

    steps_log: list[dict[str, Any]] = []
    evals: list[dict[str, Any]] = []
    status, failure = "complete", None
    t0 = time.perf_counter()
    if 0 in eval_at:
        evals.append({"step": 0, **evaluate(runner)})
    try:
        for t in range(1, steps + 1):
            ts = time.perf_counter()
            r = runner.train_step()
            steps_log.append(
                {
                    "step": t,
                    "accepted": r.accepted,
                    "loss": r.loss,
                    "lr": r.lr,
                    "grad_norm": r.grad_norm,
                    "n_tokens": r.n_tokens,
                    "wall_s": time.perf_counter() - ts,
                }
            )
            if not (r.accepted and math.isfinite(r.loss)):
                status, failure = "failed", {"step": t, "reason": "non-finite or rejected step"}
                break
            if t in eval_at:
                ev = {"step": t, **evaluate(runner)}
                evals.append(ev)
                if not math.isfinite(ev["nll"]):
                    status, failure = "failed", {"step": t, "reason": "non-finite dev NLL"}
                    break
    except (OptimizerStepError, *instability_types()) as exc:
        cause = instability_cause(exc)
        if cause is None:  # a bug (also when wrapped by the composite optimizer): it propagates
            raise
        status, failure = (  # an instability of this LR: a failed run, kept and reported
            "failed",
            {
                "step": len(steps_log) + 1,
                "reason": f"{type(exc).__name__}: {exc}",
                "cause": f"{type(cause).__name__}: {cause}",
            },
        )
    wall = time.perf_counter() - t0

    losses = [s["loss"] for s in steps_log]
    tail = losses[-100:]
    rms = [r["update_rms"] for r in reports if r.get("update_rms")]
    rms_med = (
        {
            g: statistics.median(x[g] for x in rms if g in x)
            for g in sorted({g for x in rms for g in x})
        }
        if rms
        else {}
    )
    r_t = [r["r_t"]["median"] for r in reports if r.get("event") and "r_t" in r]
    final = evals[-1] if evals and evals[-1]["step"] == steps else None
    result = {
        "arm": arm,
        "status": status,
        "failure": failure,
        "config": cfg,
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "environment": {**environment, "determinism": determinism, "device": str(env.device)},
        "dev": evals,
        "dev_nll_final": final["nll"] if final else None,
        "train_loss_last100_mean": statistics.fmean(tail) if tail else None,
        "max_spike": max_spike(losses),
        "update_rms_median": rms_med,
        "r_t_median_over_events": statistics.median(r_t) if r_t else None,
        "events": opt.cost_counters().get("event_steps"),
        "tokens": sum(s["n_tokens"] for s in steps_log),
        "steps_done": len(steps_log),
        "wall_seconds": wall,
        "cuda_peak_allocated_mb": (
            torch.cuda.max_memory_allocated(env.device) / 2**20
            if env.device.type == "cuda"
            else 0.0
        ),
    }
    with (out_dir / "steps.jsonl").open("w") as f:
        f.writelines(json.dumps(s, sort_keys=True) + "\n" for s in steps_log)
    with (out_dir / "reports.jsonl").open("w") as f:
        f.writelines(json.dumps(r, sort_keys=True, default=float) + "\n" for r in reports)
    _write_json(out_dir / "result.json", result)
    metrics = {
        "dev_nll_final": result["dev_nll_final"] if final else float("nan"),
        "train_loss_last100_mean": result["train_loss_last100_mean"] or float("nan"),
        "max_spike": result["max_spike"]["value"] or 0.0,
        "steps_done": len(steps_log),
        "tokens": result["tokens"],
        "wall_seconds": wall,
        "failed": float(status != "complete"),
    }
    _manifest(  # an LR run that ended by an instability is a result too (outcome failed, never best)
        out_dir,
        arm,
        "complete",
        arm_identity(arm),
        cfg,
        metrics,
        ("result.json", "steps.jsonl", "reports.jsonl"),
        outcome=status,
    )
    return result


def run_timing_arm(mode: str, out: Path, *, config: str = GH200_CONFIG) -> dict[str, Any]:
    from physopt.methods.h02_refresh import smoke

    arm = f"timing_{mode}"
    out_dir = out / arm
    res = smoke.run_mode(
        mode, out_dir, untimed=20, timed=200, seed=0, batched=True, config=REPO / config
    )
    cfg = {**smoke.mode_config(mode), "runspec": config, "arm": arm}
    res_out = {"arm": arm, "status": "complete", "config": cfg, "smoke": res}
    _write_json(out_dir / "result.json", res_out)
    metrics = {
        k: float(v)
        for k, v in {
            "tokens_per_second": res["tokens_per_second"],
            "step_seconds_mean": res["step_seconds_mean"],
            "seconds_per_event": res["events"]["seconds_per_event"] or 0.0,
            "seconds_per_repair_step": res["events"]["seconds_per_repair_step"] or 0.0,
            "event_steps": res["events"]["event_steps"],
            "repair_steps": res["events"]["repair_steps"],
            "cuda_peak_allocated_mb": res["cuda_peak_allocated_mb"],
            "all_finite": float(res["losses"]["all_finite"]),
        }.items()
    }
    _manifest(
        out_dir,
        arm,
        "complete",
        arm_identity(arm),
        cfg,
        metrics,
        ("result.json", f"{mode}/result.json", f"{mode}/steps.jsonl"),
    )
    return res_out


def parse_pytest_counts(text: str) -> dict[str, int]:
    """Counts from pytest's final line (``3 passed, 1 skipped, 136 deselected in 9.1s``)."""
    counts = {
        k: 0 for k in ("passed", "failed", "skipped", "deselected", "error", "errors", "xfailed")
    }
    lines = [ln for ln in text.strip().splitlines() if re.search(r"\d+ (passed|failed|error)", ln)]
    if lines:
        for n, key in re.findall(r"(\d+) (\w+)", lines[-1]):
            if key in counts:
                counts[key] += int(n)
    counts["errors"] += counts.pop("error")
    return counts


def run_gpu_tests(out: Path) -> dict[str, Any]:
    import os

    out_dir = out / "gpu_tests"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-rs",
        "-p",
        "no:cacheprovider",
        f"--basetemp={out_dir / 'pytest'}",
        "tests/methods/h02_refresh",
        "-k",
        "cuda",
    ]
    env = {
        **os.environ,
        "PYTEST_ADDOPTS": "",
    }  # no inherited options (a past run collected 2 of 581)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env=env, check=False)
    log = proc.stdout + proc.stderr
    (out_dir / "pytest.log").write_text(log)
    counts = parse_pytest_counts(proc.stdout)
    ok = (
        proc.returncode == 0
        and counts["passed"] > 0
        and counts["failed"] == 0
        and counts["errors"] == 0
    )
    res = {
        "arm": "gpu_tests",
        "status": "complete" if ok else "failed",
        "returncode": proc.returncode,
        "counts": counts,
        "command": cmd,
        "environment": _environment(),
        "seconds": time.perf_counter() - t0,
        "commit": _git("rev-parse", "HEAD"),
    }
    _write_json(out_dir / "result.json", res)
    _manifest(
        out_dir,
        "gpu_tests",
        res["status"],
        arm_identity("gpu_tests"),
        {"command": cmd},
        {k: float(v) for k, v in counts.items()},
        ("result.json", "pytest.log"),
    )
    return res


def run_arm(arm: str, out: Path) -> dict[str, Any]:
    if arm == "gpu_tests":
        return run_gpu_tests(out)
    if arm.startswith("timing_"):
        mode = arm.removeprefix("timing_")
        if mode not in TIMING_MODES:
            raise SystemExit(f"unknown timing arm {arm!r}")
        return run_timing_arm(mode, out)
    lr = lr_of(arm)
    if lr not in LADDER:
        raise SystemExit(f"{arm!r} is not on the ladder {LADDER}")
    return run_lr_arm(lr, out)


# --- summary -----------------------------------------------------------------------------------------
def lr_results(out: Path) -> dict[float, float | None]:
    """``{lr: final dev NLL}`` for every LR arm with a result; ``None`` for a failed one."""
    res: dict[float, float | None] = {}
    for lr in LADDER:
        p = out / lr_name(lr) / "result.json"
        if p.exists():
            r = json.loads(p.read_text())
            v = r.get("dev_nll_final")
            res[lr] = (
                v if r.get("status") == "complete" and v is not None and math.isfinite(v) else None
            )
    return res


def stage_costs(timing: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """GH200 hours of stages C-F from the timing arms (step time = base + seconds per event / K)."""
    need = {"F_K8", "F_K64", "every", "qr_full_K16"}
    if not need <= set(timing):
        return {"missing": sorted(need - set(timing))}
    f64 = timing["F_K64"]
    spe = statistics.median(timing[m]["events"]["seconds_per_event"] for m in ("F_K8", "F_K64"))
    base = f64["step_seconds_mean"] - spe * f64["events"]["event_steps"] / f64["steps"]["timed"]

    def step_s(k: int) -> float:
        return base + spe / k

    every, qr = timing["every"]["step_seconds_mean"], timing["qr_full_K16"]["step_seconds_mean"]
    h = 1 / 3600
    prefix = 6104 * step_s(10) * h
    sweep = (
        sum(1221 * step_s(k) for k in (8, 16, 32, 64)) * 4
        + 4 * 1221 * every
        + sum(1221 * step_s(k) for k in (8, 16, 32, 64))
        + 1221 * every
    ) * h  # + replicate row
    bands = (
        2 * (5 * 6144 * step_s(24) + 2 * 6144 * qr) * h
    )  # K ~ 24 average; F/P/J/J'/S + 2 QR arms
    seeds = 2 * (6104 * step_s(10) + 2 * 6144 * step_s(24)) * h
    return {
        "base_step_s": base,
        "seconds_per_event": spe,
        "every_step_s": every,
        "qr_step_s": qr,
        "gpu_hours": {
            "C_prefix": prefix,
            "D_sweep": sweep,
            "E_bands": bands,
            "F_seeds": seeds,
            "total": prefix + sweep + bands + seeds,
        },
        "note": "compute only; evaluation, start-up and queue overheads not included",
    }


def summarize(out: Path) -> dict[str, Any]:
    gpu = (
        json.loads((out / "gpu_tests" / "result.json").read_text())
        if (out / "gpu_tests" / "result.json").exists()
        else None
    )
    lrs = lr_results(out)
    rows = []
    for lr in sorted(lrs):
        r = json.loads((out / lr_name(lr) / "result.json").read_text())
        rows.append(
            {
                "lr": lr,
                "status": r["status"],
                "failure": r.get("failure"),
                "dev": {e["step"]: e["nll"] for e in r["dev"]},
                "dev_nll_final": r["dev_nll_final"],
                "train_loss_last100_mean": r["train_loss_last100_mean"],
                "max_spike": r["max_spike"],
                "update_rms_median": r["update_rms_median"],
                "events": r["events"],
                "wall_seconds": r["wall_seconds"],
            }
        )
    timing = {}
    for m in TIMING_MODES:
        p = out / f"timing_{m}" / "result.json"
        if p.exists():
            timing[m] = json.loads(p.read_text())["smoke"]
    summary = {
        "gpu_tests": gpu and {"status": gpu["status"], "counts": gpu["counts"]},
        "lr_screen": rows,
        "choice": choose_lr(lrs),
        "next_lrs": next_lrs(lrs),
        "timing": {
            m: {
                "tokens_per_second": t["tokens_per_second"],
                "step_seconds_mean": t["step_seconds_mean"],
                "seconds_per_event": t["events"]["seconds_per_event"],
                "seconds_per_repair_step": t["events"]["seconds_per_repair_step"],
                "cuda_peak_allocated_mb": t["cuda_peak_allocated_mb"],
            }
            for m, t in timing.items()
        },
        "stage_costs": stage_costs(timing),
        "commit": _git("rev-parse", "HEAD"),
    }
    _write_json(out / "summary.json", summary)
    md = ["# E-0017 summary", "", f"commit {summary['commit']}", ""]
    if gpu:
        md += [f"GPU tests: {gpu['status']} {gpu['counts']}", ""]
    md += [
        "| lr | status | dev NLL by step | final | train last100 | max spike | update RMS |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        dev = ", ".join(f"{k}: {v:.4f}" for k, v in r["dev"].items())
        rms = ", ".join(f"{k} {v:.3g}" for k, v in r["update_rms_median"].items())
        md.append(
            f"| {r['lr']:g} | {r['status']} | {dev} | {r['dev_nll_final']} | "
            f"{r['train_loss_last100_mean']} | {r['max_spike']['value']} | {rms} |"
        )
    md += [
        "",
        f"choice: {summary['choice']}",
        f"next LR arms by the rule: {summary['next_lrs']}",
        "",
        "| mode | tokens/s | step s | s/event | s/repair step | peak MB |",
        "|---|---|---|---|---|---|",
    ]
    for m, t in summary["timing"].items():
        md.append(
            f"| {m} | {t['tokens_per_second']:.0f} | {t['step_seconds_mean']:.4f} | "
            f"{t['seconds_per_event']} | {t['seconds_per_repair_step']} | "
            f"{t['cuda_peak_allocated_mb']:.0f} |"
        )
    md += ["", f"stage costs (GH200 h): {json.dumps(summary['stage_costs'], default=float)}", ""]
    (out / "summary.md").write_text("\n".join(md))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run-arm")
    p.add_argument("--arm", required=True, choices=all_arms())
    p.add_argument("--out", type=Path, required=True)
    for name in ("next-arms", "summarize"):
        sub.add_parser(name).add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run-arm":
        res = run_arm(a.arm, a.out)
        print(json.dumps({"arm": a.arm, "status": res.get("status")}))
        return 0 if res.get("status") == "complete" or a.arm.startswith("lr_") else 1
    if a.cmd == "next-arms":
        print(" ".join(lr_name(v) for v in next_lrs(lr_results(a.out))))
        return 0
    s = summarize(a.out)
    print(json.dumps(s["choice"], default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
