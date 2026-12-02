"""E-0019 · H02-P1 sweep (T-0038 plan stages C+D): a 100M prefix on data v2, then beta1 x K forks of F.

    python -m physopt.experiments.h02_p1.sweep run-arm --arm ARM --out OUT    # one job, one GH200
    python -m physopt.experiments.h02_p1.sweep analyze --out OUT              # the C1 rule; files only

Arms (manifest: src/physopt/configs/h02_p1/sweep/arms.yaml):

* ``smoke``: the whole pipeline on the GH200 at toy length (prefix 30 steps, a replicate-style row with the
  reference and F K=8 for 20 steps each, dev NLL on 32 sequences). Gates the rest; its numbers are not used.
* ``prefix``: R2, from scratch, ``PREFIX_STEPS`` updates of the recipe ``SWEEP_CONFIG`` (shampoo_refresh F, K=10,
  beta1 0.9); one checkpoint at the last step; dev NLL of that checkpoint (all 980 text dev sequences).
* ``row_b<beta>`` (``ROW_BETAS``): from the prefix checkpoint, ``FORK_STEPS`` updates each of the ``every``
  reference (K = 1, ``ref_b<beta>``) and F at every K of ``KS`` (``F_b<beta>_K<K>``), all with momentum ``beta``,
  on the same batches (the stretch right after the prefix).
* ``rep_b0.9``: the same row for ``REPLICATE_BETA`` on another stretch of the stream (the data cursor advanced by
  ``REPLICATE_OFFSET`` batches, fork seed ``REPLICATE_SEED``): the noise threshold tau.

Every arm writes ``OUT/<arm>/result.json`` and ``OUT/<arm>/manifest.json``. ``analyze`` reads the results
(fetched to this machine) and applies the pre-registered rule (:func:`analyze`), writing ``analysis.json`` and
``analysis.md`` into ``OUT``.

The decision rule (C1 of H-0007, fixed before any number of this experiment exists)
---------------------------------------------------------------------------------------
* Paired excess loss of an arm over its row's reference, per fork step ``t`` (same batch in every arm of a row):
  ``e_t = loss_t(arm) - loss_t(ref)``. Primary quantity ``dL(beta, K)`` = mean of ``e_t`` over the fork steps of
  ``WINDOW`` (611..1221, the second half). An arm that ended by an instability (non-finite loss, update or dev
  NLL, failed refresh) has ``dL = +inf``.
* Noise: ``d_K = dL(0.9, K) - dL_rep(0.9, K)`` for the K whose two values are finite; ``tau = max |d_K|``.
  Fewer than two finite ``d_K``: tau is unavailable and C1 is not evaluable.
* A row has a peak at ``K*`` in ``KS[:-1]`` if ``dL(K*) - dL(K) > tau`` for every larger ``K`` of ``KS`` and for
  the next shorter one (the reference, ``dL = 0``, for the smallest K). Margin = the smallest of these
  differences minus tau.
* Spike check of each peak: the step ``s`` in ``WINDOW`` with the largest paired spike of the peak arm
  (``e_t - median(e_{t-50..t-1})``); the steps within ``SPIKE_EXCLUDE`` of ``s`` are removed from the window of
  every arm of the row, ``dL`` is recomputed (tau unchanged) and the peak must still be found. A peak that does
  not survive is spike-only. A peak whose arm diverged needs no spike check.
* A row's ``K*`` = its surviving peak with the largest margin (ties: the smaller K). A row is valid when its
  reference finished all steps and every other arm finished or diverged.
* All four main row jobs and the replicate must complete with their pairing checks passed before C1 is computed.
* Outcome: ``not_evaluable`` (no tau, or fewer than two valid main rows) -> inconclusive, stop;
  ``no_fingerprint`` (no valid main row has a surviving peak: flat, monotone, or spike-only) -> H-0007 challenged,
  stop; ``holds`` (at least two valid rows have a K*, not all equal, and K* ordered by beta1 is monotone,
  non-decreasing or non-increasing) -> stage E; otherwise ``no_momentum_shift`` (a fingerprint that does not
  move with beta1) -> support impossible, inconclusive, stop.
* Bands for stage E (only when C1 holds): the row with the largest margin, then the row with the largest margin
  among those whose K* differs from the first; ties: the smaller beta1.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from physopt.experiments.h02_p1 import calib
from physopt.experiments.h02_p1.calib import REPO, _environment, _git, _write_json

SWEEP_CONFIG = "src/physopt/configs/h02_p1/sweep/gh200_prefix.yaml"

# --- the pre-registered constants of E-0019 (also in arms.yaml) --------------------------------------
PREFIX_STEPS = 6104  # 100,007,936 tokens (the recipe's protocol.steps; checked by the tests)
FORK_STEPS = 1221  # 20,004,864 tokens per fork
ROW_BETAS: tuple[float, ...] = (0.8, 0.9, 0.95, 0.98)
KS: tuple[int, ...] = (8, 16, 32, 64)
REPLICATE_BETA = 0.9
REPLICATE_SEED = (
    1  # the fork seed that names the replicate pair (RNG only; the data order is the cursor's)
)
REPLICATE_OFFSET = (
    1221  # batches skipped after the restore: the replicate reads the next 1221 batches
)
WINDOW: tuple[int, int] = (611, 1221)  # fork steps, 1-based, inclusive: the second half
DEV_AT: tuple[int, ...] = (610, 1221)  # dev NLL after this many fork steps
SPIKE_WINDOW = 50  # paired spike = e_t minus the median of the previous SPIKE_WINDOW values of e
SPIKE_EXCLUDE = 50  # steps removed on each side of the largest spike in the spike check
REPORT_EVERY = 10  # optimizer reports on non-event steps (events are always reported)
SMOKE_PREFIX_STEPS = 30
# Where the fetched ``OUT/<arm>/`` directories live in the repository; result manifests name their artifacts there.
ARTIFACT_ROOT = "research/work/T-0051/e0019"
SMOKE_FORK_STEPS = 20


@dataclass(frozen=True)
class SweepPlan:
    """Everything an arm needs; the defaults are E-0019's. Tests and the smoke arm shrink it."""

    config: str = SWEEP_CONFIG
    overrides: tuple[str, ...] = ()
    prefix_steps: int = PREFIX_STEPS
    fork_steps: int = FORK_STEPS
    ks: tuple[int, ...] = KS
    replicate_offset: int = REPLICATE_OFFSET
    dev_at: tuple[int, ...] = DEV_AT
    dev_sequences: int | None = None  # None: the whole dev split
    report_every: int = REPORT_EVERY
    window: tuple[int, int] = WINDOW
    artifact_root: str = ARTIFACT_ROOT
    extra: dict[str, Any] = field(default_factory=dict)


SMOKE_PLAN = SweepPlan(
    overrides=(
        f"protocol.steps={SMOKE_PREFIX_STEPS}",
        f"protocol.checkpoint_steps=[{SMOKE_PREFIX_STEPS}]",
        "experiment.tag=h02-p1-e0019-smoke",
    ),
    prefix_steps=SMOKE_PREFIX_STEPS,
    fork_steps=SMOKE_FORK_STEPS,
    ks=(8,),
    replicate_offset=5,
    dev_at=(10, 20),
    dev_sequences=32,
    report_every=1,
    window=(11, 20),
    artifact_root=f"{ARTIFACT_ROOT}/smoke",
)


# --- arm names ---------------------------------------------------------------------------------------
def row_name(beta: float, replicate: bool = False) -> str:
    return f"{'rep' if replicate else 'row'}_b{beta:g}"


def ref_name(beta: float) -> str:
    return f"ref_b{beta:g}"


def f_name(beta: float, k: int) -> str:
    return f"F_b{beta:g}_K{k}"


def arm_identity(arm: str) -> dict[str, Any]:
    """Seed, split and config of ``arm`` exactly as arms.yaml declares them (what ``rl run import-result``
    compares); the smoke's inner prefix and row report the identity of their kind."""
    if arm == "smoke":
        return {"seed": 0, "split": "train (updates), dev (32 sequences)", "config": {}}
    if arm == "prefix" or arm.startswith(("row_", "rep_")):
        return {"seed": 0, "split": "train (updates), dev (evaluation)", "config": {}}
    raise ValueError(f"not an arm of E-0019: {arm!r}")


def all_arms() -> list[str]:
    return ["smoke", "prefix", *(row_name(b) for b in ROW_BETAS), row_name(REPLICATE_BETA, True)]


def parse_row(arm: str) -> tuple[float, bool]:
    kind, _, beta = arm.partition("_b")
    if kind not in ("row", "rep") or not beta:
        raise ValueError(f"not a row arm: {arm!r}")
    b = float(beta)
    if (kind == "row" and b not in ROW_BETAS) or (kind == "rep" and b != REPLICATE_BETA):
        raise ValueError(f"{arm!r} is not an arm of E-0019")
    return b, kind == "rep"


# --- the decision rule (pure functions) -------------------------------------------------------------
INF = math.inf


def window_steps(window: tuple[int, int], exclude: tuple[int, int] | None = None) -> list[int]:
    lo, hi = window
    return [t for t in range(lo, hi + 1) if exclude is None or not exclude[0] <= t <= exclude[1]]


def excess(arm: Mapping[str, Any], ref: Mapping[str, Any], steps: Sequence[int]) -> float | None:
    """Mean paired excess loss of ``arm`` over ``ref`` at the fork ``steps`` (1-based). ``+inf`` for a diverged
    arm, ``None`` when the arm or the reference is not usable (a bug, missing, or the reference diverged)."""
    if ref.get("outcome") != "finished" or arm.get("outcome") not in ("finished", "diverged"):
        return None
    if arm["outcome"] == "diverged":
        return INF
    la, lr = arm["loss"], ref["loss"]
    if not steps or max(steps) > min(len(la), len(lr)):
        return None
    return statistics.fmean(la[t - 1] - lr[t - 1] for t in steps)


def row_excess(
    row: Mapping[str, Any], ks: Sequence[int], steps: Sequence[int]
) -> dict[int, float | None]:
    ref = row["forks"][ref_name(row["beta1"])]
    return {k: excess(row["forks"][f_name(row["beta1"], k)], ref, steps) for k in ks}


def noise_tau(main: Mapping[int, float | None], rep: Mapping[int, float | None]) -> dict[str, Any]:
    d = {
        k: main[k] - rep[k]
        for k in main
        if main[k] is not None
        and rep.get(k) is not None
        and math.isfinite(main[k])  # type: ignore[arg-type]
        and math.isfinite(rep[k])  # type: ignore[arg-type]
    }
    tau = max(abs(v) for v in d.values()) if len(d) >= 2 else None
    return {"d": d, "tau": tau, "n_finite": len(d)}


def find_peaks(
    dl: Mapping[int, float | None], tau: float, ks: Sequence[int]
) -> list[dict[str, Any]]:
    """Every K* of ``ks[:-1]`` whose ``dL`` exceeds that of every larger K and of the next shorter one (the
    reference, 0, for the first) by more than ``tau``."""
    peaks = []
    for i, k in enumerate(ks[:-1]):
        v = dl.get(k)
        if v is None:
            continue
        others: dict[str, float | None] = {str(kk): dl.get(kk) for kk in ks[i + 1 :]}
        others["ref" if i == 0 else str(ks[i - 1])] = 0.0 if i == 0 else dl.get(ks[i - 1])
        if any(o is None for o in others.values()):
            continue
        diffs = {name: v - o for name, o in others.items()}  # type: ignore[operator]
        if all(x > tau for x in diffs.values()):  # inf - inf is nan: not a peak
            peaks.append({"K": k, "margin": min(diffs.values()) - tau, "diffs": diffs})
    return peaks


def paired_spike(
    arm: Mapping[str, Any],
    ref: Mapping[str, Any],
    window: tuple[int, int],
    width: int = SPIKE_WINDOW,
) -> dict[str, Any]:
    """The largest ``e_t - median(e_{t-width..t-1})`` for ``t`` in ``window`` (needs ``t > width``)."""
    e = [a - b for a, b in zip(arm["loss"], ref["loss"], strict=False)]
    best: dict[str, Any] = {"value": None, "step": None}
    for t in window_steps(window):
        if t - 1 < width or t > len(e):
            continue
        v = e[t - 1] - statistics.median(e[t - 1 - width : t - 1])
        if best["value"] is None or v > best["value"]:
            best = {"value": v, "step": t}
    return best


def analyze_row(
    row: Mapping[str, Any],
    tau: float | None,
    ks: Sequence[int] = KS,
    window: tuple[int, int] = WINDOW,
) -> dict[str, Any]:
    beta = row["beta1"]
    forks = row["forks"]
    ref = forks[ref_name(beta)]
    steps = window_steps(window)
    dl = row_excess(row, ks, steps)
    valid = ref.get("outcome") == "finished" and all(
        forks[f_name(beta, k)].get("outcome") in ("finished", "diverged") for k in ks
    )
    out: dict[str, Any] = {"beta1": beta, "valid": valid, "dL": dl, "peaks": [], "k_star": None}
    if not valid or tau is None:
        out["shape"] = "invalid" if not valid else "no_tau"
        return out
    peaks = find_peaks(dl, tau, ks)
    for p in peaks:
        arm = forks[f_name(beta, p["K"])]
        if arm["outcome"] == "diverged":
            p.update(spike=None, survives=True)
            continue
        sp = paired_spike(arm, ref, window)
        if sp["step"] is None:
            p.update(spike=sp, survives=True)
            continue
        cut = (sp["step"] - SPIKE_EXCLUDE, sp["step"] + SPIKE_EXCLUDE)
        dl_cut = row_excess(row, ks, window_steps(window, cut))
        again = {q["K"] for q in find_peaks(dl_cut, tau, ks)}
        p.update(spike=sp, excluded=list(cut), dL_without=dl_cut, survives=p["K"] in again)
    out["peaks"] = peaks
    surviving = [p for p in peaks if p["survives"]]
    if surviving:
        best = max(surviving, key=lambda p: (p["margin"], -p["K"]))
        out["k_star"], out["margin"] = best["K"], best["margin"]
        out["shape"] = "peak"
    elif peaks:
        out["shape"] = "spike_only"
    else:
        out["shape"] = curve_shape([0.0, *(dl[k] for k in ks)], tau)  # type: ignore[list-item]
    return out


def curve_shape(values: Sequence[float], tau: float) -> str:
    """``flat`` (all within tau), ``monotone_up`` (staler is worse, within tau), ``monotone_down``, ``other``."""
    if all(abs(a - b) <= tau for a in values for b in values):
        return "flat"
    pairs = list(itertools.pairwise(values))
    if all(b >= a - tau for a, b in pairs):
        return "monotone_up"
    if all(b <= a + tau for a, b in pairs):
        return "monotone_down"
    return "other"


def monotone(seq: Sequence[int]) -> bool:
    pairs = list(itertools.pairwise(seq))
    return all(a <= b for a, b in pairs) or all(a >= b for a, b in pairs)


def row_complete(row: Mapping[str, Any]) -> bool:
    return row.get("status") == "complete" and not any(row["problems"].values())


def c1_decision(
    rows: Mapping[float, Mapping[str, Any]],
    rep: Mapping[str, Any] | None,
    ks: Sequence[int] = KS,
    window: tuple[int, int] = WINDOW,
) -> dict[str, Any]:
    """The C1 outcome from the main rows ``{beta1: row result}`` and the replicate row (see the module doc)."""
    required = {row_name(b): rows.get(b) for b in ROW_BETAS}
    required[row_name(REPLICATE_BETA, True)] = rep
    incomplete = [name for name, row in required.items() if row is None or not row_complete(row)]
    if incomplete:
        return {
            "outcome": "not_evaluable",
            "meaning": f"Missing or unsuccessful row jobs: {', '.join(incomplete)}",
            "tau": None,
            "noise": {"d": {}, "tau": None, "n_finite": 0},
            "rows": {},
            "replicate": None,
            "valid_rows": [],
            "rows_with_peak": [],
            "k_star_by_beta": {},
            "bands": [],
        }
    assert rep is not None
    steps = window_steps(window)
    noise = noise_tau(row_excess(rows[REPLICATE_BETA], ks, steps), row_excess(rep, ks, steps))
    tau = noise["tau"]
    analysed = {b: analyze_row(r, tau, ks, window) for b, r in sorted(rows.items())}
    valid = [b for b, a in analysed.items() if a["valid"]]
    with_peak = [b for b in valid if analysed[b]["k_star"] is not None]
    k_star = [analysed[b]["k_star"] for b in with_peak]
    if tau is None or len(valid) < 2:
        outcome = "not_evaluable"
    elif not with_peak:
        outcome = "no_fingerprint"
    elif len(with_peak) >= 2 and len(set(k_star)) >= 2 and monotone(k_star):
        outcome = "holds"
    else:
        outcome = "no_momentum_shift"
    bands: list[dict[str, Any]] = []
    if outcome == "holds":
        order = sorted(with_peak, key=lambda b: (-analysed[b]["margin"], b))
        first = order[0]
        second = next(b for b in order if analysed[b]["k_star"] != analysed[first]["k_star"])
        bands = [
            {"beta1": b, "K": analysed[b]["k_star"], "margin": analysed[b]["margin"]}
            for b in (first, second)
        ]
    rep_row = analyze_row(rep, tau, ks, window)
    verdict_hint = {
        "holds": "C1 holds: go to stage E with the bands",
        "no_fingerprint": "no frequency fingerprint: H-0007 challenged, stop",
        "no_momentum_shift": "fingerprint does not move with beta1: support impossible, inconclusive, stop",
        "not_evaluable": "C1 not evaluable: inconclusive, stop",
    }[outcome]
    return {
        "outcome": outcome,
        "meaning": verdict_hint,
        "tau": tau,
        "noise": noise,
        "rows": analysed,
        "replicate": rep_row,
        "valid_rows": valid,
        "rows_with_peak": with_peak,
        "k_star_by_beta": {b: analysed[b]["k_star"] for b in analysed},
        "bands": bands,
    }


# --- secondary quantities (reported, never used by the rule) -----------------------------------------
def phase_profile(
    arm: Mapping[str, Any], ref: Mapping[str, Any], k: int, steps: Sequence[int]
) -> dict[str, Any]:
    """Mean paired excess by preconditioner age for F with period ``k``: fork step ``t`` (1-based) uses the
    preconditioner built ``(t - 1) mod k`` steps earlier (step 1 is an event)."""
    by_age: dict[int, list[float]] = {a: [] for a in range(k)}
    for t in steps:
        if t <= min(len(arm["loss"]), len(ref["loss"])):
            by_age[(t - 1) % k].append(arm["loss"][t - 1] - ref["loss"][t - 1])
    prof = [statistics.fmean(v) if v else float("nan") for v in by_age.values()]
    finite = [x for x in prof if math.isfinite(x)]
    return {
        "mean_by_age": prof,
        "amplitude": (max(finite) - min(finite)) if finite else None,
        "age_of_max": prof.index(max(finite)) if finite else None,
    }


def gradnorm_line_power(
    arm: Mapping[str, Any], ref: Mapping[str, Any], k: int, steps: Sequence[int]
) -> float | None:
    """Periodogram of ``log g_arm - log g_ref`` over ``steps``: power at frequency 1/k (largest of the two
    nearest bins) over the median power of all other non-zero bins."""
    import numpy as np

    ga, gr = arm.get("grad_norm") or [], ref.get("grad_norm") or []
    xs = [
        math.log(ga[t - 1]) - math.log(gr[t - 1])
        for t in steps
        if t <= min(len(ga), len(gr)) and ga[t - 1] > 0 and gr[t - 1] > 0
    ]
    n = len(xs)
    if n < 4 * k:
        return None
    x = np.asarray(xs) - float(np.mean(xs))
    p = np.abs(np.fft.rfft(x)) ** 2
    pos = n / k
    bins = {math.floor(pos), math.ceil(pos)} & set(range(1, len(p)))
    if not bins:
        return None
    line = max(float(p[b]) for b in bins)
    rest = [float(v) for i, v in enumerate(p) if i > 0 and i not in bins]
    med = statistics.median(rest) if rest else 0.0
    return line / med if med > 0 else None


def secondary(row: Mapping[str, Any], ks: Sequence[int], window: tuple[int, int]) -> dict[str, Any]:
    beta = row["beta1"]
    forks = row["forks"]
    ref = forks[ref_name(beta)]
    half = window_steps((1, window[0] - 1))
    steps = window_steps(window)
    out: dict[str, Any] = {}
    for name, arm in forks.items():
        k = arm.get("K")
        item: dict[str, Any] = {
            "outcome": arm.get("outcome"),
            "steps_done": arm.get("steps_done"),
            "dev": arm.get("dev"),
            "dev_minus_ref": {
                s: v - ref["dev"][s]
                for s, v in (arm.get("dev") or {}).items()
                if s in (ref.get("dev") or {}) and v is not None and ref["dev"][s] is not None
            },
            "r_t_median": arm.get("r_t_median"),
            "update_rms_median": arm.get("update_rms_median"),
            "wall_seconds": arm.get("wall_seconds"),
            "failure": arm.get("failure"),
        }
        if (
            name != ref_name(beta)
            and arm.get("outcome") == "finished"
            and ref.get("outcome") == "finished"
        ):
            item["dL_first_half"] = excess(arm, ref, half)
            item["dL_window"] = excess(arm, ref, steps)
            item["paired_spike"] = paired_spike(arm, ref, window)
            if k and k > 1:
                item["phase"] = phase_profile(arm, ref, k, steps)
                item["gradnorm_line_power"] = gradnorm_line_power(arm, ref, k, steps)
        out[name] = item
    return out


# --- runs ---------------------------------------------------------------------------------------------
def load_spec(plan: SweepPlan) -> Any:
    from physopt.experiments.runspec import load_runspec

    cfg = Path(plan.config)
    return load_runspec(cfg if cfg.is_absolute() else REPO / cfg, list(plan.overrides))


def _evaluator(
    spec: Any, plan: SweepPlan, factory: Callable[..., Any] | None
) -> Callable[[Any], dict[str, float]]:
    return (factory or calib.make_dev_evaluator)(spec, plan.dev_sequences)


def run_prefix(
    out_dir: Path,
    plan: SweepPlan = SweepPlan(),
    *,
    evaluator_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """R2: ``plan.prefix_steps`` updates from scratch; the checkpoint at the last step; its dev NLL."""
    from physopt.experiments.driver import run_training
    from physopt.experiments.evidence import read_jsonl
    from physopt.experiments.ledger import RunLedger
    from physopt.methods.h02_refresh.forks import checkpoint_arm
    from physopt.runtime.checkpoint import file_digest
    from physopt.runtime.dist import init_dist

    out_dir.mkdir(parents=True, exist_ok=True)
    spec = load_spec(plan)
    if spec.protocol.steps != plan.prefix_steps or spec.protocol.checkpoint_steps != (
        plan.prefix_steps,
    ):
        raise ValueError("the recipe's protocol.steps / checkpoint_steps differ from the plan")
    if spec.protocol.final_checkpoint:
        raise ValueError("final_checkpoint must be false (forks would save checkpoints)")
    data = calib.check_data(spec.data.manifest) if spec.data.kind == "fixed_tokens" else None
    env = init_dist(spec.runtime.device)
    environment = {**_environment(), "data": data}
    t0 = time.perf_counter()
    run = run_training(spec, env, root=out_dir / "runs", ledger=RunLedger(out_dir / "ledger.jsonl"))
    wall = time.perf_counter() - t0
    cfg = {
        "arm": "prefix",
        "runspec": plan.config,
        "overrides": list(plan.overrides),
        "runspec_digest": spec.digest(),
        "matrix": dict(spec.optimizer.matrix or {}),
        "adamw_lr": spec.optimizer.lr,
        "steps": plan.prefix_steps,
    }
    result: dict[str, Any] = {
        "arm": "prefix",
        "config": cfg,
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "environment": environment,
        "run_id": run.run_id,
        "run_dir": str(run.run_dir),
        "exit_reason": run.exit_reason,
        "clock": run.clock,
        "wall_seconds": wall,
    }
    ok = (
        run.ok and run.checkpoint is not None and run.clock["successful_steps"] == plan.prefix_steps
    )
    if ok:
        ckpt = Path(run.checkpoint)
        result.update(
            checkpoint=str(ckpt),
            checkpoint_manifest_digest=file_digest(ckpt / "manifest.json"),
            checkpoint_arm=checkpoint_arm(ckpt),
        )
        result["dev_nll"] = evaluate_checkpoint(ckpt, spec, plan, evaluator_factory)
    losses = [r["loss"] for r in read_jsonl(Path(run.run_dir) / "metrics.jsonl") if "loss" in r]
    result.update(
        status="complete"
        if ok and math.isfinite(result.get("dev_nll", {}).get("nll", math.nan))
        else "failed",
        logged_losses=len(losses),
        train_loss_last_logged_100_mean=statistics.fmean(losses[-100:]) if losses else None,
        max_spike_logged=calib.max_spike(losses),
    )
    _write_json(out_dir / "result.json", result)
    run_rel = Path(run.run_dir).relative_to(out_dir)  # the run's evidence, not its checkpoint
    calib._manifest(
        out_dir,
        "prefix",
        result["status"],
        arm_identity("prefix"),
        cfg,
        {
            "dev_nll": result.get("dev_nll", {}).get("nll", math.nan),
            "wall_seconds": wall,
            "steps": float(run.clock["successful_steps"]),
            "tokens": float(run.clock["committed_main_tokens"]),
        },
        (
            "result.json",
            *(f"{run_rel}/{f}" for f in ("manifest.json", "cost.json", "metrics.jsonl")),
        ),
        artifact_root=plan.artifact_root,
    )
    return result


def evaluate_checkpoint(
    ckpt: Path, spec: Any, plan: SweepPlan, evaluator_factory: Callable[..., Any] | None
) -> dict[str, float]:
    """Dev NLL of a checkpoint in a fresh Runner (also shows that the checkpoint restores)."""
    from physopt.experiments.evidence import RunDir
    from physopt.experiments.p1_forks import _build_runner
    from physopt.runtime.checkpoint import load_checkpoint
    from physopt.runtime.dist import init_dist

    env = init_dist(spec.runtime.device)
    runner = _build_runner(spec, env, RunDir(ckpt.parent.parent, writer=False))
    load_checkpoint(runner, ckpt, mode="resume", expected_runspec_digest=spec.digest())
    return _evaluator(spec, plan, evaluator_factory)(runner)


class GuardedStep:
    """``ForkArm.step``: one main training attempt; the dev NLL after the fork steps ``dev_at``; a failure is
    classified (instability or bug) into the ``h02_failure`` event before it propagates to ``run_fork_grid``."""

    def __init__(
        self, evaluate: Callable[[Any], dict[str, float]], dev_at: Sequence[int], start_steps: int
    ):
        self.evaluate, self.dev_at, self.start = evaluate, set(dev_at), start_steps

    def __call__(self, context: Any) -> Any:
        runner = context.runner
        n = runner.clock.successful_steps - self.start + 1
        try:
            r = runner.train_step()
        except Exception as exc:
            cause = calib.instability_cause(exc)
            context.evidence.event(
                "h02_failure",
                {
                    "fork_step": n,
                    "instability": cause is not None,
                    "error": f"{type(exc).__name__}: {exc}",
                    "cause": None if cause is None else f"{type(cause).__name__}: {cause}",
                },
            )
            raise
        done = runner.clock.successful_steps - self.start
        if r.accepted and done in self.dev_at:
            ev = self.evaluate(runner)
            context.evidence.event("h02_dev", {"fork_step": done, **ev})
            if not math.isfinite(ev["nll"]):
                context.evidence.event(
                    "h02_failure",
                    {
                        "fork_step": done,
                        "instability": True,
                        "error": "non-finite dev NLL",
                        "cause": "dev",
                    },
                )
                raise FloatingPointError(f"non-finite dev NLL after fork step {done}")
        return r


def row_forks(
    beta: float, plan: SweepPlan, step: GuardedStep, cursor_offsets: Mapping[int, int]
) -> list[Any]:
    from physopt.experiments.p1_forks import ForkArm
    from physopt.methods.h02_refresh.forks import ArmSettings, ForkSetup

    settings = [(ref_name(beta), ArmSettings("every", 1, beta1=beta))]
    settings += [(f_name(beta, k), ArmSettings("F", k, beta1=beta)) for k in plan.ks]
    return [
        ForkArm(
            name,
            plan.fork_steps,
            None,
            setup=ForkSetup(
                s,
                timing=False,
                update_rms=True,
                r_t=True,
                report_every=plan.report_every,
                cursor_offsets=cursor_offsets,
            ),
            step=step,
        )
        for name, s in settings
    ]


def _fork_record(attempt: Mapping[str, Any], k: int | None) -> dict[str, Any]:
    """What the analysis needs from one fork's evidence directory."""
    from physopt.experiments.evidence import read_jsonl

    d = Path(attempt["evidence_dir"])
    steps = [r for r in read_jsonl(d / "metrics.jsonl") if r.get("metric") == "main_step"]
    events = list(read_jsonl(d / "events.jsonl"))
    failures = [e for e in events if e.get("event") == "h02_failure"]
    dev = {int(e["fork_step"]): e["nll"] for e in events if e.get("event") == "h02_dev"}
    reports = [
        e["reports"]["shampoo_refresh"] for e in events if e.get("event") == "optimizer_report"
    ]
    r_t = [r["r_t"]["median"] for r in reports if r.get("event") and r.get("r_t")]
    rms = [r["update_rms"] for r in reports if r.get("update_rms")]
    arm_json = d / "h02_arm.json"
    if attempt["status"] == "finished":
        outcome = "finished"
    elif failures and all(f["instability"] for f in failures):
        outcome = "diverged"
    else:
        outcome = "error"  # a bug, a resource stop or a missing record: not a result
    return {
        "arm": attempt["arm"],
        "K": k,
        "run_id": attempt["run_id"],
        "evidence_dir": str(d),
        "status": attempt["status"],
        "exit_reason": attempt.get("exit_reason"),
        "outcome": outcome,
        "failure": failures[-1] if failures else None,
        "steps_done": len(steps),
        "pairing": (attempt.get("pairing") or {}).get("status"),
        "loss": [s["loss"] for s in steps],
        "grad_norm": [s.get("grad_norm") for s in steps],
        "dev": dev,
        "r_t_median": statistics.median(r_t) if r_t else None,
        "events_with_r_t": len(r_t),
        "update_rms_median": {
            g: statistics.median(x[g] for x in rms if g in x)
            for g in sorted({g for x in rms for g in x})
        }
        if rms
        else {},
        "effective": json.loads(arm_json.read_text()).get("effective")
        if arm_json.exists()
        else None,
        "wall_seconds": attempt.get("wall_seconds"),
        "committed_main_tokens": attempt.get("committed_main_tokens"),
    }


def run_row(
    arm: str,
    out: Path,
    plan: SweepPlan = SweepPlan(),
    *,
    prefix_dir: Path | None = None,
    beta: float | None = None,
    replicate: bool | None = None,
    evaluator_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """One row of forks from the prefix checkpoint recorded in ``prefix_dir/result.json``."""
    from physopt.experiments.ledger import RunLedger
    from physopt.experiments.runspec import RunSpec
    from physopt.methods.h02_refresh.forks import run_h02_forks
    from physopt.runtime.checkpoint import file_digest, read_manifest
    from physopt.runtime.dist import init_dist

    if beta is None or replicate is None:
        beta, replicate = parse_row(arm)
    out_dir = out / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = json.loads(((prefix_dir or out / "prefix") / "result.json").read_text())
    if prefix.get("status") != "complete":
        raise RuntimeError("the prefix has no complete result")
    ckpt = Path(prefix["checkpoint"])
    if file_digest(ckpt / "manifest.json") != prefix["checkpoint_manifest_digest"]:
        raise RuntimeError(f"{ckpt}: manifest differs from the one the prefix recorded")
    manifest = read_manifest(ckpt)
    spec = RunSpec.from_dict(manifest["runspec"])
    data = calib.check_data(spec.data.manifest) if spec.data.kind == "fixed_tokens" else None
    env = init_dist(spec.runtime.device)
    environment = {**_environment(), "data": data}
    seed = REPLICATE_SEED if replicate else None
    offsets = {REPLICATE_SEED: plan.replicate_offset} if replicate else {}
    step = GuardedStep(
        _evaluator(spec, plan, evaluator_factory),
        plan.dev_at,
        manifest["clock"]["successful_steps"],
    )
    forks = row_forks(beta, plan, step, offsets)
    t0 = time.perf_counter()
    report = run_h02_forks(
        [ckpt],
        forks,
        root=out_dir / "forks",
        fork_seeds=[seed],
        ledger=RunLedger(out_dir / "ledger.jsonl"),
        env=env,
    )
    wall = time.perf_counter() - t0
    attempts = {a["arm"]: a for a in report["attempts"] if a["grid_trial"] == report["grid_trial"]}
    ks = {ref_name(beta): 1, **{f_name(beta, k): k for k in plan.ks}}
    records = {name: _fork_record(attempts[name], ks[name]) for name in ks if name in attempts}
    missing = sorted(set(ks) - set(records))
    errors = sorted(n for n, r in records.items() if r["outcome"] == "error")
    short = sorted(
        n
        for n, r in records.items()
        if r["outcome"] == "finished" and r["steps_done"] != plan.fork_steps
    )
    n_finished = sum(r["outcome"] == "finished" for r in records.values())
    unpaired = (
        sorted(  # same batches in every arm of the row (run_fork_grid compares the sample ids)
            n
            for n, r in records.items()
            if r["pairing"] == "mismatch"
            or (
                r["outcome"] == "finished"
                and n_finished >= 2
                and r["pairing"] not in ("matched", "matched_prefix")
            )
        )
    )
    status = "complete" if not (missing or errors or short or unpaired) else "failed"
    cfg = {
        "arm": arm,
        "beta1": beta,
        "replicate": replicate,
        "fork_seed": seed,
        "cursor_offset_batches": offsets.get(REPLICATE_SEED, 0),
        "ks": list(plan.ks),
        "fork_steps": plan.fork_steps,
        "dev_at": list(plan.dev_at),
        "dev_sequences": plan.dev_sequences,
        "checkpoint": str(ckpt),
        "checkpoint_manifest_digest": prefix["checkpoint_manifest_digest"],
        "runspec_digest": spec.digest(),
    }
    result = {
        "arm": arm,
        "status": status,
        "beta1": beta,
        "replicate": replicate,
        "config": cfg,
        "problems": {"missing": missing, "errors": errors, "short": short, "unpaired": unpaired},
        "forks": records,
        "grid_trial": report["grid_trial"],
        "parent_unchanged": report["parent_unchanged"],
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain")),
        "environment": environment,
        "wall_seconds": wall,
    }
    _write_json(out_dir / "result.json", result)
    metrics: dict[str, float] = {"wall_seconds": wall, "failed": float(status != "complete")}
    for name, r in records.items():
        metrics[f"{name}.steps_done"] = float(r["steps_done"])
        metrics[f"{name}.diverged"] = float(r["outcome"] == "diverged")
        if r["dev"].get(plan.fork_steps) is not None:
            metrics[f"{name}.dev_nll_end"] = float(r["dev"][plan.fork_steps])
    calib._manifest(
        out_dir,
        arm,
        status,
        arm_identity(arm),
        cfg,
        metrics,
        ("result.json", "forks/summary.json"),
        artifact_root=plan.artifact_root,
    )
    return result


def run_smoke(out: Path, *, evaluator_factory: Callable[..., Any] | None = None) -> dict[str, Any]:
    """The pipeline at toy length on the real recipe: prefix, then a replicate-style row (offset, fork seed)."""
    out_dir = out / "smoke"
    pre = run_prefix(out_dir / "prefix", SMOKE_PLAN, evaluator_factory=evaluator_factory)
    row = None
    if pre["status"] == "complete":
        row = run_row(
            "rep_smoke",
            out_dir,
            SMOKE_PLAN,
            prefix_dir=out_dir / "prefix",
            beta=0.95,
            replicate=True,
            evaluator_factory=evaluator_factory,
        )
    ok = (
        pre["status"] == "complete"
        and row is not None
        and row["status"] == "complete"
        and all(
            r["outcome"] == "finished" and set(r["dev"]) == set(SMOKE_PLAN.dev_at)
            for r in row["forks"].values()
        )
    )
    walls = {n: r["wall_seconds"] for n, r in (row or {}).get("forks", {}).items()}
    res = {
        "arm": "smoke",
        "status": "complete" if ok else "failed",
        "prefix": {
            k: pre.get(k)
            for k in ("status", "exit_reason", "dev_nll", "wall_seconds", "checkpoint")
        },
        "row": row
        and {"status": row["status"], "problems": row["problems"], "fork_wall_seconds": walls},
        "commit": _git("rev-parse", "HEAD"),
    }
    _write_json(out_dir / "result.json", res)
    calib._manifest(
        out_dir,
        "smoke",
        res["status"],
        arm_identity("smoke"),
        {"plan": asdict(SMOKE_PLAN)},
        {"failed": float(not ok), **{f"{n}.wall_seconds": float(w or 0) for n, w in walls.items()}},
        ("result.json",),
        artifact_root=ARTIFACT_ROOT,
    )
    return res


def run_arm(arm: str, out: Path) -> dict[str, Any]:
    if arm == "smoke":
        return run_smoke(out)
    if arm == "prefix":
        smoke = out / "smoke" / "result.json"
        if not smoke.exists() or json.loads(smoke.read_text()).get("status") != "complete":
            raise SystemExit("the smoke arm has no complete result in OUT/smoke: run it first")
        return run_prefix(out / "prefix")
    parse_row(arm)
    return run_row(arm, out)


# --- analysis -------------------------------------------------------------------------------------------
def load_results(
    out: Path,
) -> tuple[dict[float, dict[str, Any]], dict[str, Any] | None, dict[str, Any] | None]:
    rows = {}
    for b in ROW_BETAS:
        p = out / row_name(b) / "result.json"
        if p.exists():
            rows[b] = json.loads(p.read_text())
    rp = out / row_name(REPLICATE_BETA, True) / "result.json"
    pp = out / "prefix" / "result.json"
    return (
        rows,
        (json.loads(rp.read_text()) if rp.exists() else None),
        (json.loads(pp.read_text()) if pp.exists() else None),
    )


def analyze(out: Path, plan: SweepPlan = SweepPlan()) -> dict[str, Any]:
    rows, rep, prefix = load_results(out)
    missing = [row_name(b) for b in ROW_BETAS if b not in rows] + (
        [] if rep else [row_name(REPLICATE_BETA, True)]
    )
    decision = c1_decision(rows, rep, plan.ks, plan.window)
    present = {row_name(b): r for b, r in sorted(rows.items())}
    if rep is not None:
        present[row_name(REPLICATE_BETA, True)] = rep
    sec = {
        name: secondary(r, plan.ks, plan.window) for name, r in present.items() if row_complete(r)
    }
    analysis = {
        "c1": decision,
        "missing_rows": missing,
        "prefix": prefix
        and {
            k: prefix.get(k)
            for k in (
                "status",
                "dev_nll",
                "clock",
                "wall_seconds",
                "train_loss_last_logged_100_mean",
                "max_spike_logged",
                "checkpoint",
                "checkpoint_arm",
                "commit",
            )
        },
        "secondary": sec,
        "row_status": {name: (r["status"], r["problems"]) for name, r in present.items()},
        "costs_gpu_hours": {
            "prefix": (prefix or {}).get("wall_seconds", 0) / 3600,
            "rows": sum(r["wall_seconds"] for r in present.values()) / 3600,
        },
        "commit_of_analysis": _git("rev-parse", "HEAD"),
    }
    _write_json(out / "analysis.json", analysis)
    (out / "analysis.md").write_text(render(analysis, plan))
    return analysis


def _f(x: Any, nd: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, float):
        return "inf" if x == INF else f"{x:.{nd}f}"
    return str(x)


def render(a: Mapping[str, Any], plan: SweepPlan = SweepPlan()) -> str:
    c1 = a["c1"]
    md = [
        "# E-0019 analysis (C1 of H-0007)",
        "",
        f"**outcome: {c1['outcome']}** — {c1['meaning']}",
        "",
        f"tau = {_f(c1['tau'], 5)} (replicate d_K: { {k: round(v, 5) for k, v in c1['noise']['d'].items()} })",
        "",
        (
            "dL(beta, K) = mean paired excess train loss over the reference, fork steps "
            f"{plan.window[0]}..{plan.window[1]}"
        ),
        "",
        "| beta1 | " + " | ".join(f"K={k}" for k in plan.ks) + " | shape | K* | margin |",
        "|---|" + "---|" * len(plan.ks) + "---|---|---|",
    ]
    for b, r in c1["rows"].items():
        md.append(
            f"| {b} | "
            + " | ".join(_f(r["dL"].get(k), 5) for k in plan.ks)
            + f" | {r.get('shape')} | {_f(r.get('k_star'))} | {_f(r.get('margin'), 5)} |"
        )
    if c1.get("replicate"):
        r = c1["replicate"]
        md.append(
            f"| rep {r['beta1']} | "
            + " | ".join(_f(r["dL"].get(k), 5) for k in plan.ks)
            + f" | {r.get('shape')} | {_f(r.get('k_star'))} | {_f(r.get('margin'), 5)} |"
        )
    md += ["", f"bands for stage E: {c1['bands']}", "", "## Peaks and spike checks", ""]
    for b, r in c1["rows"].items():
        for p in r["peaks"]:
            md.append(
                f"- beta1 {b}, K* {p['K']}: margin {_f(p['margin'], 5)}, survives spike check: "
                f"{p['survives']}, spike {p.get('spike')}"
            )
    md += [
        "",
        "## Secondary (not used by the rule)",
        "",
        (
            "| row | arm | outcome | dL 1st half | dL window | dev end - ref | phase amplitude "
            "| grad-norm line power | R_t median | wall s |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row, arms in a["secondary"].items():
        for n, s in arms.items():
            dev = (s.get("dev_minus_ref") or {}).get(str(plan.fork_steps))  # JSON keys
            md.append(
                f"| {row} | {n} | {s['outcome']} | {_f(s.get('dL_first_half'), 5)} | "
                f"{_f(s.get('dL_window'), 5)} | {_f(dev, 5)} | {_f((s.get('phase') or {}).get('amplitude'), 5)} | "
                f"{_f(s.get('gradnorm_line_power'), 2)} | {_f(s.get('r_t_median'), 4)} | {_f(s.get('wall_seconds'), 0)} |"
            )
    pre = a.get("prefix") or {}
    md += [
        "",
        f"prefix: {pre.get('status')}, dev NLL {pre.get('dev_nll')}, wall {pre.get('wall_seconds')}",
        f"GPU hours: {a['costs_gpu_hours']}",
        "",
    ]
    return "\n".join(md)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run-arm")
    p.add_argument("--arm", required=True, choices=all_arms())
    p.add_argument("--out", type=Path, required=True)
    sub.add_parser("analyze").add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run-arm":
        res = run_arm(a.arm, a.out)
        print(json.dumps({"arm": a.arm, "status": res.get("status")}))
        return 0 if res.get("status") == "complete" else 1
    s = analyze(a.out)
    print(json.dumps({"outcome": s["c1"]["outcome"], "bands": s["c1"]["bands"]}, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
