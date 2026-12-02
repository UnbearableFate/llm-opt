"""Gate-1 analysis (research/work/T-0041/plan.md section 2), exactly as written there.

* ``V`` = token-weighted mean NLL over the dev sequences: ``sum(nll_sum) / sum(n_tokens)``.
* ``Delta_base = V_0 - V_full(H)``. Paired bootstrap over dev sequences (10,000 resamples, seed 0;
  one resample of sequence indices is applied to every arm and to ``V_0``): the improvement is
  *identifiable* at horizon ``H`` iff the 2.5 % quantile of the bootstrap ``Delta_base`` is > 0.
  Primary ``H = 128``. A checkpoint not identifiable there needs its gate branches (full, proj8,
  proj16) extended to 512 steps and is judged at 512; still not identifiable: excluded.
* Retention ``R_{r,c} = (V_0 - V_proj_r) / (V_0 - V_full)`` at the checkpoint's horizon; the point
  estimate is the gate, a 95 % paired-bootstrap interval is reported (resamples with a
  non-positive bootstrap ``Delta_base`` leave ``R`` undefined and are counted, not dropped silently).
* ``G1_r`` holds iff >= 2 checkpoints are identifiable and ``R_{r,c} >= 0.9`` at every identifiable
  checkpoint. Gate 1 passes iff ``G1_8`` or ``G1_16``; fewer than 2 identifiable checkpoints:
  undetermined; otherwise fails.

``gate1`` is final unless a checkpoint still awaits its extension (a provisional "pass" or
"undetermined" can still change; a "fail" with >= 2 identifiable checkpoints cannot).
Descriptive rows: ``comp8``, ``fresh8``, ``fresh16``, retention at the intermediate steps,
captured fractions, sketch-vs-exact principal angles, the replay comparison, and the
run-validity checks (which are not gates).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from physopt.experiments.h07_p1.arms import read_arm_evals
from physopt.experiments.h07_p1.config import Gate1Config

Evals = dict[
    str, dict[int, tuple[np.ndarray, np.ndarray]]
]  # arm -> branch step -> (nll_sum, tokens)

GATE_ARMS = ("full", "proj8", "proj16")
DESCRIPTIVE_ARMS = ("comp8", "fresh8", "fresh16")
SPAN_TOLERANCE = 1e-5  # run validity: projected displacement relative residual


def bootstrap_counts(n: int, resamples: int, seed: int) -> np.ndarray:
    """Multinomial resample counts, shape ``(resamples, n)``: ``n`` draws with replacement."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=resamples)


def value(nll: np.ndarray, tokens: np.ndarray) -> float:
    return float(nll.sum() / tokens.sum())


def boot_values(nll: np.ndarray, tokens: np.ndarray, counts: np.ndarray) -> np.ndarray:
    return (counts @ nll) / (counts @ tokens.astype(np.float64))


def _interval(samples: np.ndarray, alpha: float) -> list[float | None]:
    finite = samples[np.isfinite(samples)]
    if finite.size == 0:
        return [None, None]
    lo, hi = np.quantile(finite, [alpha / 2, 1 - alpha / 2])
    return [float(lo), float(hi)]


def _check_pairing(evals: Evals) -> int:
    """All arrays cover the same sequences in the same order; returns their number."""
    sizes = {nll.size for steps in evals.values() for nll, _ in steps.values()}
    if len(sizes) != 1:
        raise ValueError(f"evaluations cover different numbers of sequences: {sorted(sizes)}")
    reference = None
    for steps in evals.values():
        for _, tokens in steps.values():
            if reference is None:
                reference = tokens
            elif not np.array_equal(reference, tokens):
                raise ValueError("per-sequence token counts differ between evaluations")
    return sizes.pop()


def retention(v0: float, v_arm: float, v_full: float) -> float | None:
    delta = v0 - v_full
    return None if not delta > 0 else (v0 - v_arm) / delta


def analyze_checkpoint(
    primary: Evals,
    extended: Evals | None,
    *,
    counts: np.ndarray,
    ranks: tuple[int, ...] = (8, 16),
    alpha: float = 0.05,
    horizon: int | None = None,
    extension_horizon: int | None = None,
) -> dict[str, Any]:
    """Identifiability, retention and descriptive rows of one checkpoint.

    ``primary`` holds every arm's evaluations at the primary horizon's steps (and ``full`` at step
    0, the fork); ``extended`` the extension run's (full, proj8, proj16 at 512), if it exists.

    ``horizon`` / ``extension_horizon`` are the configured ones. When given, a run whose ``full``
    evaluations stop elsewhere (a crashed or truncated arm) is ``incomplete`` instead of being
    judged at the step it happened to reach; so is a checkpoint whose ``proj{r}`` arm has no
    evaluation at the judged horizon. ``problems`` says which."""
    n = _check_pairing(primary)
    if (
        extended is not None
        and _check_pairing({**primary, **{f"ext:{k}": v for k, v in extended.items()}}) != n
    ):
        raise ValueError("extension evaluations cover different sequences")
    if counts.shape[1] != n:
        raise ValueError("bootstrap counts and evaluations disagree on the number of sequences")
    v0_nll, v0_tok = primary["full"][0]
    v0 = value(v0_nll, v0_tok)
    v0_boot = boot_values(v0_nll, v0_tok, counts)

    def delta_at(evals: Evals, horizon: int) -> dict[str, Any]:
        nll, tok = evals["full"][horizon]
        boot = v0_boot - boot_values(nll, tok, counts)
        lo, hi = _interval(boot, alpha)
        point = v0 - value(nll, tok)
        return {
            "horizon": horizon,
            "v_full": value(nll, tok),
            "delta_base": point,
            "delta_base_interval": [lo, hi],
            "identifiable": bool(lo is not None and lo > 0),
        }

    def retention_row(evals: Evals, arm: str, horizon: int) -> dict[str, Any]:
        nll, tok = evals[arm][horizon]
        f_nll, f_tok = evals["full"][horizon]
        v_arm, v_full = value(nll, tok), value(f_nll, f_tok)
        point = retention(v0, v_arm, v_full)
        denom = v0_boot - boot_values(f_nll, f_tok, counts)
        num = v0_boot - boot_values(nll, tok, counts)
        defined = denom > 0
        boot = np.where(defined, num / np.where(defined, denom, 1.0), np.nan)
        return {
            "horizon": horizon,
            "v_arm": v_arm,
            "retention": point,
            "interval": _interval(boot, alpha),
            "resamples_undefined": int((~defined).sum()),
        }

    problems: list[str] = []
    primary_h = max(primary["full"])
    if horizon is not None and primary_h != horizon:
        problems.append(
            f"the primary full-arm evaluations end at step {primary_h}, the configured horizon is {horizon}"
        )
    primary_delta = delta_at(primary, primary_h)
    judged_evals, judged_h, status = primary, primary_h, "identifiable"
    extension: dict[str, Any] | None = None
    if not primary_delta["identifiable"]:
        if extended is not None and "full" in extended and max(extended["full"]) > primary_h:
            ext_h = max(extended["full"])
            if extension_horizon is not None and ext_h != extension_horizon:
                problems.append(
                    f"the extension full-arm evaluations end at step {ext_h}, "
                    f"the configured extension horizon is {extension_horizon}"
                )
            extension = delta_at(extended, ext_h)
            judged_evals, judged_h = extended, ext_h
            status = "identifiable" if extension["identifiable"] else "excluded"
        else:
            status = "needs_extension"
    judged_delta = extension if extension is not None else primary_delta

    gate: dict[str, Any] = {}
    if status != "needs_extension":
        for r in ranks:
            arm = f"proj{r}"
            if arm in judged_evals and judged_h in judged_evals[arm]:
                gate[arm] = retention_row(judged_evals, arm, judged_h)
            else:
                problems.append(f"{arm} has no evaluation at the judged step {judged_h}")
    if problems:
        status = "incomplete"
    descriptive: dict[str, Any] = {}
    for arm in primary:
        if arm == "full":
            continue
        steps = sorted(s for s in primary[arm] if s > 0 and s in primary["full"])
        descriptive[arm] = {str(s): retention_row(primary, arm, s) for s in steps}
    curves = {
        arm: {str(s): value(*primary[arm][s]) for s in sorted(primary[arm])} for arm in primary
    }
    return {
        "v0": v0,
        "sequences": n,
        "tokens": int(v0_tok.sum()),
        "primary": primary_delta,
        "extension": extension,
        "status": status,
        "judged_horizon": judged_h if status not in ("needs_extension", "incomplete") else None,
        "problems": problems,
        "judged": judged_delta,
        "gate_retention": gate,
        "retention_by_step": descriptive,
        "v_curves": curves,
    }


def gate1(
    checkpoints: Mapping[str, Mapping[str, Any]],
    *,
    ranks: tuple[int, ...] = (8, 16),
    threshold: float = 0.9,
    expected: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Apply the gate rule to ``analyze_checkpoint`` results (by checkpoint name).

    ``expected`` names every checkpoint the gate is about (the config's forks; default: those
    given). The outcome is ``final`` only when none is missing, incomplete or waiting for its
    extension; a ``fail`` is final regardless, since further checkpoints can only add conditions."""
    identifiable = [c for c, res in checkpoints.items() if res["status"] == "identifiable"]
    waiting = [c for c, res in checkpoints.items() if res["status"] == "needs_extension"]
    excluded = [c for c, res in checkpoints.items() if res["status"] == "excluded"]
    incomplete = [c for c, res in checkpoints.items() if res["status"] == "incomplete"]
    missing = [
        c for c in (expected if expected is not None else checkpoints) if c not in checkpoints
    ]
    per_rank: dict[str, Any] = {}
    for r in ranks:
        arm = f"proj{r}"
        values = {
            c: (checkpoints[c]["gate_retention"].get(arm) or {}).get("retention")
            for c in identifiable
        }
        holds = len(identifiable) >= 2 and all(
            v is not None and v >= threshold for v in values.values()
        )
        per_rank[str(r)] = {
            "retention_by_checkpoint": values,
            "holds": bool(holds),
            "failing": [c for c, v in values.items() if v is None or v < threshold],
        }
    if len(identifiable) < 2:
        outcome = "undetermined"
    elif any(per_rank[str(r)]["holds"] for r in ranks):
        outcome = "pass"
    else:
        outcome = "fail"
    final = (not waiting and not incomplete and not missing) or outcome == "fail"
    return {
        "outcome": outcome,
        "final": bool(final),
        "identifiable_checkpoints": identifiable,
        "excluded_checkpoints": excluded,
        "awaiting_extension": waiting,
        "incomplete_checkpoints": incomplete,
        "missing_checkpoints": missing,
        "threshold": threshold,
        "by_rank": per_rank,
        "rule": (
            "G1_r: >= 2 identifiable checkpoints and R >= threshold at every identifiable one; "
            "pass iff G1_8 or G1_16; < 2 identifiable: undetermined"
        ),
    }


# ---- reading a run's outputs -----------------------------------------------------------------
def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.is_file() else None


def load_evals(root: Path, fork: str, tag: str) -> Evals | None:
    eval_dir = Path(root) / fork / tag / "eval"
    if not eval_dir.is_dir():
        return None
    out: Evals = {}
    for arm_dir in sorted(p for p in eval_dir.iterdir() if p.is_dir()):
        steps = read_arm_evals(eval_dir, arm_dir.name)
        if steps:
            out[arm_dir.name] = {s: (e["nll_sum"], e["n_tokens"]) for s, e in steps.items()}
    return out or None


def _grid_validity(summary: dict[str, Any] | None) -> dict[str, Any]:
    if summary is None:
        return {"available": False}
    trial = summary.get("grid_trial")
    rows = [r for r in summary["attempts"] if r.get("grid_trial") == trial]
    by_arm = {r["arm"]: r for r in rows}

    def field(name: str) -> dict[str, Any]:
        return {arm: row.get(name) for arm, row in by_arm.items()}

    deltas = {arm: row.get("clock_delta") for arm, row in by_arm.items()}
    equal_clock = len({json.dumps(d, sort_keys=True) for d in deltas.values()}) <= 1
    backward = {
        arm: ((row.get("work") or {}).get("runner") or {}).get("backward_passes")
        for arm, row in by_arm.items()
    }
    decay = {arm: (row.get("clock") or {}).get("cumulative_decay") for arm, row in by_arm.items()}
    return {
        "available": True,
        "ok": bool(summary.get("ok")),
        "status": field("status"),
        "exit_reason": field("exit_reason"),
        "pairing": {arm: (row.get("pairing") or {}).get("status") for arm, row in by_arm.items()},
        "clock_delta_equal_across_arms": bool(equal_clock),
        "backward_passes": backward,
        "backward_passes_equal": len(set(backward.values())) <= 1,
        "cumulative_decay": decay,
        "cumulative_decay_equal": len(set(decay.values())) <= 1,
        "all_finished": all(row.get("status") == "finished" for row in rows),
    }


def _arm_validity(root: Path, fork: str, tag: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    eval_dir = Path(root) / fork / tag / "eval"
    if not eval_dir.is_dir():
        return out
    for arm_dir in sorted(p for p in eval_dir.iterdir() if p.is_dir()):
        info = _read_json(arm_dir / "arm.json")
        if info is not None:
            out[arm_dir.name] = {
                k: info.get(k)
                for k in (
                    "mean_captured",
                    "mean_captured_by_rank",
                    "outside_span_projected_max",
                    "outside_span_realized_max",
                    "inside_span_projected_max",
                    "inside_span_realized_max",
                    "projection",
                    "evaluation",
                    "basis_bytes",
                )
            }
    return out


def _series_summary(root: Path, fork: str, ranks: tuple[int, ...]) -> dict[str, Any]:
    path = Path(root) / fork / "replay" / "window_series.npz"
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as z:
        out: dict[str, Any] = {"window_steps": int(z["step"].size)}
        for r in ranks:
            cap = z[f"captured_r{r}"]
            half = cap.size // 2
            out[f"captured_r{r}"] = {
                "mean": float(cap.mean()),
                "min": float(cap.min()),
                "max": float(cap.max()),
                "first_half_mean": float(cap[:half].mean()) if half else None,
                "second_half_mean": float(cap[half:].mean()),
            }
        return out


def analyze(cfg: Gate1Config, root: Path, forks: list[str] | None = None) -> dict[str, Any]:
    """Read every fork's outputs under ``root`` and write ``summary.json`` / ``summary.md``."""
    root = Path(root)
    names = forks or [f.name for f in cfg.forks]
    n_cache: dict[int, np.ndarray] = {}
    results: dict[str, Any] = {}
    validity: dict[str, Any] = {}
    for name in names:
        primary = load_evals(root, name, "primary")
        if primary is None or "full" not in primary or 0 not in primary["full"]:
            continue
        extended = load_evals(root, name, "ext")
        n = next(iter(primary["full"].values()))[0].size
        if n not in n_cache:
            n_cache[n] = bootstrap_counts(n, cfg.bootstrap_resamples, cfg.bootstrap_seed)
        res = analyze_checkpoint(
            primary,
            extended,
            counts=n_cache[n],
            ranks=tuple(cfg.ranks),
            alpha=cfg.alpha,
            horizon=cfg.horizon,
            extension_horizon=cfg.extension.horizon,
        )
        replay = _read_json(root / name / "replay" / "replay.json")
        full_check = _read_json(root / name / "primary" / "eval" / "full" / "fork_check.json")
        run_info = _read_json(root / name / "primary" / "run.json")
        res["descriptive"] = {
            "captured_window": _series_summary(root, name, tuple(cfg.ranks)),
            "sketch_vs_exact": (replay or {}).get("exact_vs_sketch"),
        }
        validity[name] = {
            "replay": None
            if replay is None
            else {
                "compare_fork": {
                    k: replay["compare_fork"].get(k)
                    for k in ("identical", "n_tensors", "n_differing", "max_abs", "max_rel")
                },
                "r1_log_check": replay.get("r1_log_check"),
                "orthonormal_error": {
                    r: replay["bases"]["fixed_info"][r]["orthonormal_error"]
                    for r in replay["bases"]["fixed_info"]
                },
            },
            "fork_evaluation": full_check,
            "primary_grid": _grid_validity(
                _read_json(root / name / "primary" / "grid" / "summary.json")
            ),
            "primary_arms": _arm_validity(root, name, "primary"),
            "extension_grid": _grid_validity(
                _read_json(root / name / "ext" / "grid" / "summary.json")
            ),
            "extension_arms": _arm_validity(root, name, "ext"),
            # the extension run re-evaluates the fork: same state, so the same per-sequence NLL
            "extension_v0_matches_primary": None
            if extended is None or 0 not in extended.get("full", {})
            else bool(np.array_equal(extended["full"][0][0], primary["full"][0][0])),
            "full_vs_r1_log": (run_info or {}).get("full_vs_r1_log"),
        }
        validity[name]["projected_span_ok"] = all(
            (a.get("outside_span_projected_max") or 0.0) <= SPAN_TOLERANCE
            for arm, a in validity[name]["primary_arms"].items()
            if arm.startswith(("proj", "fresh"))
        )
        results[name] = res
    configured = [
        f.name for f in cfg.forks
    ]  # the gate is about all of them, whatever `forks` selects
    missing = [name for name in configured if name not in results]
    gate = (
        gate1(
            results,
            ranks=tuple(cfg.ranks),
            threshold=cfg.retention_threshold,
            expected=configured,
        )
        if results
        else None
    )
    summary = {
        "plan": "research/work/T-0041/plan.md section 2",
        "config": cfg.to_dict(),
        "checkpoints": results,
        "gate1": gate,
        "validity": validity,
        "missing_checkpoints": missing,
    }
    (root / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True, default=_jsonable) + "\n"
    )
    (root / "summary.md").write_text(render_markdown(summary))
    return summary


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _fmt(x: Any, digits: int = 4) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return "nan" if math.isnan(x) else f"{x:.{digits}g}"
    return str(x)


def render_markdown(summary: dict[str, Any]) -> str:
    gate = summary["gate1"]
    lines = ["# H07-P1 gate 1: oracle projection retention", ""]
    if gate is None:
        lines += ["No checkpoint has complete evaluations yet.", ""]
        return "\n".join(lines)
    lines += [
        (
            f"**Gate 1: {gate['outcome']}** ({'final' if gate['final'] else 'provisional'}). "
            f"Identifiable checkpoints: {', '.join(gate['identifiable_checkpoints']) or 'none'}; "
            f"excluded: {', '.join(gate['excluded_checkpoints']) or 'none'}; "
            f"awaiting extension: {', '.join(gate['awaiting_extension']) or 'none'}; "
            f"incomplete: {', '.join(gate['incomplete_checkpoints']) or 'none'}; "
            f"forks without results: {', '.join(gate['missing_checkpoints']) or 'none'}."
        ),
        "",
        f"Rule: {gate['rule']} (threshold {gate['threshold']}).",
        "",
        "## Identifiable improvement",
        "",
        "| Checkpoint | V_0 | H | V_full(H) | Delta_base | 95 % interval | Identifiable | Status |",
        "|---|---:|---:|---:|---:|---|---|---|",
    ]
    for name, res in summary["checkpoints"].items():
        for part in (res["primary"], res["extension"]):
            if part is None:
                continue
            lo, hi = part["delta_base_interval"]
            lines.append(
                f"| {name} | {_fmt(res['v0'], 6)} | {part['horizon']} | {_fmt(part['v_full'], 6)} "
                f"| {_fmt(part['delta_base'])} | [{_fmt(lo)}, {_fmt(hi)}] "
                f"| {_fmt(part['identifiable'])} | {res['status']} |"
            )
    lines += [
        "",
        "## Retention at the judged horizon (gate)",
        "",
        "| Checkpoint | H | Arm | R | 95 % interval | undefined resamples | R >= threshold |",
        "|---|---:|---|---:|---|---:|---|",
    ]
    for name, res in summary["checkpoints"].items():
        for arm, row in res["gate_retention"].items():
            lo, hi = row["interval"]
            ok = row["retention"] is not None and row["retention"] >= gate["threshold"]
            lines.append(
                f"| {name} | {row['horizon']} | {arm} | {_fmt(row['retention'])} "
                f"| [{_fmt(lo)}, {_fmt(hi)}] | {row['resamples_undefined']} | {_fmt(ok)} |"
            )
    lines += [
        "",
        "## Gate by rank",
        "",
        "| Rank | G1_r holds | Retention by checkpoint | Failing |",
        "|---|---|---|---|",
    ]
    for r, row in gate["by_rank"].items():
        per = ", ".join(f"{c}: {_fmt(v)}" for c, v in row["retention_by_checkpoint"].items())
        lines.append(f"| {r} | {_fmt(row['holds'])} | {per} | {', '.join(row['failing']) or '—'} |")
    lines += [
        "",
        "## Descriptive: retention by step and arm",
        "",
        "| Checkpoint | Arm | Step | R | 95 % interval |",
        "|---|---|---:|---:|---|",
    ]
    for name, res in summary["checkpoints"].items():
        for arm, steps in res["retention_by_step"].items():
            for step, row in steps.items():
                lo, hi = row["interval"]
                lines.append(
                    f"| {name} | {arm} | {step} | {_fmt(row['retention'])} | [{_fmt(lo)}, {_fmt(hi)}] |"
                )
    lines += ["", "## Descriptive: captured fractions and sketch vs exact", ""]
    for name, res in summary["checkpoints"].items():
        d = res.get("descriptive", {})
        win = d.get("captured_window") or {}
        for key, row in win.items():
            if key.startswith("captured"):
                lines.append(
                    f"- {name} {key} over the {win.get('window_steps')}-step window: mean {_fmt(row['mean'])} "
                    f"(min {_fmt(row['min'])}, max {_fmt(row['max'])})"
                )
        for r, row in (d.get("sketch_vs_exact") or {}).items():
            lines.append(
                f"- {name} r={r}: sketch vs exact top-r subspace, max principal angle "
                f"{_fmt(row['max_angle_deg'])} deg, mean {_fmt(row['mean_angle_deg'])} deg"
            )
    lines += ["", "## Run validity (not gates)", ""]
    for name, v in summary["validity"].items():
        rep = v.get("replay") or {}
        cmp_ = rep.get("compare_fork") or {}
        fork_eval = v.get("fork_evaluation") or {}
        grid = v.get("primary_grid") or {}
        lines += [
            (
                f"- {name}: replay fork state identical to R1's {_fmt(cmp_.get('identical'))} "
                f"(max |diff| {_fmt(cmp_.get('max_abs'))}); V_0 repeat bitwise "
                f"{_fmt(fork_eval.get('repeat_bitwise_identical'))}; per-sequence totals equal "
                f"Runner.evaluate {_fmt(fork_eval.get('runner_style_sum_equal'))}; grid ok "
                f"{_fmt(grid.get('ok'))}, clocks equal {_fmt(grid.get('clock_delta_equal_across_arms'))}, "
                f"backward passes equal {_fmt(grid.get('backward_passes_equal'))}; projected span "
                f"residual within {SPAN_TOLERANCE:g}: {_fmt(v.get('projected_span_ok'))}; "
                f"replay vs R1 log bitwise {_fmt((rep.get('r1_log_check') or {}).get('all_equal'))}; "
                f"full arm vs R1 log bitwise {_fmt((v.get('full_vs_r1_log') or {}).get('all_equal'))}; "
                f"extension V_0 equals primary V_0 {_fmt(v.get('extension_v0_matches_primary'))}"
            )
        ]
    problems = {n: r["problems"] for n, r in summary["checkpoints"].items() if r.get("problems")}
    if problems:
        lines += ["", "## Incomplete checkpoints (not in the gate)", ""]
        lines += [f"- {name}: {'; '.join(items)}" for name, items in problems.items()]
    if summary["missing_checkpoints"]:
        lines += ["", f"Missing evaluations: {', '.join(summary['missing_checkpoints'])}"]
    lines.append("")
    return "\n".join(lines)
