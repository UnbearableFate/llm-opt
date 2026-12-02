"""Collect the per-mode results of the L4 smoke (``run_all.sh``) into ``summary.json`` and ``REPORT.md``.

    python research/work/T-0045/smoke-l4/make_report.py --results <OUT> --dest research/work/T-0045/smoke-l4 \
        [--attempts "F_K8=ATT-1,..."] [--notes notes.md]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ORDER = ["F_K8", "F_K64", "P_K16", "J_K16", "S_K16", "qr_full_K16", "qr_basis_K16", "every"]


def fmt(x, digits=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{digits}f}" if abs(x) >= 0.01 or x == 0 else f"{x:.2e}"
    return str(x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--attempts", default="", help="MODE=ATT-x,... (registered trial attempts)")
    ap.add_argument("--notes", type=Path, default=None, help="Markdown appended to the report")
    ap.add_argument("--command", default="research/work/T-0045/smoke-l4/run_all.sh")
    a = ap.parse_args()
    attempts = dict(kv.split("=", 1) for kv in a.attempts.split(",") if kv)

    results = {}
    for mode in ORDER:
        path = a.results / mode / "result.json"
        if path.exists():
            results[mode] = json.loads(path.read_text())
    if not results:
        raise SystemExit(f"no result.json under {a.results}")
    commits = {r["commit"] for r in results.values()}
    dirty = any(r["dirty"] for r in results.values())

    modes = {}
    for mode, r in results.items():
        o, e = r["optimizer_seconds"], r["events"]
        modes[mode] = {
            "attempt": attempts.get(mode),
            "schedule": r["config"]["schedule"],
            "steps": r["steps"],
            "tokens_per_second": r["tokens_per_second"],
            "step_seconds_mean": r["step_seconds_mean"],
            "optimizer_seconds_per_step": o["per_step"],
            "optimizer_split_seconds_timed_window": {
                k: o[k] for k in ("factor", "eigh", "qr", "apply")
            },
            "optimizer_share_of_wall": o["share_of_wall"],
            "event_steps": e["event_steps"],
            "repair_steps": e["repair_steps"],
            "seconds_per_event": e["seconds_per_event"],
            "seconds_per_repair_step": e["seconds_per_repair_step"],
            "eigh_matrices": e["eigh_matrices"],
            "eigh_fallbacks": e["eigh_fallbacks"],
            "cuda_peak_allocated_mb": r["cuda_peak_allocated_mb"],
            "cuda_peak_reserved_mb": r["cuda_peak_reserved_mb"],
            "optimizer_state_mb": r["optimizer_state_mb"],
            "old_p_bytes_peak": r["old_p_bytes_peak"],
            "losses_all_finite": r["losses"]["all_finite"],
            "loss_first": r["losses"]["first"],
            "loss_last": r["losses"]["last"],
            "r_t": r["r_t"],
            "total_seconds": r["total_seconds"],
            "environment": r["environment"],
            "environment_end": r.get("environment_end"),
        }
    summary = {
        "task": "T-0045",
        "commits": sorted(commits),
        "worktree_dirty_at_run": dirty,
        "command": a.command,
        "model": "dense_42m, from scratch, fixed-token text train v1, 16 x 1024 tokens/update, microbatch 8, fp32 params + bf16 autocast, deterministic",
        "modes": modes,
        "all_finite": all(m["losses_all_finite"] for m in modes.values()),
        "total_seconds_all_modes": sum(m["total_seconds"] for m in modes.values()),
    }
    a.dest.mkdir(parents=True, exist_ok=True)
    (a.dest / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")

    env0 = next(iter(results.values()))["environment"]
    lines = [
        "# T-0045 L4 smoke and timing of `shampoo_refresh` (Dense42M, from scratch)",
        "",
        f"* Commit: {', '.join(sorted(commits))}{' (dirty worktree)' if dirty else ''}",
        f"* Command: `{a.command}` (one process per mode: `python -m physopt.methods.h02_refresh.smoke --mode <mode> --untimed 20 --timed 200`)",
        f"* Environment: torch {env0['torch']}, CUDA {env0['cuda']}, {env0.get('gpu')}, deterministic mode on; the card and host are shared with other sessions "
        "(utilisation / memory used / load average per mode below).",
        "* Recipe: the `configs/h02_p1/l4_dense42m_shampoo_refresh.yaml` prefix recipe (matrix lr 0.01 placeholder, momentum 0.9, shampoo_beta 0.95, block_size 1024), "
        "diagnostics `timing` and `r_t` on, `update_rms` off. Trial runs (registered with `--trial`): not evidence.",
        "* Window: 20 untimed steps (compilation and allocator warm-up), then 200 timed steps; events are counted in the timed window only. "
        "Optimizer sections are CUDA-event times inside the optimizer; tokens/s is the wall time of the whole step (forward, backward, clip, optimizer).",
        "",
        "## Numbers",
        "",
        "| mode | tokens/s | step s | optimizer s/step | share of wall | events | s/event | repair steps | s/repair step | peak alloc MB | state MB | losses finite | loss first -> last |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for mode, m in modes.items():
        lines.append(
            f"| {mode} | {fmt(m['tokens_per_second'], 0)} | {fmt(m['step_seconds_mean'])} | {fmt(m['optimizer_seconds_per_step'])} | "
            f"{fmt(100 * m['optimizer_share_of_wall'], 1)} % | {m['event_steps']} | {fmt(m['seconds_per_event'])} | {m['repair_steps']} | "
            f"{fmt(m['seconds_per_repair_step'])} | {fmt(m['cuda_peak_allocated_mb'], 0)} | {fmt(m['optimizer_state_mb'], 0)} | "
            f"{'yes' if m['losses_all_finite'] else 'NO'} | {fmt(m['loss_first'], 2)} -> {fmt(m['loss_last'], 2)} |"
        )
    lines += [
        "",
        "### Optimizer time split over the timed window (seconds)",
        "",
        "| mode | factor (m, L, R) | eigh (events) | qr (repair) | apply | steps timed | timed steps' events (schedule steps) |",
        "|---|---|---|---|---|---|---|",
    ]
    for mode, m in modes.items():
        sp = m["optimizer_split_seconds_timed_window"]
        ev = results[mode]["events"]["event_sched_steps"]
        shown = ", ".join(map(str, ev[:8])) + (" ..." if len(ev) > 8 else "")
        lines.append(
            f"| {mode} | {fmt(sp['factor'])} | {fmt(sp['eigh'])} | {fmt(sp['qr'])} | {fmt(sp['apply'])} | {m['steps']['timed']} | {shown} |"
        )
    lines += [
        "",
        "### R_t at events (direction jump `||(P_new - P_old) m|| / ||P_old m||` per block; range over the events of the timed window)",
        "",
        "| mode | events with R_t | median over blocks: min / median / max | max over blocks: min / median / max |",
        "|---|---|---|---|",
    ]
    for mode, m in modes.items():
        rt = m["r_t"]
        med, mx = rt["median_over_blocks"], rt["max_over_blocks"]
        lines.append(
            f"| {mode} | {rt['events_with_r_t']} | "
            + (" / ".join(fmt(med[k]) for k in ("min", "median", "max")) if med else "-")
            + " | "
            + (" / ".join(fmt(mx[k]) for k in ("min", "median", "max")) if mx else "-")
            + " |"
        )
    lines += [
        "",
        "### Shared hardware",
        "",
        "`nvidia-smi` utilisation % / MiB used on the whole card and the host load average (1, 5, 15 min). Results written by `smoke.py` at commit 11bd6ed sampled this "
        "once, **after the timed window** (so the MiB include this process itself: peak allocated 6.7 GB plus the CUDA context and cache) under the keys "
        "`nvidia_smi_at_start` / `loadavg_at_start`, which is a misnomer; later versions sample before the model is built (`environment`) and after the window (`environment_end`).",
        "",
        "| mode | sampled | nvidia-smi | host load average | attempt |",
        "|---|---|---|---|---|",
    ]
    for mode, m in modes.items():
        e, e_end = m["environment"], m["environment_end"]
        rows = []
        if e_end is None:  # first version of the harness
            rows.append(
                (
                    "after the timed window",
                    e.get("nvidia_smi_at_start"),
                    e.get("loadavg_at_start", []),
                )
            )
        else:
            rows.append(("before the model", e.get("nvidia_smi"), e.get("loadavg", [])))
            rows.append(
                ("after the timed window", e_end.get("nvidia_smi"), e_end.get("loadavg", []))
            )
        for when, smi, load in rows:
            la = ", ".join(f"{x:.1f}" for x in load)
            lines.append(f"| {mode} | {when} | {smi} | {la} | {m['attempt'] or '-'} |")
    lines += [
        "",
        f"Total wall time of all modes (including warm-up): {summary['total_seconds_all_modes'] / 60:.1f} min.",
        "",
    ]
    if a.notes:
        lines += [a.notes.read_text().rstrip(), ""]
    (a.dest / "REPORT.md").write_text("\n".join(lines))
    print(f"wrote {a.dest / 'summary.json'} and {a.dest / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
