"""The evidence pack of one run (H00 section 7.2).

``<run dir>/``: ``manifest.json``, ``metrics.jsonl``, ``events.jsonl``, ``cost.json``,
``summary.md`` and ``checkpoints/``. Only rank 0 writes; metrics hold globally reduced values.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from physopt.experiments.ledger import utc_now

EVIDENCE_FILES = ("manifest.json", "metrics.jsonl", "events.jsonl", "cost.json", "summary.md")


def _jsonable(obj: Any) -> Any:
    try:
        json.dumps(obj)
        return obj
    except TypeError:
        return json.loads(json.dumps(obj, default=str))


class RunDir:
    def __init__(self, path: str | os.PathLike[str], *, writer: bool) -> None:
        self.path = Path(path)
        self.writer = writer  # rank 0 only
        self.checkpoints = self.path / "checkpoints"
        self._metrics = None
        self._events = None
        self.step_getter = lambda: 0
        if writer:
            self.checkpoints.mkdir(parents=True, exist_ok=True)
            # line-buffered handles that live as long as the run; ``close()`` fsyncs and closes them
            self._metrics = open(self.path / "metrics.jsonl", "a", buffering=1)  # noqa: SIM115
            self._events = open(self.path / "events.jsonl", "a", buffering=1)  # noqa: SIM115

    # ---- records ------------------------------------------------------------------------
    def metric(self, record: dict[str, Any]) -> None:
        if self._metrics:
            self._metrics.write(json.dumps(_jsonable(record), sort_keys=True) + "\n")

    def event(self, name: str, payload: dict[str, Any] | None = None) -> None:
        if self._events:
            rec = {"t": utc_now(), "step": self.step_getter(), "event": name, **(payload or {})}
            self._events.write(json.dumps(_jsonable(rec), sort_keys=True) + "\n")

    def write_json(self, name: str, obj: Any) -> None:
        if not self.writer:
            return
        tmp = self.path / f".{name}.part"
        tmp.write_text(json.dumps(_jsonable(obj), indent=1, sort_keys=True) + "\n")
        os.replace(tmp, self.path / name)

    def read_json(self, name: str) -> Any:
        return json.loads((self.path / name).read_text())

    def close(self) -> None:
        for f in (self._metrics, self._events):
            if f:
                f.flush()
                os.fsync(f.fileno())
                f.close()
        self._metrics = self._events = None

    # ---- checks ---------------------------------------------------------------------------
    def missing_evidence(self) -> list[str]:
        missing = [n for n in EVIDENCE_FILES if not (self.path / n).is_file()]
        if not any(
            (c / "manifest.json").is_file() for c in self.checkpoints.glob("*") if c.is_dir()
        ):
            missing.append("checkpoints/<complete checkpoint>")
        return missing


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def write_summary(run: RunDir, manifest: dict[str, Any], cost: dict[str, Any]) -> None:
    """Automatic ``summary.md`` from the files in the run directory."""
    if not run.writer:
        return
    metrics = read_jsonl(run.path / "metrics.jsonl")
    events = read_jsonl(run.path / "events.jsonl")
    # full rows only: MoE runs also write compact routing-only rows (``sampled: false``) between samples
    accepted = [m for m in metrics if m.get("accepted") and "loss" in m]
    clipped = sum(1 for m in accepted if m.get("clipped"))
    rejects = [e for e in events if e["event"] == "step_rejected"]
    ckpts = [e for e in events if e["event"] == "checkpoint_save"]
    verifs = [e for e in events if e["event"] == "resume_verification"]
    clock = manifest.get("final_clock") or {}
    lines = [
        f"# Run {manifest['run_id']}",
        "",
        (
            f"- experiment: `{manifest.get('experiment_tag')}` (matched baseline "
            f"`{manifest.get('matched_baseline')}`)"
        ),
        (
            f"- RunSpec digest: `{manifest.get('spec_digest')}`; code commit "
            f"`{(manifest.get('provenance') or {}).get('code', {}).get('commit')}` "
            f"(dirty: {(manifest.get('provenance') or {}).get('code', {}).get('dirty')})"
        ),
        f"- platform: {manifest.get('platform')}, world size {manifest.get('world_size')}",
        f"- exit reason: **{manifest.get('exit_reason')}**",
        f"- resumed from: {manifest.get('resumed_from')}",
        f"- LR horizon: {(manifest.get('lr_horizon') or {}).get('target_main_tokens')} committed "
        f"tokens (budget cap {(manifest.get('lr_horizon') or {}).get('max_main_tokens')}"
        + (
            ", cap ends the run before the schedule does"
            if (manifest.get("lr_horizon") or {}).get("truncated_by_cap")
            else ""
        )
        + ")",
        "",
        "## Progress",
        "",
        (
            f"- successful steps {clock.get('successful_steps')}, rejected {clock.get('rejected_steps')}, "
            f"shadow {clock.get('shadow_steps')}, macro {clock.get('macro_steps')}"
        ),
        (
            f"- consumed tokens {clock.get('consumed_tokens')}, committed main tokens "
            f"{clock.get('committed_main_tokens')}, param version {clock.get('param_version')}"
        ),
    ]
    if accepted:
        lines += [
            (
                f"- loss: first {accepted[0]['loss']:.4f}, last {accepted[-1]['loss']:.4f} "
                f"(over {len(accepted)} logged accepted steps)"
            ),
            (
                f"- final lr {accepted[-1]['lr']:.3e}, grad norm {accepted[-1]['grad_norm']:.3f}, "
                f"clipped steps {clipped}/{len(accepted)}"
            ),
        ]
    lines += [
        "",
        "## Cost",
        "",
        (
            f"- wall {cost.get('wall_seconds', 0):.1f} s, GPU seconds {cost.get('gpu_seconds', 0):.1f} "
            f"({cost.get('n_gpus')} card(s))"
        ),
        "- time by segment (s, rank 0): "
        + ", ".join(f"{k} {v:.2f}" for k, v in sorted((cost.get("time_s") or {}).items())),
        f"- peak memory per rank: {cost.get('peaks')}",
        "",
        "## Events",
        "",
        f"- rejected steps: {len(rejects)} "
        + (f"(reasons: {sorted({e.get('reason') for e in rejects})})" if rejects else ""),
        f"- checkpoints written: {[Path(e['path']).name for e in ckpts]}",
    ]
    for v in verifs:
        lines.append(
            f"- resume verification of `{Path(v['path']).name}` ({v.get('mode')}): "
            f"{v.get('tensors_checked')} tensors + {v.get('scalars_checked')} scalars checked, "
            f"mismatches {len(v.get('mismatches', []))}"
        )
    lines += ["", f"_written {utc_now()}_", ""]
    (run.path / "summary.md").write_text("\n".join(lines))


def new_run_id(tag: str, digest: str) -> str:
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    safe = "".join(c if c.isalnum() or c in "-_" else "-" for c in tag)
    return f"{stamp}-{safe}-{digest[:8]}-{uuid.uuid4().hex[:4]}"
