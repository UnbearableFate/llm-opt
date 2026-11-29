"""E-1: M1 acceptance of the shared framework (H-0001).

Arms (see ``src/physopt/configs/e1/arms.yaml``; every run starts from a committed checkout):

* ``cpu_contracts``   – the runtime contract tests (W*S/N accumulation, LR clock under rejected /
                        shadow / macro steps, resume, load checks) at this commit.
* ``cpu_resume_w1``   – tiny32k on real text, CPU, 1 rank: 100 steps vs 50 + resume 50.
* ``cpu_resume_w2``   – the same on 2 gloo ranks (torchrun).
* ``l4_repeat``       – Dense 42M on the L4, 4 identical 100-step runs (default, nondeterministic
                        kernels): the GPU noise floor that sets the resume tolerance.
* ``l4_resume``       – Dense 42M on the L4, 50 + resume 50, compared with repeat run 0.
* ``l4_repeat_det`` / ``l4_resume_det`` – the same two arms with deterministic algorithms.

``python -m physopt.experiments.e1_m1 run-arm --arm NAME --out DIR`` runs one arm and writes
``DIR/NAME/result.json``; ``summarize --out DIR`` applies :func:`criteria` (fixed before the runs)
to all results and writes ``DIR/summary.json`` and ``DIR/summary.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from itertools import combinations
from pathlib import Path
from typing import Any

CONFIGS = Path(__file__).resolve().parents[1] / "configs" / "e1"
REPO = Path(__file__).resolve().parents[3]

ARMS: dict[str, dict[str, Any]] = {
    "cpu_contracts": {"kind": "pytest"},
    "cpu_resume_w1": {"kind": "resume", "config": "cpu_tiny32k.yaml", "ranks": 1},
    "cpu_resume_w2": {"kind": "resume", "config": "cpu_tiny32k_w2.yaml", "ranks": 2},
    "l4_repeat": {"kind": "repeat", "config": "l4_dense42m.yaml", "repeats": 4},
    "l4_resume": {"kind": "resume", "config": "l4_dense42m.yaml", "ranks": 1, "ref": "l4_repeat"},
    "l4_repeat_det": {"kind": "repeat", "config": "l4_dense42m_det.yaml", "repeats": 2},
    "l4_resume_det": {
        "kind": "resume",
        "config": "l4_dense42m_det.yaml",
        "ranks": 1,
        "ref": "l4_repeat_det",
    },
}
CONTRACT_TESTS = [
    "tests/runtime/test_accumulation.py",
    "tests/runtime/test_clock.py",
    "tests/runtime/test_resume.py",
    "tests/runtime/test_checkpoint.py",
    "tests/e1",
]
STEPS, SPLIT_AT = 100, 50
GPU_TOLERANCE_FACTOR = 2.0  # resume diff may be at most 2x the largest repeat-run diff (per part)
EVIDENCE_FILES = ("manifest.json", "metrics.jsonl", "events.jsonl", "cost.json", "summary.md")


# ---------------------------------------------------------------------------------------------
# launching
# ---------------------------------------------------------------------------------------------
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _physopt(ranks: int, args: list[str]) -> list[str]:
    if ranks == 1:
        return [sys.executable, "-m", "physopt.cli", *args]
    exe = Path(sys.executable).parent / "torchrun"
    base = [str(exe)] if exe.exists() else [sys.executable, "-m", "torch.distributed.run"]
    return [
        *base,
        "--nnodes",
        "1",
        "--nproc-per-node",
        str(ranks),
        "--master-addr",
        "127.0.0.1",
        "--master-port",
        str(_free_port()),
        "-m",
        "physopt.cli",
        *args,
    ]


def _run(cmd: list[str], log: Path) -> None:
    env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "2")}
    with log.open("a") as f:
        f.write(f"$ {' '.join(cmd)}\n")
        f.flush()
        p = subprocess.run(cmd, check=False, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}; see {log}")


def _train(config: str, ranks: int, runs: Path, log: Path, extra: list[str]) -> Path:
    """One ``physopt run``; returns the new run directory."""
    before = set(runs.glob("*")) if runs.exists() else set()
    args = ["run", "--config", str(CONFIGS / config), "--runs-root", str(runs), *extra]
    _run(_physopt(ranks, args), log)
    new = [d for d in runs.glob("*") if d not in before and d.is_dir()]
    if len(new) != 1:
        raise RuntimeError(f"expected one new run directory under {runs}, found {new}")
    return new[0]


# ---------------------------------------------------------------------------------------------
# reading runs
# ---------------------------------------------------------------------------------------------
def final_checkpoint(run_dir: Path) -> Path:
    from physopt.runtime.checkpoint import find_latest

    ck = find_latest(run_dir / "checkpoints")
    if ck is None:
        raise RuntimeError(f"no complete checkpoint in {run_dir}")
    return ck


def next_batch_ids(ckpt: Path, config: str) -> dict[int, list[int]]:
    """Per rank: the global batch the restored data cursor would hand out next."""
    from physopt.data.runtime_source import open_fixed_tokens
    from physopt.experiments.runspec import load_runspec
    from physopt.runtime.checkpoint import load_rank_state, read_manifest

    spec = load_runspec(str(CONFIGS / config))
    d = spec.data
    out: dict[int, list[int]] = {}
    for r in sorted(int(k) for k in read_manifest(ckpt)["rank_state"]):
        src = open_fixed_tokens(
            domain=d.domain,
            split=d.split,
            sequence_length=d.sequence_length,
            seed=spec.data_seed,
            global_batch=d.global_batch_sequences,
            manifest=str(REPO / d.manifest) if d.manifest else None,
        )
        src.load_state_dict(load_rank_state(ckpt, r)["data_cursor"])
        out[r] = src.peek_global_batch()
    return out


def evidence_check(
    run_dir: Path, *, resumed: bool, first: int = 1, last: int = STEPS
) -> dict[str, Any]:
    """The evidence pack of one run: files, one metrics row per successful step in
    ``[first, last]``, a ``resume_verification`` event when resumed, a complete checkpoint."""
    missing = [f for f in EVIDENCE_FILES if not (run_dir / f).is_file()]
    rows = []
    if (run_dir / "metrics.jsonl").is_file():
        rows = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines() if x]
    steps = [r.get("step") for r in rows if r.get("accepted")]
    need = {"loss", "lr", "grad_norm", "clock", "times", "mem", "n_tokens"}
    fields_ok = all(need <= set(r) for r in rows)
    events = []
    if (run_dir / "events.jsonl").is_file():
        events = [json.loads(x) for x in (run_dir / "events.jsonl").read_text().splitlines() if x]
    kinds = [e.get("event") or e.get("kind") for e in events]
    resume_ok = (not resumed) or ("resume_verification" in kinds)
    ckpt_ok = True
    try:
        final_checkpoint(run_dir)
    except RuntimeError:
        ckpt_ok = False
    return {
        "run_dir": str(run_dir),
        "missing_files": missing,
        "metrics_steps_complete": steps == list(range(first, last + 1)),
        "metrics_fields_ok": fields_ok,
        "resume_verification_event": resume_ok,
        "complete_checkpoint": ckpt_ok,
        "ok": not missing
        and steps == list(range(first, last + 1))
        and fields_ok
        and resume_ok
        and ckpt_ok,
    }


def losses(run_dir: Path) -> dict[int, float]:
    out = {}
    for x in (run_dir / "metrics.jsonl").read_text().splitlines():
        r = json.loads(x)
        if r.get("accepted"):
            out[int(r["step"])] = float(r["loss"])
    return out


def throughput(run_dir: Path, skip: int = 10) -> dict[str, float]:
    rows = [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines() if x]
    rows = [r for r in rows if r.get("accepted") and int(r["step"]) > skip]
    secs = [sum(r["times"].values()) for r in rows]
    toks = [int(r["n_tokens"]) for r in rows]
    srt = sorted(s for s in secs)
    return {
        "steps": len(rows),
        "tokens_per_second": sum(toks) / sum(secs) if secs else float("nan"),
        "median_step_seconds": srt[len(srt) // 2] if srt else float("nan"),
        "peak_allocated_bytes": max(r["mem"]["max_allocated"] for r in rows) if rows else 0,
        "peak_reserved_bytes": max(r["mem"]["max_reserved"] for r in rows) if rows else 0,
    }


def _compare(a: Path, b: Path) -> dict[str, Any]:
    from physopt.experiments.compare import compare_states

    rep = compare_states(a, b)
    rep.pop("items", None)
    return rep


# ---------------------------------------------------------------------------------------------
# arms
# ---------------------------------------------------------------------------------------------
def run_arm(name: str, out: Path, runs_root: Path) -> dict[str, Any]:
    arm = ARMS[name]
    adir = out / name
    adir.mkdir(parents=True, exist_ok=True)
    log = adir / "commands.log"
    runs = runs_root / "e1" / name
    t0 = time.time()
    res: dict[str, Any] = {"arm": name, "commit": _commit(), "started": t0}

    if arm["kind"] == "pytest":
        xml = adir / "junit.xml"
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *CONTRACT_TESTS]
        cmd += [f"--junitxml={xml}"]
        try:
            _run(cmd, log)
            rc = 0
        except RuntimeError:
            rc = 1
        root = ET.parse(xml).getroot()
        suites = [root] if root.tag == "testsuite" else list(root)
        res["pytest"] = {
            k: sum(int(s.get(k, 0)) for s in suites)
            for k in ("tests", "failures", "errors", "skipped")
        }
        res["pytest"]["returncode"] = rc

    elif arm["kind"] == "repeat":
        dirs = [_train(arm["config"], 1, runs, log, []) for _ in range(arm["repeats"])]
        res["runs"] = [str(d) for d in dirs]
        cks = [final_checkpoint(d) for d in dirs]
        res["pairs"] = [
            {"a": i, "b": j, **_slim(_compare(cks[i], cks[j]))}
            for i, j in combinations(range(len(cks)), 2)
        ]
        res["evidence"] = [evidence_check(d, resumed=False) for d in dirs]
        res["throughput"] = [throughput(d) for d in dirs]
        res["losses"] = [losses(d) for d in dirs]

    elif arm["kind"] == "resume":
        ranks, cfg = arm["ranks"], arm["config"]
        if "ref" in arm:
            ref_res = json.loads((out / arm["ref"] / "result.json").read_text())
            cont = Path(ref_res["runs"][0])
        else:
            cont = _train(cfg, ranks, runs, log, [])
        first = _train(cfg, ranks, runs, log, ["--stop-after-steps", str(SPLIT_AT)])
        res["split_checkpoint_steps"] = _read_steps(final_checkpoint(first))
        # a resumed invocation is a new run directory that starts from the step-50 checkpoint
        split = _train(cfg, ranks, runs, log, ["--resume", str(first)])
        ck_c, ck_s = final_checkpoint(cont), final_checkpoint(split)
        res["continuous_run"], res["first_half_run"], res["resumed_run"] = (
            str(cont),
            str(first),
            str(split),
        )
        res["compare"] = _slim(_compare(ck_c, ck_s))
        ids_c, ids_s = next_batch_ids(ck_c, cfg), next_batch_ids(ck_s, cfg)
        res["next_batch_ids_equal"] = ids_c == ids_s
        res["next_batch_ids"] = {str(k): v for k, v in ids_s.items()}
        res["evidence"] = [
            evidence_check(first, resumed=False, first=1, last=SPLIT_AT),
            evidence_check(split, resumed=True, first=SPLIT_AT + 1, last=STEPS),
        ]
        if "ref" not in arm:
            res["evidence"].insert(0, evidence_check(cont, resumed=False))
        lc, ls = losses(cont), losses(split)
        res["loss_first_last"] = [lc.get(1), lc.get(STEPS)]
        res["max_abs_loss_diff_51_100"] = max(
            abs(lc[s] - ls[s]) for s in range(SPLIT_AT + 1, STEPS + 1)
        )
    res["seconds"] = time.time() - t0
    (adir / "result.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    return res


def _slim(rep: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "identical",
        "n_tensors",
        "n_differing",
        "only_in_a",
        "only_in_b",
        "max_abs",
        "max_rel",
        "dtype_all_equal",
        "by_part",
        "scalars",
        "ranks",
    )
    return {k: rep[k] for k in keep if k in rep}


def _read_steps(ckpt: Path) -> int:
    from physopt.runtime.checkpoint import read_manifest

    return int(read_manifest(ckpt)["clock"]["successful_steps"])


def _commit() -> dict[str, Any]:
    def git(*a: str) -> str:
        r = subprocess.run(["git", *a], check=False, cwd=REPO, capture_output=True, text=True)
        return r.stdout.strip()

    return {"sha": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


# ---------------------------------------------------------------------------------------------
# criteria (fixed before the runs; protected)
# ---------------------------------------------------------------------------------------------
def _exact_checks(cmp: dict[str, Any]) -> dict[str, bool]:
    s = cmp["scalars"]
    return {
        "same_tensor_keys": not cmp["only_in_a"] and not cmp["only_in_b"],
        "dtypes_equal": bool(cmp["dtype_all_equal"]),
        "clock_equal": bool(s["clock_equal"]),
        "optimizer_scalars_equal": bool(s["optimizer_scalars_equal"]),
        "schedule_equal": bool(s["schedule_equal"]),
        "rng_equal": all(r["rng_equal"] for r in cmp["ranks"].values()),
        "data_cursor_equal": all(r["data_cursor_equal"] for r in cmp["ranks"].values()),
    }


def gpu_tolerance(repeat: dict[str, Any]) -> dict[str, float]:
    """Per checkpoint part: the largest max-abs difference between any two repeat runs."""
    tol: dict[str, float] = {}
    for p in repeat["pairs"]:
        for part, agg in p["by_part"].items():
            tol[part] = max(tol.get(part, 0.0), float(agg["max_abs"]))
    return tol


def criteria(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """M1 acceptance. Every item must hold for E-1 to pass."""
    out: dict[str, Any] = {}

    c = results["cpu_contracts"]["pytest"]
    out["C1_cpu_contracts"] = {
        "pass": c["returncode"] == 0
        and c["failures"] == 0
        and c["errors"] == 0
        and c["skipped"] == 0
        and c["tests"] > 0,
        **c,
    }

    for arm in ("cpu_resume_w1", "cpu_resume_w2"):
        r = results[arm]
        ex = _exact_checks(r["compare"])
        trained = r["loss_first_last"][1] < r["loss_first_last"][0]
        out[f"C2_{arm}"] = {
            "pass": bool(r["compare"]["identical"])
            and all(ex.values())
            and r["next_batch_ids_equal"]
            and r["split_checkpoint_steps"] == SPLIT_AT
            and trained,
            "bitwise_identical": r["compare"]["identical"],
            **ex,
            "next_batch_ids_equal": r["next_batch_ids_equal"],
            "loss_decreased": trained,
        }

    for rep_arm, res_arm in (("l4_repeat", "l4_resume"), ("l4_repeat_det", "l4_resume_det")):
        tol = gpu_tolerance(results[rep_arm])
        r = results[res_arm]
        ex = _exact_checks(r["compare"])
        parts = {}
        for part, agg in r["compare"]["by_part"].items():
            t = tol.get(part, 0.0)
            limit = GPU_TOLERANCE_FACTOR * t
            ok = agg["max_abs"] == 0.0 if t == 0.0 else agg["max_abs"] <= limit
            parts[part] = {"resume_max_abs": agg["max_abs"], "repeat_max_abs": t, "ok": ok}
        trained = r["loss_first_last"][1] < r["loss_first_last"][0]
        out[f"C3_{res_arm}"] = {
            "pass": all(ex.values())
            and all(p["ok"] for p in parts.values())
            and r["next_batch_ids_equal"]
            and r["split_checkpoint_steps"] == SPLIT_AT
            and trained,
            "repeat_runs_bitwise": all(p["identical"] for p in results[rep_arm]["pairs"]),
            **ex,
            "parts": parts,
            "next_batch_ids_equal": r["next_batch_ids_equal"],
            "loss_decreased": trained,
        }

    ev = []
    for name, r in results.items():
        for e in r.get("evidence", []):
            ev.append({"arm": name, **e})
    out["C4_evidence_pack"] = {"pass": bool(ev) and all(e["ok"] for e in ev), "runs": ev}

    out["pass"] = all(v["pass"] for k, v in out.items() if k.startswith("C"))
    return out


def summarize(out: Path) -> dict[str, Any]:
    results = {n: json.loads((out / n / "result.json").read_text()) for n in ARMS}
    verdict = criteria(results)
    tp = results["l4_repeat"]["throughput"]
    verdict["report_l4_dense42m"] = {
        "tokens_per_second_runs": [t["tokens_per_second"] for t in tp],
        "median_step_seconds_runs": [t["median_step_seconds"] for t in tp],
        "peak_allocated_bytes": max(t["peak_allocated_bytes"] for t in tp),
        "peak_reserved_bytes": max(t["peak_reserved_bytes"] for t in tp),
    }
    verdict["commits"] = sorted({json.dumps(r["commit"], sort_keys=True) for r in results.values()})
    (out / "summary.json").write_text(json.dumps(verdict, indent=1, sort_keys=True))
    lines = ["# E-1 M1 acceptance summary", "", f"overall pass: **{verdict['pass']}**", ""]
    for k, v in verdict.items():
        if k.startswith("C"):
            lines.append(f"- {k}: {'pass' if v['pass'] else 'FAIL'}")
    r = verdict["report_l4_dense42m"]
    lines += [
        "",
        f"L4 Dense 42M tokens/s (steps 11-100): {[round(x) for x in r['tokens_per_second_runs']]}",
        f"peak allocated / reserved: {r['peak_allocated_bytes']} / {r['peak_reserved_bytes']} bytes",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    return verdict


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m physopt.experiments.e1_m1")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run-arm")
    a.add_argument("--arm", required=True, choices=sorted(ARMS))
    a.add_argument("--out", required=True)
    a.add_argument(
        "--runs-root",
        default=os.environ.get("PHYSOPT_RUNS_ROOT", "/home/yu/workspace/llm-opt-runs"),
    )
    s = sub.add_parser("summarize")
    s.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.cmd == "run-arm":
        if shutil.which("git") is None:
            raise RuntimeError("git is needed to record the commit")
        res = run_arm(args.arm, Path(args.out), Path(args.runs_root))
        print(json.dumps({k: res[k] for k in ("arm", "seconds")}))
        return 0
    v = summarize(Path(args.out))
    print(
        json.dumps(
            {
                k: (x["pass"] if isinstance(x, dict) and "pass" in x else x)
                for k, x in v.items()
                if k.startswith("C") or k == "pass"
            },
            indent=1,
        )
    )
    return 0 if v["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
