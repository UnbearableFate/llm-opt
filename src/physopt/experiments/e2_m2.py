"""E-2: M2 acceptance of the shared framework (H-0001): the optimizer layer and the two MoE recipes.

Arms (manifest ``src/physopt/configs/e2/arms.yaml``; every run starts from one committed, clean checkout):

* ``cpu_contracts``      the optimizer / MoE / driver contract tests (tests/optim, tests/moe, tests/driver,
                         tests/e2) at this commit.
* ``stock_adapter_cpu``  EO stock class vs the registry / composite adapter, 20 real training steps of Dense
                         tiny32k on text v1, every registered optimizer; parameters and *all* optimizer state
                         compared after every step, plus a second stock copy as the noise floor.
* ``stock_adapter_l4``   the same on the L4 with Dense 42M (BF16 autocast forward/backward, FP32 parameters).
* ``grouping``           unique, complete parameter grouping for Dense 42M / 110M, M67 (hash, learned top-2) and
                         two reference tiers under every optimizer / partition, against an independent rule.
* ``recipes``            common MoE and reference recipe kept apart: the common recipe loads no vendor code; the
                         reference recipe loads tfg from the pinned vendor checkout; their identities differ.
* ``owner_w2``           gloo 2 ranks (owner update + broadcast) vs 1 process, 10 steps, Dense tiny32k x every
                         registered optimizer and tiny MoE (hash, learned top-2): parameters, losses, expert counts.
* ``owner_resume_w2``    gloo 2 ranks: 10 continuous steps vs 5 + resume 5 (owner-private state, module state,
                         RNG, cursors): bitwise.
* ``routing_counts``     tiny MoE: per-step expert-count tables of 1 process (1 or 4 microbatches) and 2 ranks
                         identical at every step; sum_e n_e = k N at every step.
* ``clipping``           the two clipping rules checked against an independent recomputation from pre-clip
                         gradients: common MoE (one global norm) and reference (one norm per optimizer unit).
* ``expert_refresh_cpu`` tiny MoE, learned top-2 x EO SOAP, 1 process and 2 ranks, checkpoint every step: an
                         expert matrix's SOAP refresh counter advances on a step exactly when that expert received a
                         token (committed expert-count table), every other matrix on every step.
* ``l4_resume_dense_soap_det`` / ``l4_resume_m67_hash_muon_det``  L4, deterministic algorithms, 2 repeats of 100
                         steps + 50 + resume 50 (SOAP eigenbasis state crosses the split; MoE module state): exact
                         restore at the split (saved state, cold-process reload, in-process continuation); the
                         cross-process drift after the split is reported.
* ``l4_runs``            L4, 200 steps each: Dense 42M / 110M and M67 hash / top-2 x {AdamW, Muon, SOAP}, and the
                         reference tier kaggle_t4 x {AdamW, EO Muon}: evidence pack, finite decreasing loss,
                         per-step count check, SOAP refresh events (learned routing: an idle expert is not
                         refreshed on that step), bias updates; throughput / memory reported.

``python -m physopt.experiments.e2_m2 run-arm --arm NAME --out DIR`` runs one arm and writes
``DIR/NAME/result.json``; ``summarize --out DIR`` applies :func:`criteria` (fixed before the runs) to all
results and writes ``DIR/summary.json`` and ``DIR/summary.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

from physopt.experiments import (
    e1_m1 as e1,  # launching, evidence and comparison helpers (E-1, sealed)
)

REPO = e1.REPO
READY = "src/physopt/configs/e2_ready"
E2 = "src/physopt/configs/e2"
EO_COMMIT, VENDOR_COMMIT = e1.EO_COMMIT, e1.VENDOR_COMMIT
VENDOR_DIR = REPO / "vendor" / "muon-moe-routing"


def ready(name: str) -> str:
    return f"{READY}/{name}.yaml"


def e2cfg(name: str) -> str:
    return f"{E2}/{name}.yaml"


# ---------------------------------------------------------------------------------------------
# the design (protected)
# ---------------------------------------------------------------------------------------------
SA_STEPS = 20
OWNER_STEPS, OWNER_SPLIT = 10, 5
ROUTE_STEPS = 10
CLIP_STEPS = 10
EXPERT_STEPS = 20
MIN_REFRESH_EVENTS = 2  # H00 section 10 M2: a single-GPU run covers at least two refresh events
L4_STEPS, TIMING_SKIP = 200, 20
RESUME_STEPS, RESUME_SPLIT = 100, 50
GPU_SAMPLE_SECONDS = 2.0  # nvidia-smi sampling interval while an L4 run is in flight (contention)
# the checkpoints of an L4 resume arm whose every tensor is read back and checked finite
FINITE_CHECKPOINTS = (
    "continuous_0",
    "continuous_1",
    "first_half",
    "resumed",
    "reloaded",
    "inprocess_continuous",
    "inprocess_restored",
    "default_0",
    "default_1",
)
GPU_TOLERANCE_FACTOR = e1.GPU_TOLERANCE_FACTOR  # 2x the largest repeat difference (E-1 rule)
FLOOR_FACTOR = (
    2.0  # L4 stock-vs-adapter difference may be at most 2x the stock-vs-stock floor of that step
)
NORM_RTOL = (
    1e-6  # logged norm vs the FP32 norm of the independently stated unit (same torch primitive)
)
FP64_NORM_RTOL = (
    2e-3  # FP32 vs FP64 norm (torch CPU FP32 accumulation: ~5e-4 on a 2M-element embedding)
)
CLIP_RTOL = 1e-5  # post-clip gradient vs pre-clip x expected coefficient (FP32 multiply)

KL_SHAMPOO = (
    "optimizer.matrix={lr: 0.01, momentum: 0.9, shampoo_beta: 0.95, eps: 1.0e-8, weight_decay: 0.1, "
    "p_root_inv: 4, scale_mode: spectral}"
)
KL_SOAP = "optimizer.matrix={lr: 0.003, betas: [0.9, 0.95], shampoo_beta: 0.95, eps: 1.0e-8, weight_decay: 0.1}"
SHAMPOO = [
    "optimizer.name=shampoo_eo_stock",
    (
        "optimizer.matrix={lr: 0.01, momentum: 0.9, shampoo_beta: 0.95, eps: 1.0e-8, weight_decay: 0.1, "
        "p_root_inv: 4, scale_mode: spectral}"
    ),
]
# registered optimizer -> (e2_ready optimizer of the base config, extra overrides)
OPTIMIZERS: dict[str, tuple[str, list[str]]] = {
    "adamw_torch": ("adamw_torch", []),
    "muon_eo_stock": ("muon_eo_stock", []),
    "soap_eo_stock": ("soap_eo_stock", []),
    "shampoo_eo_stock": ("shampoo_eo_stock", []),
    "kl_shampoo_eo_stock": ("shampoo_eo_stock", ["optimizer.name=kl_shampoo_eo_stock", KL_SHAMPOO]),
    "kl_soap_v3_eo_stock": ("soap_eo_stock", ["optimizer.name=kl_soap_v3_eo_stock", KL_SOAP]),
}


def _sa_case(device: str, name: str) -> tuple[str, list[str]]:
    base, sets = OPTIMIZERS[name]
    if device == "cpu":
        return ready(f"cpu_dense_tiny32k_{base}"), list(sets)
    if (
        base == "shampoo_eo_stock"
    ):  # no L4 Shampoo example: the Muon example with the Shampoo optimizer
        return ready("l4_dense42m_muon_eo_stock"), [*SHAMPOO, *sets]  # later overrides win
    return ready(f"l4_dense42m_{base}"), list(sets)


GROUP_CASES: dict[str, tuple[str, list[str]]] = {
    **{
        f"dense_42m/{o}": (ready(f"l4_dense42m_{o}"), [])
        for o in ("adamw_torch", "muon_eo_stock", "soap_eo_stock")
    },
    "dense_42m/shampoo_eo_stock": (ready("l4_dense42m_muon_eo_stock"), SHAMPOO),
    **{
        f"dense_110m/{o}": (ready(f"l4_dense110m_{o}"), [])
        for o in ("adamw_torch", "muon_eo_stock", "soap_eo_stock")
    },
    "dense_110m/shampoo_eo_stock": (ready("l4_dense110m_muon_eo_stock"), SHAMPOO),
    "m67_hash/adamw_torch": (ready("l4_moe_m67_hash_adamw_torch"), []),
    "m67_hash/muon_eo_stock": (ready("l4_moe_m67_hash_muon_eo_stock"), []),
    "m67_hash/soap_eo_stock": (e2cfg("l4_moe_m67_hash_soap_eo_stock"), []),
    "m67_hash/shampoo_eo_stock": (ready("l4_moe_m67_hash_muon_eo_stock"), SHAMPOO),
    "m67_top2/adamw_torch": (ready("l4_moe_m67_top2_adamw_torch"), []),
    "m67_top2/muon_eo_stock": (ready("l4_moe_m67_top2_muon_eo_stock"), []),
    "m67_top2/soap_eo_stock": (e2cfg("l4_moe_m67_top2_soap_eo_stock"), []),
    "ref_kaggle_t4/adamw": (ready("l4_ref_kaggle_t4_adamw"), []),
    "ref_kaggle_t4/muon_eo_stock:muon_except_router": (e2cfg("l4_ref_kaggle_t4_muon_eo_stock"), []),
    "ref_kaggle_t4/muon_eo_stock:muon_experts": (
        e2cfg("l4_ref_kaggle_t4_muon_eo_stock"),
        ["reference.partition=muon_experts"],
    ),
    "ref_kaggle_t4/muon_eo_stock:muon": (
        e2cfg("l4_ref_kaggle_t4_muon_eo_stock"),
        ["reference.partition=muon"],
    ),
    "ref_mechanism/adamw": (ready("l4_ref_kaggle_t4_adamw"), ["model.name=mechanism"]),
    "ref_mechanism/muon_eo_stock:muon_except_router": (
        e2cfg("l4_ref_kaggle_t4_muon_eo_stock"),
        ["model.name=mechanism"],
    ),
}

# name -> (config, overrides, relative tolerance of parameters and losses)
OWNER_CASES: dict[str, tuple[str, list[str], float]] = {
    **{
        f"dense_{o}_fp64": (
            _sa_case("cpu", o)[0],
            ["model.precision=fp64", *_sa_case("cpu", o)[1]],
            1e-10,
        )
        for o in (
            "adamw_torch",
            "soap_eo_stock",
            "shampoo_eo_stock",
            "kl_shampoo_eo_stock",
            "kl_soap_v3_eo_stock",
        )
    },
    # EO Muon's Newton-Schulz is FP32-only: FP32 parameters, the FP32 path (T-0005 section 1)
    "dense_muon_eo_stock_fp32_highest": (
        ready("cpu_dense_tiny32k_muon_eo_stock"),
        ["model.precision=fp32", "optimizer.matrix.fp32_matmul_prec=highest"],
        1e-5,
    ),
    "moe_hash_adamw_torch_fp64": (
        ready("cpu_moe_tiny32k_hash_adamw_torch"),
        ["model.precision=fp64"],
        1e-10,
    ),
    "moe_hash_muon_eo_stock_fp32_highest": (
        ready("cpu_moe_tiny32k_hash_muon_eo_stock"),
        ["model.precision=fp32", "optimizer.matrix.fp32_matmul_prec=highest"],
        1e-5,
    ),
    "moe_top2_soap_eo_stock_fp64": (
        ready("cpu_moe_tiny32k_top2_soap_eo_stock"),
        ["model.precision=fp64"],
        1e-10,
    ),
}
# shipped precision (FP32, Muon at its default "medium"): bitwise 10 vs 5 + 5 on 2 ranks
OWNER_RESUME_CASES: dict[str, tuple[str, list[str]]] = {
    "dense_soap_eo_stock": (ready("cpu_dense_tiny32k_soap_eo_stock"), []),
    "dense_muon_eo_stock": (ready("cpu_dense_tiny32k_muon_eo_stock"), []),
    "moe_hash_muon_eo_stock": (ready("cpu_moe_tiny32k_hash_muon_eo_stock"), []),
    "moe_top2_soap_eo_stock": (ready("cpu_moe_tiny32k_top2_soap_eo_stock"), []),
}
# name -> (config, overrides, [(ranks, microbatch_size)]); learned top-2 keeps the microbatch partition fixed
# (its auxiliary loss is microbatch-local by design), hash routing also varies the microbatch count
ROUTE_CASES: dict[str, tuple[str, list[str], list[tuple[int, int]]]] = {
    "hash": (ready("cpu_moe_tiny32k_hash_adamw_torch"), [], [(1, 8), (1, 2), (2, 2)]),
    "top2_fp64": (
        ready("cpu_moe_tiny32k_top2_adamw_torch"),
        ["model.precision=fp64"],
        [(1, 2), (2, 2)],
    ),
}
# learned top-2 x EO SOAP on the tiny MoE (idle experts occur within 20 steps): (config, overrides, [(ranks, mb)])
EXPERT_CASE: tuple[str, list[str], list[tuple[int, int]]] = (
    ready("cpu_moe_tiny32k_top2_soap_eo_stock"),
    [],
    [(1, 2), (2, 2)],
)
# name -> (config, overrides, rule, the unit whose threshold is set tight: it must bind on some step)
CLIP_CASES: dict[str, tuple[str, list[str], str, str]] = {
    "common_hash_adamw_torch": (ready("cpu_moe_tiny32k_hash_adamw_torch"), [], "global", "global"),
    "common_hash_muon_eo_stock": (
        ready("cpu_moe_tiny32k_hash_muon_eo_stock"),
        [],
        "global",
        "global",
    ),
    "reference_muon_adamw_unit_tight": (
        ready("cpu_ref_tiny_muon_eo_stock"),
        ["reference.adamw_clip=0.3", "reference.muon_clip=1.0"],
        "per_unit",
        "adamw",
    ),
    "reference_muon_matrix_unit_tight": (
        ready("cpu_ref_tiny_muon_eo_stock"),
        ["reference.adamw_clip=1.0", "reference.muon_clip=0.2"],
        "per_unit",
        "matrix",
    ),
    "reference_legacy_adamw": (
        ready("cpu_ref_tiny_adamw"),
        ["reference.adamw_clip=0.3"],
        "per_unit",
        "adamw",
    ),
}
L4_RESUME_ARMS: dict[str, tuple[str, list[str]]] = {
    "l4_resume_dense_soap_det": (
        ready("l4_dense42m_soap_eo_stock"),
        ["runtime.deterministic=true"],
    ),
    "l4_resume_m67_hash_muon_det": (
        ready("l4_moe_m67_hash_muon_eo_stock"),
        ["runtime.deterministic=true"],
    ),
}
L4_RUNS: dict[str, tuple[str, list[str]]] = {
    **{
        f"dense42m_{o}": (ready(f"l4_dense42m_{o}"), [])
        for o in ("adamw_torch", "muon_eo_stock", "soap_eo_stock")
    },
    **{
        f"dense110m_{o}": (ready(f"l4_dense110m_{o}"), [])
        for o in ("adamw_torch", "muon_eo_stock", "soap_eo_stock")
    },
    "m67_hash_adamw_torch": (ready("l4_moe_m67_hash_adamw_torch"), []),
    "m67_hash_muon_eo_stock": (ready("l4_moe_m67_hash_muon_eo_stock"), []),
    "m67_hash_soap_eo_stock": (e2cfg("l4_moe_m67_hash_soap_eo_stock"), []),
    "m67_top2_adamw_torch": (ready("l4_moe_m67_top2_adamw_torch"), []),
    "m67_top2_muon_eo_stock": (ready("l4_moe_m67_top2_muon_eo_stock"), []),
    "m67_top2_soap_eo_stock": (e2cfg("l4_moe_m67_top2_soap_eo_stock"), []),
    "ref_kaggle_t4_adamw": (ready("l4_ref_kaggle_t4_adamw"), []),
    "ref_kaggle_t4_muon_eo_stock": (e2cfg("l4_ref_kaggle_t4_muon_eo_stock"), []),
}
CONTRACT_TESTS = ["tests/optim", "tests/moe", "tests/driver", "tests/e2"]
# C1 (RV-0028 F1): the whole selection must be collected and run. The count is that of the design commit
# (tests/e2/test_e2_configs.py re-collects it); the two rev-1 regressions must be among the collected tests.
CONTRACT_TEST_COUNT = 608
REQUIRED_CONTRACT_TESTS = (
    "tests/optim/test_optim_registry.py::test_only_eo_adapter_imports_emerging_optimizers",
    "tests/optim/test_optim_integration.py::test_driver_runs_saves_and_resumes_with_owner_state[ddp-2]",
)
_L4_OPTIMIZERS = ("adamw_torch", "muon_eo_stock", "soap_eo_stock", "adamw")
_L4_MODELS = {
    "dense42m": "dense_42m",
    "dense110m": "dense_110m",
    "m67": "moe_m67",
    "ref": "kaggle_t4",
}


def pytest_env() -> dict[str, str]:
    """The caller's environment without any PYTEST_* variable (PYTEST_ADDOPTS could select, deselect or skip
    tests: RV-0028 F1); OMP_NUM_THREADS as for every other subprocess."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    env["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "2")
    return env


def _pytest_run(cmd: list[str], log: Path) -> int:
    with log.open("a") as f:
        f.write(f"$ {' '.join(cmd)}\n")
        f.flush()
        p = subprocess.run(
            cmd, check=False, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=pytest_env()
        )
    return p.returncode


def collect_contract_tests(log: Path) -> list[str]:
    """Node ids of the contract-test selection, collected without running (same environment as the run)."""
    cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
    p = subprocess.run(
        [*cmd, *CONTRACT_TESTS],
        check=False,
        cwd=REPO,
        capture_output=True,
        text=True,
        env=pytest_env(),
    )
    with log.open("a") as f:
        f.write(
            f"$ {' '.join([*cmd, *CONTRACT_TESTS])} (rc {p.returncode})\n{p.stdout[-3000:]}{p.stderr[-3000:]}\n"
        )
    return [x.strip() for x in p.stdout.splitlines() if "::" in x and not x.startswith(" ")]


def l4_run_plan(name: str) -> dict[str, Any]:
    """What an l4_runs entry must be, from its planned name and config alone (RV-0028 F3): the config file, the
    optimizer, the model, and the family (dense / moe / ref) that decides which measurements are required."""
    opt = next(o for o in _L4_OPTIMIZERS if name.endswith("_" + o))
    family = "ref" if name.startswith("ref_") else "moe" if name.startswith("m67_") else "dense"
    return {
        "config": L4_RUNS[name][0],
        "optimizer": opt,
        "model": _L4_MODELS[name.split("_")[0]],
        "family": family,
    }


ARMS: dict[str, dict[str, Any]] = {
    "cpu_contracts": {"kind": "pytest"},
    "stock_adapter_cpu": {"kind": "stock_adapter", "device": "cpu"},
    "grouping": {"kind": "grouping"},
    "recipes": {"kind": "recipes"},
    "owner_w2": {"kind": "owner"},
    "owner_resume_w2": {"kind": "owner_resume"},
    "routing_counts": {"kind": "routing"},
    "clipping": {"kind": "clip"},
    "expert_refresh_cpu": {"kind": "expert_refresh"},
    "stock_adapter_l4": {"kind": "stock_adapter", "device": "cuda"},
    "l4_resume_dense_soap_det": {"kind": "l4_resume"},
    "l4_resume_m67_hash_muon_det": {"kind": "l4_resume"},
    "l4_runs": {"kind": "l4_runs"},
}
RUN_ORDER = list(ARMS)


# ---------------------------------------------------------------------------------------------
# configs and launching
# ---------------------------------------------------------------------------------------------
def load_spec(config: str, sets: list[str] | tuple[str, ...] = ()):
    from physopt.experiments.runspec import load_runspec

    return load_runspec(str(REPO / config), list(sets))


def tokens_per_step(config: str, sets: list[str] | tuple[str, ...] = ()) -> int:
    d = load_spec(config, sets).data
    return int(d.sequence_length) * int(d.global_batch_sequences)


def steps_sets(config: str, sets: list[str] | tuple[str, ...], steps: int) -> list[str]:
    """Overrides for a run of exactly ``steps`` updates: the step stop, the LR horizon (``target_main_tokens``)
    and the token budget all set to ``steps`` full batches."""
    tokens = steps * tokens_per_step(config, sets)
    return [
        *sets,
        f"protocol.steps={steps}",
        f"protocol.target_main_tokens={tokens}",
        f"resources.max_main_tokens={tokens}",
    ]


def train(
    config: str, ranks: int, runs: Path, log: Path, sets: list[str], extra: list[str] | None = None
) -> Path:
    """One ``physopt run`` (``torchrun`` with gloo for ``ranks > 1``); returns the new run directory."""
    before = set(runs.glob("*")) if runs.exists() else set()
    args = ["run", "--config", str(REPO / config), "--runs-root", str(runs)]
    all_sets = [*sets, *(["runtime.backend=ddp"] if ranks > 1 else [])]
    for s in all_sets:
        args += ["--set", s]
    e1._run(e1._physopt(ranks, [*args, *(extra or [])]), log)
    new = [d for d in runs.glob("*") if d not in before and d.is_dir()]
    if len(new) != 1:
        raise RuntimeError(f"expected one new run directory under {runs}, found {new}")
    return new[0]


def _descendants(root: int) -> set[int]:
    """``root`` and every process below it (from /proc): the orchestrator's own launch tree."""
    children: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
        except OSError:
            continue
        ppid = int(stat[stat.rindex(")") + 2 :].split()[1])
        children.setdefault(ppid, []).append(int(d.name))
    out, todo = set(), [root]
    while todo:
        x = todo.pop()
        if x not in out:
            out.add(x)
            todo.extend(children.get(x, []))
    return out


class GpuSampler:
    """GPU compute processes sampled every ``interval`` seconds from :meth:`start` to :meth:`stop` (a background
    thread). A process that is not in this orchestrator's launch tree is another job (contention). A failed
    query is counted as failed, never as an empty GPU; a job shorter than the interval can be missed."""

    def __init__(self, interval: float = GPU_SAMPLE_SECONDS) -> None:
        import threading

        self.interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self.n_samples = 0
        self.n_failed = 0
        self.foreign: set[str] = set()
        self.t_start = self.t_stop = 0.0

    def sample(self) -> None:
        try:
            r = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError):
            self.n_failed += 1
            return
        if r.returncode != 0:
            self.n_failed += 1
            return
        self.n_samples += 1
        ours = _descendants(os.getpid())
        for line in r.stdout.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if not parts or not parts[0]:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                self.foreign.add(line.strip())  # unparseable: report it, do not assume it is ours
                continue
            if pid not in ours:
                self.foreign.add(f"{pid} {parts[1] if len(parts) > 1 else '?'}")

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.interval)

    def start(self) -> GpuSampler:
        self.t_start = time.time()
        self._thread.start()
        return self

    def stop(self, window: str) -> dict[str, Any]:
        self._stop.set()
        if self._thread.ident is not None:  # started
            self._thread.join()
        self.sample()  # one last look at the end of the window
        self.t_stop = time.time()
        contended: bool | None = True if self.foreign else (None if self.n_failed else False)
        return {
            "window": window,
            "interval_seconds": self.interval,
            "started": self.t_start,
            "stopped": self.t_stop,
            "n_samples": self.n_samples,
            "n_failed_queries": self.n_failed,
            "foreign_processes": sorted(self.foreign),
            # True: another job was seen; False: every query succeeded and saw none; None: unknown
            "contended": contended,
        }


# ---------------------------------------------------------------------------------------------
# reading runs
# ---------------------------------------------------------------------------------------------
def metrics_rows(run_dir: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines() if x]


def source_for(config: str, sets: list[str]):
    from physopt.experiments import driver
    from physopt.experiments import models as model_registry

    spec = load_spec(config, sets)
    info = model_registry.model_info(spec.model.name)
    return driver.SOURCE_FACTORIES[spec.data.kind](spec, info.vocab)


def next_ids(ckpt: Path, config: str, sets: list[str]) -> dict[int, list[int]]:
    """Per rank: the global batch the restored data cursor would hand out next."""
    from physopt.runtime.checkpoint import load_rank_state, read_manifest

    out = {}
    for r in sorted(int(k) for k in read_manifest(ckpt)["rank_state"]):
        src = source_for(config, sets)
        src.load_state_dict(load_rank_state(ckpt, r)["data_cursor"])
        out[r] = [int(x) for x in src.peek_global_batch()]
    return out


def fresh_ids(config: str, sets: list[str], step: int) -> list[int]:
    """Absolute reference: global batch ``step`` (0-based) of a fresh data stream."""
    src = source_for(config, sets)
    for _ in range(step):
        src.next_global_batch()
    return [int(x) for x in src.peek_global_batch()]


def _integral_counter(v: Any) -> int | None:
    """``v`` as an int if it is an integral, non-negative number (an int, or a float / 0-d tensor holding an
    integer), else None; nothing is truncated."""
    if hasattr(v, "item") and getattr(v, "numel", lambda: 1)() == 1:
        v = v.item()
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    if isinstance(v, float) and not (math.isfinite(v) and v.is_integer()):
        return None
    return int(v) if v >= 0 else None


def soap_refresh_counts(ckpt: Path, problems: list[str] | None = None) -> dict[str, int]:
    """Per SOAP matrix (parameter name): the optimizer's own update counter. EO v0.5.0 SOAP has no refresh
    interval: every step accumulates the Kronecker factors and recomputes the eigenbasis (eigh on the first, QR
    power iteration after), so this counter is the number of eigenbasis refreshes of that matrix. Owner-private
    state of every rank. Strict (RV-0028 F6): every SOAP matrix (one with a ``Q_L`` tensor) must have exactly one
    owner rank and an integral, non-negative ``step`` there; a duplicate owner, a missing or non-integral counter is
    a problem. Problems are appended to ``problems``; without that list the first one raises."""
    from physopt.runtime.checkpoint import load_rank_state, read_manifest

    found: list[str] = []
    m = read_manifest(ckpt)
    out: dict[str, int] = {}
    owner: dict[str, int] = {}
    for r in sorted(int(k) for k in m["rank_state"]):
        opt = load_rank_state(ckpt, r).get("optimizer") or {}
        tensors = opt.get("tensors") or {}
        soap = {k.split("/")[1] for k in tensors if k.endswith("/Q_L")}
        scalars = opt.get("scalars") or {}
        for name in sorted(soap):
            if name in owner:
                found.append(f"{name}: SOAP state on ranks {owner[name]} and {r}")
                continue
            owner[name] = r
            c = _integral_counter((scalars.get(name) or {}).get("step"))
            if c is None:
                found.append(
                    f"{name}: rank {r} step {(scalars.get(name) or {}).get('step')!r} not an integral counter"
                )
                continue
            out[name] = c
    if found and problems is None:
        raise RuntimeError(f"{ckpt}: " + "; ".join(found[:5]))
    if problems is not None:
        problems.extend(f"{Path(ckpt).name}: {x}" for x in found)
    return out


def expected_soap_matrices(spec) -> list[str]:
    """The matrices SOAP must hold state for, by the independent rule of :func:`expected_matrix_names` (CPU build
    of the case's model); empty unless the optimizer is SOAP."""
    if spec.optimizer.name != "soap_eo_stock":
        return []
    from physopt.experiments import assemble

    adapter = assemble.build_adapter(spec, seed=spec.experiment.seed, device="cpu")
    return expected_matrix_names(spec, adapter)


def soap_counts_ok(counts: dict[str, int], expected: list[str], n: int) -> bool:
    """Every expected matrix, and no other, has been refreshed exactly ``n`` times."""
    return bool(expected) and counts == {name: n for name in expected}


_EXPERT_MATRIX = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.[a-z_]+\.weight$")


def expert_of(name: str) -> tuple[int, int] | None:
    """(model layer, expert) of a common-MoE expert projection, None for any other parameter."""
    m = _EXPERT_MATRIX.match(name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def moe_layer_numbers(spec) -> list[int] | None:
    """Model layer numbers of the routed layers, in the order of the expert-count table's rows (size table)."""
    from physopt.experiments import models as model_registry

    m = model_registry.MOE_MODELS.get(spec.model.name)
    return [int(x) for x in m.moe_layers()] if m is not None else None


def expert_activity(run_dir: Path, first: int, last: int, expect: dict[str, int]) -> dict[str, Any]:
    """Per routed layer, from the per-step routing telemetry (``moe_routing`` events, computed from the step's
    committed expert counts): the number of (step, expert) pairs with no token over steps ``first..last``, and the
    steps that had one. ``complete``: exactly one event per step, each with ``experts_active`` (an integer in
    [0, experts]) for every routed layer."""
    ev = [json.loads(x) for x in (run_dir / "events.jsonl").read_text().splitlines() if x]
    rows = [e for e in ev if e.get("event") == "moe_routing" and first <= int(e["step"]) <= last]
    steps = [int(e["step"]) for e in rows]
    complete = sorted(steps) == list(range(first, last + 1))
    idle: dict[str, int] = {}
    idle_steps: dict[str, list[int]] = {}
    for e in rows:
        act = {
            k.split("/")[1]: v
            for k, v in (e.get("metrics") or {}).items()
            if k.endswith("/experts_active")
        }
        if len(act) != expect["layers"]:
            complete = False
        for layer, v in act.items():
            if not isinstance(v, (int, float)) or v != int(v) or not 0 <= v <= expect["experts"]:
                complete = False
                continue
            n_idle = expect["experts"] - int(v)
            idle[layer] = idle.get(layer, 0) + n_idle
            if n_idle:
                idle_steps.setdefault(layer, []).append(int(e["step"]))
    return {
        "first": first,
        "last": last,
        "complete": complete,
        "idle_expert_steps": idle,
        "steps_with_idle_expert": idle_steps,
    }


def soap_counts_routed_ok(
    counts: dict[str, int],
    expected: list[str],
    n: int,
    activity: dict[str, Any] | None,
    layers: list[int] | None,
    experts: int | None,
) -> dict[str, bool]:
    """SOAP refresh counters of a common-MoE run (an expert with no token on a step has no gradient, so stock SOAP
    does not touch it on that step). Every expected matrix and no other has a counter; every non-expert matrix
    ``n``; the projections of one expert share one counter; per routed layer the counters' total shortfall
    from ``n`` (one projection per expert) equals that layer's idle (step, expert) pairs in the routing telemetry;
    every counter >= MIN_REFRESH_EVENTS. A Dense run (no layers) needs every counter = ``n``.

    Scope (RV-0028 F5): the telemetry gives idle pairs per layer, not per expert, so this is a per-layer
    consistency check plus the M2 minimum (>= 2 refresh events per matrix); it does not identify which expert was
    idle on which step (exchanging two experts' counters within a layer passes). The per-expert, per-step rule is
    established on CPU by C11 (expert_refresh_cpu, 1 process and 2 ranks)."""
    if layers is None:
        return {"matrices": soap_counts_ok(counts, expected, n)}
    by_expert: dict[tuple[int, int], set[int]] = {}
    other_ok = True
    for name in expected:
        c = counts.get(name)
        ex = expert_of(name)
        if ex is None:
            other_ok = other_ok and c == n
        elif c is not None:
            by_expert.setdefault(ex, set()).add(int(c))
    want_experts = {(lay, e) for lay in layers for e in range(experts or 0)}
    shared = set(by_expert) == want_experts and all(len(v) == 1 for v in by_expert.values())
    act = activity or {}
    idle = act.get("idle_expert_steps") or {}
    shortfall_ok = (
        bool(act.get("complete"))
        and shared
        and set(idle) == {f"L{lay}" for lay in layers}
        and all(
            sum(n - next(iter(by_expert[(lay, e)])) for e in range(experts or 0)) == idle[f"L{lay}"]
            for lay in layers
        )
    )
    values = [int(c) for c in counts.values()]
    return {
        "matrices": bool(expected) and set(counts) == set(expected),
        "non_expert_every_step": other_ok,
        "one_counter_per_expert": shared,
        "shortfall_equals_idle_expert_steps": shortfall_ok,
        "at_least_two_refresh_events": bool(values)
        and min(values) >= MIN_REFRESH_EVENTS
        and max(values) <= n,
    }


def run_topology(run_dir: Path, ckpt: Path) -> dict[str, Any]:
    """What a run actually was (RV-0028 F4): world size from the run manifest and from the checkpoint (its
    manifest and its number of rank states), and the microbatch size the run manifest's spec records."""
    from physopt.runtime.checkpoint import read_manifest

    man = json.loads((run_dir / "manifest.json").read_text())
    ck = read_manifest(ckpt)
    return {
        "run_world_size": man.get("world_size"),
        "checkpoint_world_size": ck.get("world_size"),
        "checkpoint_rank_states": len(ck.get("rank_state") or {}),
        "microbatch_size": ((man.get("spec") or {}).get("runtime") or {}).get("microbatch_size"),
    }


def expert_refresh_steps(
    run_dir: Path, steps: int, layers: list[int], experts: int
) -> dict[str, Any]:
    """Per step ``t`` of a run checkpointed at every step: each SOAP counter's increment from ``t-1`` to ``t``
    against the committed expert-count table's increment (module ``exposure``, rows = ``layers``): an expert
    projection advances by 1 when its expert received a token on ``t`` and by 0 when it received none; every other
    matrix by 1. Counts the idle and active (step, expert) pairs seen."""
    prev_c: dict[str, int] | None = None
    prev_t = None
    mismatches: list[dict[str, Any]] = []
    problems: list[str] = []
    idle = active = 0
    names: set[str] | None = None
    shape_ok = True
    for st in range(1, steps + 1):
        ck = step_checkpoint(run_dir, st)
        c = soap_refresh_counts(ck, problems)
        tabs = list(module_tensors(ck, "exposure").values())
        if len(tabs) != 1 or tuple(tabs[0].shape) != (len(layers), experts):
            shape_ok = False
            break
        t = tabs[0]
        inc = t if prev_t is None else t - prev_t
        names = set(c) if names is None else names
        if set(c) != names:
            mismatches.append({"step": st, "name": "<matrix set changed>"})
        for lay_i, lay in enumerate(layers):
            for e in range(experts):
                if float(inc[lay_i, e]) > 0:
                    active += 1
                else:
                    idle += 1
        for name, v in sorted(c.items()):
            ex = expert_of(name)
            if ex is not None and ex[0] not in layers:
                mismatches.append({"step": st, "name": name, "reason": "not a routed layer"})
                continue
            want = 1 if ex is None else int(float(inc[layers.index(ex[0]), ex[1]]) > 0)
            got = v - (0 if prev_c is None else prev_c.get(name, 0))
            if got != want:
                mismatches.append({"step": st, "name": name, "got": got, "want": want})
        prev_c, prev_t = c, t
    return {
        "steps": steps,
        "table_shape_ok": shape_ok,
        "matrices": sorted(names or []),
        "idle_expert_steps": idle,
        "active_expert_steps": active,
        "mismatches": mismatches[:50],
        "n_mismatches": len(mismatches),
        "counter_problems": problems[:50],
        "n_counter_problems": len(problems),
    }


def routing_expectation(spec) -> dict[str, int] | None:
    """The routing dimensions of a case from the size tables, not from the routing module: H00 section 4.1
    (``MoESpec``: top-k, MoE layers by the stride rule, experts) for the common MoE models, tfg's ``Tier``
    (active experts, mixture blocks = blocks - dense blocks, experts) for the reference; ``None`` for Dense."""
    from physopt.experiments import models as model_registry

    info = model_registry.model_info(spec.model.name)
    if info.kind == model_registry.MOE:
        m = model_registry.MOE_MODELS[spec.model.name]
        return {"k": int(m.top_k), "layers": len(m.moe_layers()), "experts": int(m.experts)}
    if info.kind == model_registry.REFERENCE:
        t = model_registry.reference_tier(spec.model.name)
        return {
            "k": int(t.num_active_experts),
            "layers": int(t.num_blocks) - int(t.dense_blocks),
            "experts": int(t.num_experts),
        }
    return None


def module_tensors(ckpt: Path, needle: str) -> dict[str, Any]:
    from physopt.runtime.checkpoint import load_tensors, read_manifest

    keys = [k for k in read_manifest(ckpt)["tensors"] if k.startswith("module/") and needle in k]
    return load_tensors(ckpt, keys) if keys else {}


def step_checkpoint(run_dir: Path, step: int) -> Path:
    from physopt.runtime.checkpoint import is_complete

    ck = run_dir / "checkpoints" / f"step-{step:06d}"
    if not is_complete(ck):
        raise RuntimeError(f"no complete checkpoint {ck}")
    return ck


def routing_rows_ok(run_dir: Path, first: int, last: int, expect: dict[str, int]) -> dict[str, Any]:
    """Steps ``first..last`` each have one accepted row whose count check is bound to the case: ``k`` and the
    number of routed layers as stated in ``expect`` (:func:`routing_expectation`), ``N`` the row's own token count,
    and every layer's sum exactly ``k N`` (compared as floats, nothing truncated)."""
    rows = [r for r in metrics_rows(run_dir) if r.get("accepted")]
    steps = [int(r["step"]) for r in rows]
    bad = []
    for r in rows:
        c = r.get("routing_check") or {}
        n = r.get("n_tokens")
        sums = c.get("layer_sums") or []
        valid_n = isinstance(n, int) and not isinstance(n, bool) and n > 0
        want = float(expect["k"]) * float(n) if valid_n else None
        ok = (
            want is not None
            and c.get("ok") is True
            and c.get("k") == expect["k"]
            and c.get("n_tokens") == n
            and float(c.get("k_times_n", math.nan)) == want
            and len(sums) == expect["layers"]
            and all(float(x) == want for x in sums)
        )
        if not ok:
            bad.append(int(r["step"]))
    return {
        "first": first,
        "last": last,
        "steps_complete": steps == list(range(first, last + 1)),
        "all_ok": not bad and len(rows) == last - first + 1,
        "bad_steps": bad[:8],
    }


def checkpoint_finite(ckpt: Path) -> dict[str, Any]:
    """Every floating-point tensor of a checkpoint is finite: all replicated tensors (read back, including those
    whose digest equals another checkpoint's) and every rank's owner-private optimizer tensors."""
    import torch

    from physopt.runtime.checkpoint import load_rank_state, load_tensors, read_manifest

    m = read_manifest(ckpt)
    keys = list(m["tensors"])
    bad: list[str] = []
    n = 0
    for i in range(0, len(keys), 64):
        for k, t in load_tensors(ckpt, keys[i : i + 64]).items():
            n += 1
            if t.is_floating_point() and not bool(torch.isfinite(t).all()):
                bad.append(k)
    for r in sorted(m["rank_state"], key=int):
        for k, t in (
            (load_rank_state(ckpt, int(r)).get("optimizer") or {}).get("tensors") or {}
        ).items():
            n += 1
            if t.is_floating_point() and not bool(torch.isfinite(t).all()):
                bad.append(f"rank{r}/{k}")
    return {"finite": not bad and n > 0, "n_checked": n, "nonfinite": bad[:8]}


def _same(a: Any, b: Any) -> bool:
    """Exact equality that keeps types: ``True`` vs ``1`` and ``1`` vs ``1.0`` differ, floats compare by their bits
    (``-0.0`` differs from ``0.0``, a NaN equals the same NaN), tensors by dtype, shape and bytes."""
    import struct

    import torch

    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return set(a) == set(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        return struct.pack("<d", a) == struct.pack("<d", b)
    if isinstance(a, torch.Tensor):
        return _bytes_equal(a, b)
    return bool(a == b)


def module_state_same(a: Path, b: Path) -> bool:
    """Rank-private module state of every rank of two checkpoints, compared exactly with :func:`_same`."""
    from physopt.runtime.checkpoint import load_rank_state, read_manifest

    ra, rb = read_manifest(a)["rank_state"], read_manifest(b)["rank_state"]
    return set(ra) == set(rb) and all(
        _same(load_rank_state(a, int(r))["modules"], load_rank_state(b, int(r))["modules"])
        for r in ra
    )


def _layout_of(x: Any) -> Any:
    """The shape of a nested state record: keys, list lengths and leaf types (values left out)."""
    if isinstance(x, dict):
        return {k: _layout_of(v) for k, v in sorted(x.items())}
    if isinstance(x, (list, tuple)):
        return [_layout_of(v) for v in x]
    return type(x).__name__


def _module_counters(modules: Any) -> list[Any]:
    """Per module: the exact count record of the last committed step (``last_check``: k, N, k N, per-layer sums);
    floating telemetry (``last_metrics``) is left out."""
    return [m.get("last_check") if isinstance(m, dict) else None for m in (modules or [])]


def resume_structure(a: Path, b: Path) -> dict[str, Any]:
    """What a resumed checkpoint must match exactly even where FP32 values drift: the layout (key, dtype, shape) of
    every replicated tensor and of every rank's owner-private optimizer tensors, the private scalars (SOAP refresh
    counters) and container structure, and the rank-private module state. The private tensors' values are
    compared too (max abs per rank, reported) and checked to be finite."""
    import torch

    from physopt.runtime.checkpoint import load_rank_state, read_manifest

    def layout(t: dict[str, Any]) -> dict[str, tuple[str, tuple[int, ...]]]:
        return {k: (v["dtype"], tuple(v["shape"])) for k, v in t.items()}

    ma, mb = read_manifest(a), read_manifest(b)
    private: dict[str, Any] = {}
    for r in sorted(set(ma["rank_state"]) | set(mb["rank_state"]), key=int):
        ra, rb = ma["rank_state"].get(r) or {}, mb["rank_state"].get(r) or {}
        oa, ob = ra.get("optimizer") or {}, rb.get("optimizer") or {}
        la, lb = layout(oa.get("tensors") or {}), layout(ob.get("tensors") or {})
        sa, sb = load_rank_state(a, int(r)), load_rank_state(b, int(r))
        e: dict[str, Any] = {
            "present_in_both": bool(ra) and bool(rb),
            "n_private_tensors": len(la),
            "layout_equal": la == lb,
            "scalars_equal": oa.get("scalars") == ob.get("scalars"),
            "structure_equal": oa.get("structure") == ob.get("structure"),
            # rank-private module state: keys and leaf types, and the exact counters, must match; the whole
            # record (floating telemetry included) is reported
            "module_layout_equal": _layout_of(sa.get("modules")) == _layout_of(sb.get("modules")),
            "module_counters_equal": _same(
                _module_counters(sa.get("modules")), _module_counters(sb.get("modules"))
            ),
            "module_state_equal": _same(sa.get("modules"), sb.get("modules")),
            "max_abs": None,
            "finite": None,
        }
        if la == lb and la:
            ta, tb = sa["optimizer"]["tensors"], sb["optimizer"]["tensors"]
            fin, worst = True, 0.0
            for k in la:
                x, y = ta[k], tb[k]
                if x.is_floating_point():
                    fin = fin and bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all())
                if x.numel():
                    worst = max(worst, float((x.double() - y.double()).abs().max()))
            e["max_abs"], e["finite"] = worst, fin
        private[str(r)] = e
    return {
        "replicated_layout_equal": layout(ma["tensors"]) == layout(mb["tensors"]),
        "private": private,
    }


def loss_trend(run_dir: Path, n: int = 10) -> dict[str, Any]:
    ls = e1.losses(run_dir)
    vals = [ls[s] for s in sorted(ls)]
    finite = all(math.isfinite(v) for v in vals)
    first = sum(vals[:n]) / max(1, len(vals[:n]))
    last = sum(vals[-n:]) / max(1, len(vals[-n:]))
    return {
        "finite": finite,
        "mean_first": first,
        "mean_last": last,
        "decreased": finite and last < first,
    }


def segments(run_dir: Path, skip: int) -> dict[str, float]:
    rows = [r for r in metrics_rows(run_dir) if r.get("accepted") and int(r["step"]) > skip]
    out: dict[str, float] = {}
    for r in rows:
        for k, v in (r.get("times") or {}).items():
            out[k] = out.get(k, 0.0) + float(v)
    return {k: v / max(1, len(rows)) for k, v in out.items()}


# ---------------------------------------------------------------------------------------------
# in-process assembly (exactly the driver's build sequence, single process)
# ---------------------------------------------------------------------------------------------
def assemble_spec(config: str, sets: list[str], device: str | None = None, source=None):
    import torch

    from physopt.experiments import assemble, driver
    from physopt.experiments import models as model_registry
    from physopt.runtime.dist import DistEnv, apply_determinism

    spec = load_spec(config, sets)
    apply_determinism(
        spec.runtime.deterministic
    )  # as run_training: precision flags (+ determinism)
    dev = torch.device(device or spec.runtime.device)
    env = DistEnv(device=dev)
    driver.seed_rank(spec.experiment.seed, 0)
    info = model_registry.model_info(spec.model.name)
    adapter = assemble.build_adapter(spec, seed=spec.experiment.seed, device=dev)
    if source is None:
        source = driver.SOURCE_FACTORIES[spec.data.kind](spec, info.vocab)
    optimizer = assemble.build_optimizer_for(spec, adapter, env)
    asm = assemble.build_runner(spec, env, adapter, source, optimizer, driver.runner_config(spec))
    return spec, env, adapter, asm


# ---------------------------------------------------------------------------------------------
# stock vs adapter (protected)
# ---------------------------------------------------------------------------------------------
# registry name -> (upstream module that defines the class, class name), written here independently of the
# adapter's mapping. Only optim/eo_adapter.py imports Emerging-Optimizers (T-0005 contract test), so the class
# objects are taken from eo_adapter.EO_CLASSES and must be exactly the class that upstream module defines (not a
# subclass, wrapper or another EO class): a wrong entry in the adapter's mapping fails here.
STOCK_PROVENANCE: dict[str, tuple[str, str]] = {
    "muon_eo_stock": ("emerging_optimizers.orthogonalized_optimizers.muon", "Muon"),
    "soap_eo_stock": ("emerging_optimizers.legacy_soap.soap", "SOAP"),
    "shampoo_eo_stock": ("emerging_optimizers.shampoo.shampoo", "Shampoo"),
    "kl_shampoo_eo_stock": ("emerging_optimizers.shampoo.shampoo", "KlShampoo"),
    "kl_soap_v3_eo_stock": ("emerging_optimizers.shampoo.soap_v3", "KlSoapV3"),
}


def stock_provenance(cls: Any) -> dict[str, Any]:
    """Where a class object comes from: defining module, qualified name, the module's file."""
    import sys

    mod = sys.modules.get(getattr(cls, "__module__", ""))
    return {
        "class": f"{getattr(cls, '__module__', '?')}.{getattr(cls, '__qualname__', '?')}",
        "file": getattr(mod, "__file__", None),
    }


def _stock_classes(source: dict[str, Any] | None = None) -> dict[str, Any]:
    """The upstream EO classes for the stock side: the adapter's EO_CLASSES entries, each checked against
    STOCK_PROVENANCE (``source`` replaces the mapping in tests)."""
    import sys

    if source is None:
        from physopt.optim import eo_adapter

        source = eo_adapter.EO_CLASSES
    out: dict[str, Any] = {}
    for name, (mod, qual) in STOCK_PROVENANCE.items():
        cls = source.get(name)
        defined = sys.modules.get(mod)
        if (
            cls is None
            or getattr(cls, "__module__", None) != mod
            or getattr(cls, "__qualname__", None) != qual
            or defined is None
            or getattr(defined, qual, None) is not cls
        ):
            raise RuntimeError(
                f"stock class for {name!r} is {cls!r}, not {mod}.{qual} as defined upstream"
            )
        out[name] = cls
    return out


def stock_optimizers(spec, adapter) -> list[tuple[Any, float]]:
    """The upstream classes constructed directly on ``adapter``: the EO class on the hidden matrices with the
    configured constructor arguments, ``torch.optim.AdamW`` (decay / no-decay groups) on the rest. Returns
    ``[(optimizer, lr scale relative to the Runner's LR)]``."""
    import torch

    from physopt.models.spec import decay_groups
    from physopt.optim import grouping

    o = spec.optimizer
    if o.name == "adamw_torch":
        matrix, adamw = [], adapter.names()
    else:
        matrix, adamw = grouping.partition(adapter, dict(o.roles) if o.roles else None)
    out: list[tuple[Any, float]] = []
    if matrix:
        kw = {
            k: (tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in dict(o.matrix).items()
        }
        cls = _stock_classes()[o.name]
        out.append((cls([adapter.parameter(n) for n in matrix], **kw), kw["lr"] / o.lr))
    keep = set(adamw)
    groups = [
        {
            "params": [adapter.parameter(n) for n in gs.params if n in keep],
            "weight_decay": gs.weight_decay,
        }
        for gs in decay_groups(adapter, o.weight_decay, o.decay_rule, tuple(o.no_decay_names))
    ]
    out.append(
        (
            torch.optim.AdamW(
                [g for g in groups if g["params"]], lr=o.lr, betas=tuple(o.betas), eps=o.eps
            ),
            1.0,
        )
    )
    return out


def _bytes_equal(x: Any, y: Any) -> bool:
    """Bitwise: the same bytes (so +0.0 vs -0.0 and different NaN payloads are differences)."""
    return bool(
        x.dtype == y.dtype
        and x.shape == y.shape
        and torch_equal_bytes(x.reshape(-1).contiguous(), y.reshape(-1).contiguous())
    )


def torch_equal_bytes(x: Any, y: Any) -> bool:
    import torch

    if x.numel() == 0:
        return y.numel() == 0
    return torch.equal(x.view(torch.uint8), y.view(torch.uint8))


def _compare_tensors(a: dict[str, Any], b: dict[str, Any], acc: dict[str, Any]) -> None:
    """Per tensor: bitwise (same bytes) or the max abs difference, recorded under its key in ``acc["differing"]``;
    a non-finite value on either side is recorded in ``acc["nonfinite"]`` (never a zero difference)."""
    import torch

    if set(a) != set(b):
        acc["mismatch"].append(f"keys {sorted(set(a) ^ set(b))[:4]}")
        acc["structure_ok"] = False
        return
    for k, x in a.items():
        y = b[k]
        if isinstance(x, torch.Tensor):
            if not isinstance(y, torch.Tensor) or x.dtype != y.dtype or x.shape != y.shape:
                acc["mismatch"].append(f"{k}: type/dtype/shape")
                acc["structure_ok"] = False
                continue
            acc["n"] += 1
            if x.is_floating_point() and not (
                bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all())
            ):
                acc["nonfinite"].append(k)
            if _bytes_equal(x, y):
                continue
            d = float((x.double() - y.double()).abs().max()) if x.numel() else 0.0
            if not math.isfinite(d):
                d = math.inf
            acc["differing"][k] = d
            acc["max_abs"] = max(acc["max_abs"], d)
            if len(acc["mismatch"]) < 6:
                acc["mismatch"].append(f"{k}: max abs {d:.3e}")
        elif x != y:
            acc["structure_ok"] = False
            acc["mismatch"].append(f"{k}: {x!r} vs {y!r}")


def _stock_state(adapter, opts) -> dict[str, dict[str, Any]]:
    by_id = {id(p): n for n, p in adapter.named_parameters()}
    out: dict[str, dict[str, Any]] = {}
    for opt, _ in opts:
        for p, e in opt.state.items():
            if e:
                out[by_id[id(p)]] = dict(e)
    return out


def _composite_state(adapter, comp) -> dict[str, dict[str, Any]]:
    flat = comp.all_params()
    by_id = {id(p): n for n, p in adapter.named_parameters()}
    return {by_id[id(flat[i])]: dict(e) for i, e in comp.state_dict()["state"].items() if e}


def _side_diff(a_adapter, a_state, b_adapter, b_state) -> dict[str, Any]:
    acc: dict[str, Any] = {
        "n": 0,
        "max_abs": 0.0,
        "mismatch": [],
        "structure_ok": True,
        "differing": {},
        "nonfinite": [],
    }
    pa = {n: p.detach() for n, p in a_adapter.named_parameters()}
    pb = {n: p.detach() for n, p in b_adapter.named_parameters()}
    _compare_tensors(
        {f"param/{n}": t for n, t in pa.items()}, {f"param/{n}": t for n, t in pb.items()}, acc
    )
    if set(a_state) != set(b_state):
        acc["structure_ok"] = False
        acc["mismatch"].append("state entries differ")
    for n in sorted(set(a_state) & set(b_state)):
        _compare_tensors(
            {f"state/{n}/{k}": v for k, v in a_state[n].items()},
            {f"state/{n}/{k}": v for k, v in b_state[n].items()},
            acc,
        )
    acc["finite"] = not acc["nonfinite"]
    acc["bitwise"] = acc["structure_ok"] and acc["finite"] and not acc["differing"]
    acc["n_state_entries"] = len(a_state)
    return acc


def stock_vs_adapter(config: str, sets: list[str], steps: int) -> dict[str, Any]:
    """Real training through the assembled Runner (adapter / composite path, W=1). At every optimizer step the
    Runner's post-clip gradients and its LR are handed to two copies of the model updated by the upstream
    classes constructed directly (stock and stock floor). After each step, parameters and every optimizer
    state tensor / scalar of adapter vs stock and stock vs stock floor are compared."""
    import torch

    from physopt.experiments import assemble

    sets = steps_sets(config, sets, steps)
    spec, env, adapter, asm = assemble_spec(config, sets)
    runner, comp = asm.runner, asm.optimizer
    sides = []
    for _ in range(2):
        a = assemble.build_adapter(spec, seed=spec.experiment.seed, device=env.device)
        sides.append((a, stock_optimizers(spec, a)))
    init_equal = all(
        _side_diff(adapter, {}, a, {})["bitwise"] for a, _ in sides
    )  # identical initial weights
    orig_step = comp.step

    def mirrored(closure=None):
        lr = runner.schedule.lr(runner.clock.committed_main_tokens)  # the LR of the step in flight
        grads = [p.grad for p in adapter.params]
        for a, opts in sides:
            for p, g in zip(a.params, grads, strict=True):
                p.grad = None if g is None else g.detach().clone()
            for opt, scale in opts:
                for grp in opt.param_groups:
                    grp["lr"] = lr * scale
                opt.step()
            for p in a.params:
                p.grad = None
        return orig_step() if closure is None else orig_step(closure)

    comp.step = mirrored  # type: ignore[method-assign]
    per_step = []
    for i in range(steps):
        res = runner.train_step()
        (s1, o1), (s2, o2) = sides
        ad = _side_diff(adapter, _composite_state(adapter, comp), s1, _stock_state(s1, o1))
        fl = _side_diff(s1, _stock_state(s1, o1), s2, _stock_state(s2, o2))
        per_step.append(
            {
                "step": i + 1,
                "accepted": bool(res.accepted),
                "loss": float(res.loss),
                "adapter_vs_stock": {
                    k: ad[k]
                    for k in (
                        "bitwise",
                        "max_abs",
                        "n",
                        "n_state_entries",
                        "mismatch",
                        "structure_ok",
                        "finite",
                        "nonfinite",
                        "differing",
                    )
                },
                "stock_vs_floor": {
                    k: fl[k]
                    for k in ("bitwise", "max_abs", "n", "structure_ok", "finite", "differing")
                },
            }
        )
    n_params = len(adapter.params)
    stock_eo = [
        stock_provenance(type(opt)) for opt, _ in sides[0][1] if type(opt) is not torch.optim.AdamW
    ]  # the EO class(es) the stock side constructed directly (none for adamw_torch)
    return {
        "config": config,
        "sets": sets,
        "optimizer": spec.optimizer.name,
        "stock_classes": sorted(p["class"] for p in stock_eo),
        "stock_files": sorted(str(p["file"]) for p in stock_eo),
        "model": spec.model.name,
        "device": str(env.device),
        "steps": steps,
        "initial_weights_equal": init_equal,
        "n_params": n_params,
        "per_step": per_step,
    }


# ---------------------------------------------------------------------------------------------
# grouping (protected)
# ---------------------------------------------------------------------------------------------
_HIDDEN_MATRIX = re.compile(r"\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.weight$")


def expected_matrix_names(spec, adapter) -> list[str]:
    """Independent statement of who belongs to the matrix optimizer.

    Dense / common MoE: the two-dimensional attention and MLP / expert projections by parameter path (not the
    adapter's roles or physopt.optim.grouping); embeddings, the tied head, norms and routers stay on AdamW.
    Reference: tfg's own ``optim.parameter_groups`` of the vendored model and ``PARTITIONS[partition]``.
    """
    from physopt.experiments import models as model_registry

    o = spec.optimizer
    info = model_registry.model_info(spec.model.name)
    if o.name in ("adamw", "adamw_torch"):
        return []
    names = {id(p): n for n, p in adapter.named_parameters()}
    if info.kind == model_registry.REFERENCE:
        from physopt.models.reference_moe import tfg

        t = tfg()
        kinds = t.optim.PARTITIONS[spec.reference.partition]
        groups = t.optim.parameter_groups(adapter.model)
        return sorted(
            names[id(p)] for g, ps in groups.items() if kinds.get(g) == "muon" for p in ps
        )
    return sorted(
        n for n, p in adapter.named_parameters() if p.ndim == 2 and _HIDDEN_MATRIX.search(n)
    )


def grouping_check(config: str, sets: list[str]) -> dict[str, Any]:
    from physopt.experiments import assemble, driver
    from physopt.experiments import models as model_registry
    from physopt.runtime.data import SyntheticSource
    from physopt.runtime.dist import DistEnv

    spec = load_spec(config, sets)
    info = model_registry.model_info(spec.model.name)
    adapter = assemble.build_adapter(spec, seed=spec.experiment.seed, device="cpu")
    env = DistEnv()
    comp = assemble.build_optimizer_for(spec, adapter, env)
    groups: list[dict[str, Any]] = []
    if comp is None:  # legacy ``adamw``: the Runner's own AdamW over the recipe's groups
        src = SyntheticSource(
            vocab_size=info.vocab,
            sequence_length=spec.data.sequence_length,
            global_batch_sequences=spec.data.global_batch_sequences,
            num_sequences=4 * spec.data.global_batch_sequences,
            seed=0,
            min_valid_fraction=0.5,
        )
        asm = assemble.build_runner(spec, env, adapter, src, None, driver.runner_config(spec))
        for i, g in enumerate(asm.runner.optimizer.param_groups):
            groups.append(
                {
                    "part": "adamw",
                    "name": str(g.get("group_name", i)),
                    "params": list(g["params"]),
                    "wd": float(g["weight_decay"]),
                }
            )
    else:
        for part in comp.parts:
            for i, g in enumerate(part.opt.param_groups):
                groups.append(
                    {
                        "part": part.kind,
                        "name": str(g.get("group_name", i)),
                        "params": list(g["params"]),
                        "wd": float(g.get("weight_decay", 0.0)),
                    }
                )
    names = {id(p): n for n, p in adapter.named_parameters()}
    model_params = {id(p): p for p in adapter.model.parameters() if p.requires_grad}
    count = Counter(id(p) for g in groups for p in g["params"])
    duplicated = sorted(names.get(i, "?") for i, c in count.items() if c != 1)
    missing = sorted(names.get(i, "?") for i in set(model_params) - set(count))
    extra = sorted(names.get(i, "?") for i in set(count) - set(model_params))
    numel_groups = sum(p.numel() for g in groups for p in g["params"])
    numel_model = sum(p.numel() for p in model_params.values())
    total = int(assemble.parameter_counts(adapter, spec)["total"])
    matrix = sorted(names[id(p)] for g in groups if g["part"] == "matrix" for p in g["params"])
    expected = expected_matrix_names(spec, adapter)
    decay_bad = sorted(
        names[id(p)]
        for g in groups
        if g["part"] == "adamw"
        for p in g["params"]
        if (p.ndim < 2) != (g["wd"] == 0.0)
    )
    return {
        "config": config,
        "sets": list(sets),
        "model": spec.model.name,
        "optimizer": spec.optimizer.name,
        "partition": spec.reference.partition if info.kind == model_registry.REFERENCE else None,
        "groups": [
            {
                "part": g["part"],
                "name": g["name"],
                "n": len(g["params"]),
                "numel": sum(p.numel() for p in g["params"]),
                "wd": g["wd"],
            }
            for g in groups
        ],
        "n_unique_params": len(model_params),
        "duplicated": duplicated,
        "missing": missing,
        "extra": extra,
        "numel_groups": numel_groups,
        "numel_model": numel_model,
        "total_parameters": total,
        "n_matrix": len(matrix),
        "matrix_equals_expected": matrix == expected,
        "matrix_not_expected": sorted(set(matrix) - set(expected))[:8],
        "expected_not_matrix": sorted(set(expected) - set(matrix))[:8],
        "decay_rule_violations": decay_bad[:8],
    }


# ---------------------------------------------------------------------------------------------
# recipes kept apart (protected)
# ---------------------------------------------------------------------------------------------
_RECIPE_PROBE = r"""
import json, sys
from pathlib import Path
from physopt.experiments import e2_m2 as E
spec, env, adapter, asm = E.assemble_spec(sys.argv[1], [], device="cpu")
root = str(E.VENDOR_DIR.resolve())
vendor = root + "/"
def where(mod):
    f = getattr(mod, "__file__", None)
    return str(Path(f).resolve()) if f else None
mods = list(sys.modules.items())
tfg = {m: where(mod) for m, mod in mods if m == "tfg" or m.startswith("tfg.")}
vendor_files = sorted({w for _, mod in mods if (w := where(mod)) and w.startswith(vendor)})
import physopt, subprocess
def git(*a):
    r = subprocess.run(["git", "-C", root, *a], capture_output=True, text=True)
    return r.returncode, r.stdout.strip()
head_rc, head = git("rev-parse", "HEAD")
st_rc, st = git("status", "--porcelain")
print("E2-RECIPE " + json.dumps({
    "identity": asm.identity, "vendor_root": root, "physopt_file": where(physopt),
    "vendor_head": head if head_rc == 0 else None, "vendor_clean": st_rc == 0 and not st,
    "tfg_modules": tfg, "vendor_files": vendor_files}, default=str))
"""


def recipe_probe(config: str) -> dict[str, Any]:
    """In a fresh interpreter (the caller's environment, PYTHONPATH included): assemble ``config`` and list every
    ``tfg`` module with the file it was loaded from, and every loaded file under the vendor checkout."""
    r = subprocess.run(
        [sys.executable, "-c", _RECIPE_PROBE, config],
        check=False,
        cwd=REPO,
        capture_output=True,
        text=True,
        env={**os.environ, "OMP_NUM_THREADS": "2"},
    )
    line = next((x for x in r.stdout.splitlines() if x.startswith("E2-RECIPE ")), None)
    if r.returncode != 0 or line is None:
        return {"ok": False, "returncode": r.returncode, "stderr": r.stderr[-2000:]}
    return {"ok": True, **json.loads(line[len("E2-RECIPE ") :])}


def vendor_clean() -> bool:
    r = subprocess.run(
        ["git", "-C", str(VENDOR_DIR), "status", "--porcelain"],
        check=False,
        capture_output=True,
        text=True,
    )
    return r.returncode == 0 and not r.stdout.strip()


def vendor_head() -> str:
    r = subprocess.run(
        ["git", "-C", str(VENDOR_DIR), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return r.stdout.strip()


# ---------------------------------------------------------------------------------------------
# clipping (protected)
# ---------------------------------------------------------------------------------------------
class _PreClipSnapshot:
    """A research module registered first: ``after_backward`` sees the reduced, pre-clip gradients."""

    name = "e2_pre_clip_snapshot"

    def __init__(self) -> None:
        self.grads: list[Any] | None = None

    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        return None

    def rank_state_dict(self) -> dict[str, Any]:
        return {}

    def load_rank_state_dict(self, state: dict[str, Any]) -> None:
        return None

    def after_backward(self, runner: Any, ctx: Any) -> None:
        self.grads = [
            None if p.grad is None else p.grad.detach().clone() for p in runner.adapter.params
        ]

    def after_commit(self, runner: Any, ctx: Any) -> None:
        return None


def clip_unit_errors(pre: list[Any], got: list[Any], idx: list[int], coef: float) -> dict[str, Any]:
    """One unit of one step: the largest relative error of the post-clip gradients against ``pre x coef``, whether
    every pre / post value is finite (a non-finite value makes the error infinite, it is never skipped), and
    whether the gradients are unchanged (for a non-binding coefficient)."""
    import torch

    worst, finite, unchanged = 0.0, True, True
    for j in idx:
        if pre[j] is None or got[j] is None:
            finite, worst = False, math.inf
            continue
        if not (bool(torch.isfinite(pre[j]).all()) and bool(torch.isfinite(got[j]).all())):
            finite, worst = False, math.inf
            continue
        want = pre[j].double() * coef
        diff = float((got[j].double() - want).abs().max()) if want.numel() else 0.0
        scale = float(want.abs().max()) if want.numel() else 0.0
        err = diff / (scale or 1.0)
        worst = err if not math.isfinite(err) else max(worst, err)
        unchanged = unchanged and _bytes_equal(got[j], pre[j])
    return {"post_rel_err": worst, "finite": finite, "unchanged": unchanged}


def clip_check(config: str, sets: list[str], rule: str, steps: int) -> dict[str, Any]:
    """Assembled Runner (W=1). Per step: pre-clip gradients (first module), post-clip gradients (at the
    optimizer step) and the logged norms. The units (which parameters share one norm, at which threshold)
    are stated independently of the clip code: the global rule = every parameter at ``optimizer.clip_norm``;
    the reference rule = each optimizer's parameters at that optimizer's threshold. Per unit the expected
    norm is torch's FP32 total norm of the pre-clip gradients of exactly that unit (the primitive both tfg
    and the Runner use), the coefficient ``min(1, c / (norm + 1e-6))``; the FP64 norm is recorded as a
    sanity bound (FP32 accumulation over large tensors on CPU is good to ~1e-3, not 1e-7)."""
    import torch

    sets = steps_sets(config, sets, steps)
    spec, _env, adapter, asm = assemble_spec(config, sets)
    runner = asm.runner
    names = [n for n, _ in adapter.named_parameters()]
    index = {n: i for i, n in enumerate(names)}
    snap = _PreClipSnapshot()
    runner.modules.insert(0, snap)
    post: dict[str, Any] = {}
    opt = runner.optimizer
    orig_step = opt.step

    def capture(closure=None):
        post["grads"] = [
            None if p.grad is None else p.grad.detach().clone() for p in adapter.params
        ]
        return orig_step() if closure is None else orig_step(closure)

    opt.step = capture  # type: ignore[method-assign]

    # the units the rule should use, stated independently of the clip hook
    if rule == "global":
        units = {"global": (names, float(spec.optimizer.clip_norm))}
        hook_units = None
    else:
        r = spec.reference
        comp = asm.optimizer
        if comp is None:  # legacy AdamW: one optimizer, one unit
            units = {"adamw": (names, float(r.adamw_clip))}
        else:
            by_id = {id(p): n for n, p in adapter.named_parameters()}
            units = {}
            for part in comp.parts:
                key = "adamw" if part.kind == "adamw" else "matrix"
                thr = float(r.adamw_clip) if key == "adamw" else float(r.muon_clip)
                units[key] = ([by_id[id(p)] for p in part.params], thr)
        hook = next(m for m in runner.modules if getattr(m, "name", "") == "reference_clip").hook
        hook_units = {u.name: (sorted(u.params), float(u.clip_norm)) for u in hook.units}

    per_step = []
    for i in range(steps):
        post.clear()
        snap.grads = None
        res = runner.train_step()
        pre = snap.grads
        rec: dict[str, Any] = {"step": i + 1, "accepted": bool(res.accepted)}
        if not res.accepted or pre is None or "grads" not in post:
            per_step.append(rec)
            continue
        got = post["grads"]
        # every parameter has a gradient after the clip exactly where it had one before
        rec["presence_match"] = all((pre[j] is None) == (got[j] is None) for j in range(len(names)))
        logged = asm.routing.metrics() if asm.routing is not None else {}
        for u, (members, thr) in units.items():
            idx = [index[n] for n in members if pre[index[n]] is not None]
            norm64 = math.sqrt(sum(float(pre[j].double().pow(2).sum()) for j in idx))
            # the norm the rule prescribes, computed with torch's FP32 primitive over the stated unit
            norm = float(torch.nn.utils.get_total_norm([pre[j] for j in idx], 2.0)) if idx else 0.0
            coef = min(1.0, thr / (norm + 1e-6))
            ue = clip_unit_errors(pre, got, idx, coef)
            if rule == "global":
                lg_norm, lg_coef = float(res.grad_norm), float(res.clip_coef)
            else:
                lg_norm = logged.get(f"clip/{u}/grad_norm")
                lg_coef = logged.get(f"clip/{u}/coef")
            rec[u] = {
                "n_with_grad": len(idx),
                "norm": norm,
                "norm_fp64": norm64,
                "fp32_vs_fp64_rel": abs(norm - norm64) / max(norm64, 1e-30),
                "coef": coef,
                "binds": coef < 1.0,
                "finite": ue["finite"] and math.isfinite(norm) and math.isfinite(norm64),
                "post_rel_err": ue["post_rel_err"],
                "unchanged_when_not_binding": ue["unchanged"] if coef == 1.0 else None,
                "logged_norm": lg_norm,
                "logged_coef": lg_coef,
                "logged_norm_rel_err": None
                if lg_norm is None
                else abs(lg_norm - norm) / max(norm, 1e-30),
            }
        per_step.append(rec)
    return {
        "config": config,
        "sets": sets,
        "rule": rule,
        "units": {u: {"n_params": len(m), "threshold": t} for u, (m, t) in units.items()},
        "hook_units_match": None
        if hook_units is None
        else {u: (sorted(m), t) for u, (m, t) in units.items()} == hook_units,
        "all_params_covered": sorted(n for m, _ in units.values() for n in m) == sorted(names),
        "per_step": per_step,
    }


# ---------------------------------------------------------------------------------------------
# in-process GPU resume (protected)
# ---------------------------------------------------------------------------------------------
def inprocess_resume(
    config: str, sets: list[str], steps: int, split: int, work: Path
) -> dict[str, Any]:
    """One process, the arm's own split and LR horizon: Runner A trains ``split`` steps and is saved, then trains
    on to ``steps`` and is saved again; A is freed; Runner B is assembled afresh, loads the split checkpoint and
    trains on to ``steps``. Losses after the split and the final checkpoints (every replicated and owner-private
    item, RNG, cursor, clock) and the rank-private module state must be bitwise equal.

    This is the exactness of save / restore / continue at the split, optimizer update included, without the
    confound of a fresh process: on the L4 a process that has not yet run training steps can give 1-ulp different
    FP32 GEMM results for identical inputs (found while designing E-2 with SOAP: identical restored state and
    gradients; a process warmed by two training steps reproduces the continuous run bit for bit), which SOAP-type
    optimizers then amplify (T-0005 section 1)."""
    import gc

    import torch

    from physopt.experiments.compare import compare_states
    from physopt.runtime.checkpoint import load_checkpoint, save_checkpoint
    from physopt.runtime.dist import apply_determinism

    sets = steps_sets(config, sets, steps)
    spec = load_spec(config, sets)
    determinism = apply_determinism(spec.runtime.deterministic)
    work.mkdir(parents=True, exist_ok=False)
    _, _, adapter_a, asm_a = assemble_spec(config, sets)
    first = [bool(asm_a.runner.train_step().accepted) for _ in range(split)]
    save_checkpoint(asm_a.runner, work / "split")
    # A runs to the end first, then B is assembled and restored: the process-global RNG is never shared
    # between interleaved steps of the two Runners
    la = [
        (bool(r.accepted), float(r.loss))
        for r in (asm_a.runner.train_step() for _ in range(steps - split))
    ]
    save_checkpoint(asm_a.runner, work / "continuous")
    del adapter_a, asm_a
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _, _, _adapter_b, asm_b = assemble_spec(config, sets)
    verification = load_checkpoint(asm_b.runner, work / "split")
    lb = [
        (bool(r.accepted), float(r.loss))
        for r in (asm_b.runner.train_step() for _ in range(steps - split))
    ]
    save_checkpoint(asm_b.runner, work / "restored")
    rep = compare_states(work / "continuous", work / "restored")
    rep.pop("items", None)
    return {
        "config": config,
        "sets": sets,
        "steps": steps,
        "split": split,
        "work": str(work),
        "determinism": determinism,
        "first_accepted": len(first) == split and all(first),
        "verification_ok": bool(verification["ok"]),
        "losses_continuous": la,
        "losses_restored": lb,
        "losses_equal": la == lb and len(la) == steps - split,
        "compare": e1._slim(rep),
        "module_private_state_equal": module_state_same(work / "continuous", work / "restored"),
    }


def reload_state(config: str, sets: list[str], ckpt: Path, work: Path) -> dict[str, Any]:
    """In a fresh process (the caller runs this in its own interpreter): assemble the Runner of ``config`` with
    exactly the run's overrides, load ``ckpt`` and save the live state again without taking a step. The saved
    copy is the full state the resumed process starts from (parameters, every optimizer tensor and scalar
    including the owner-private ones, module state, RNG, data cursor, clock)."""
    from physopt.experiments.compare import compare_states
    from physopt.runtime.checkpoint import load_checkpoint, save_checkpoint

    work.mkdir(parents=True, exist_ok=False)
    _, _, _adapter, asm = assemble_spec(config, sets)
    verification = load_checkpoint(asm.runner, ckpt)
    out = work / "reloaded"
    save_checkpoint(asm.runner, out)
    rep = compare_states(ckpt, out)
    rep.pop("items", None)
    return {
        "checkpoint": str(ckpt),
        "reloaded": str(out),
        "verification_ok": bool(verification["ok"]),
        "compare": e1._slim(rep),
        "module_private_state_equal": module_state_same(ckpt, out),
    }


# ---------------------------------------------------------------------------------------------
# arms
# ---------------------------------------------------------------------------------------------
def loss_rel_diff_max(l1: dict[int, float], l2: dict[int, float]) -> float:
    """Largest per-step relative loss difference; infinite if the steps differ or any loss or distance at any
    step is not finite (checked before reducing, so an earlier finite step cannot hide a later NaN)."""
    if not l1 or set(l1) != set(l2):
        return math.inf
    worst = 0.0
    for k in sorted(l1):
        a, b = float(l1[k]), float(l2[k])
        d = abs(a - b) / max(abs(a), 1e-30)
        if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(d)):
            return math.inf
        worst = max(worst, d)
    return worst


def clip_telemetry_ok(rows: list[dict[str, Any]], units: list[str], steps: int) -> bool:
    """Reference runs: every one of ``steps`` accepted steps logs, for each optimizer unit, a finite numeric
    pre-clip norm >= 0 and a finite numeric coefficient in (0, 1]."""

    def num(x: Any) -> bool:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

    acc = [r for r in rows if r.get("accepted")]
    ok = len(acc) == steps
    for r in acc:
        t = r.get("routing") or {}
        for u in units:
            g, c = t.get(f"clip/{u}/grad_norm"), t.get(f"clip/{u}/coef")
            ok = ok and num(g) and g >= 0 and num(c) and 0 < c <= 1
    return ok


def median_step_seconds(run_dir: Path, skip: int) -> float:
    """Median wall time of the accepted steps after ``skip`` (the mean of the two central steps for an even
    count)."""
    import statistics

    secs = [
        sum(float(v) for v in r["times"].values())
        for r in metrics_rows(run_dir)
        if r.get("accepted") and int(r["step"]) > skip
    ]
    return statistics.median(secs) if secs else math.nan


def _model_rel_l2(cmp_items: list[dict[str, Any]]) -> float:
    """The largest model rel-L2; an invalid (NaN / infinite) distance of any tensor makes it infinite (Python's
    ``max`` would drop a NaN)."""
    model = [float(i.get("rel_l2", 0.0)) for i in cmp_items if i["key"].startswith("model/")]
    if not model or not all(math.isfinite(x) for x in model):
        return float("inf")
    return max(model)


def run_arm(name: str, out: Path, runs_root: Path) -> dict[str, Any]:
    from physopt.experiments.compare import compare_states
    from physopt.runtime.checkpoint import load_rank_state, read_manifest

    arm = ARMS[name]
    adir = out / name
    adir.mkdir(parents=True, exist_ok=True)
    log = adir / "commands.log"
    runs = runs_root / "e2" / name
    t0 = time.time()
    res: dict[str, Any] = {"arm": name, "commit": e1._commit(exclude=out), "started": t0}
    sha = res["commit"]["sha"]
    kind = arm["kind"]
    os.chdir(REPO)  # relative data manifests resolve against the repository root

    if kind == "pytest":
        xml = adir / "junit.xml"
        res["pytest_env_dropped"] = sorted(k for k in os.environ if k.startswith("PYTEST_"))
        nodes = collect_contract_tests(log)
        res["collected"] = {
            "n": len(nodes),
            "required_present": {t: t in nodes for t in REQUIRED_CONTRACT_TESTS},
        }
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            *CONTRACT_TESTS,
            f"--junitxml={xml}",
        ]
        rc = _pytest_run(cmd, log)
        root = ET.parse(xml).getroot()
        suites = [root] if root.tag == "testsuite" else list(root)
        res["pytest"] = {
            k: sum(int(s.get(k, 0)) for s in suites)
            for k in ("tests", "failures", "errors", "skipped")
        }
        res["pytest"]["returncode"] = rc

    elif kind == "stock_adapter":
        res["cases"] = {}
        import gc

        import torch

        for opt_name in OPTIMIZERS:
            cfg, sets = _sa_case(arm["device"], opt_name)
            res["cases"][opt_name] = stock_vs_adapter(cfg, sets, SA_STEPS)
            gc.collect()  # three model copies per case: free them before the next one
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    elif kind == "grouping":
        res["cases"] = {k: grouping_check(c, s) for k, (c, s) in GROUP_CASES.items()}

    elif kind == "recipes":
        res["common"] = recipe_probe(ready("cpu_moe_tiny32k_hash_adamw_torch"))
        res["common_top2"] = recipe_probe(ready("cpu_moe_tiny32k_top2_adamw_torch"))
        res["reference"] = recipe_probe(ready("cpu_ref_tiny_adamw"))
        res["repo"] = str(REPO.resolve())
        res["vendor_dir"] = str(VENDOR_DIR.resolve())
        res["vendor_head"] = vendor_head()
        res["vendor_clean"] = vendor_clean()

    elif kind == "owner":
        res["cases"] = {}
        for case, (cfg, sets, tol) in OWNER_CASES.items():
            s = steps_sets(cfg, sets, OWNER_STEPS)
            one = train(cfg, 1, runs / case, log, s)
            two = train(cfg, 2, runs / case, log, s)
            c1, c2 = e1.final_checkpoint(one), e1.final_checkpoint(two)
            rep = compare_states(c1, c2)
            m2 = read_manifest(c2)
            comp2 = (m2.get("optimizer") or {}).get("composite") or {}
            owners = sorted(
                {int(v) for v in ((comp2.get("owners") or {}).get("table") or {}).values()}
            )
            l1, l2 = e1.losses(one), e1.losses(two)
            m1 = read_manifest(c1)
            expect = routing_expectation(load_spec(cfg, s))
            exp = [
                i for i in rep["items"] if i["key"].startswith("module/") and "exposure" in i["key"]
            ]
            exp_keys = [
                sorted(k for k in m["tensors"] if k.startswith("module/") and "exposure" in k)
                for m in (m1, m2)
            ]
            private = {
                r: bool((load_rank_state(c2, r).get("optimizer") or {}).get("tensors"))
                for r in (0, 1)
            }
            res["cases"][case] = {
                "runs": [str(one), str(two)],
                "tolerance": tol,
                "world_sizes": [read_manifest(c1)["world_size"], m2["world_size"]],
                "model_rel_l2_max": _model_rel_l2(rep["items"]),
                # the same tensors on both sides (a key missing on one side is not compared away)
                "keys_equal": not rep["only_in_a"] and not rep["only_in_b"],
                "n_model_tensors": sum(1 for i in rep["items"] if i["key"].startswith("model/")),
                "shapes_dtypes_equal": all(
                    i["shape_equal"] and i["dtype_equal"] for i in rep["items"]
                ),
                "loss_steps": [sorted(l1), sorted(l2)],
                "loss_rel_diff_max": loss_rel_diff_max(l1, l2),
                "owner_ranks": owners,
                "private_state_on_rank": private,
                "is_matrix_optimizer": "adamw_torch" not in case,
                "finite": [checkpoint_finite(c1), checkpoint_finite(c2)],
                "routing_expect": expect,
                "exposure_keys": exp_keys,
                # MoE: one exposure table [routed layers, experts] on both sides, as the size tables state
                "exposure_shapes": [
                    [m["tensors"][k]["shape"] for k in ks]
                    for m, ks in zip((m1, m2), exp_keys, strict=True)
                ],
                "exposure_max_abs": max((float(i.get("max_abs", 0.0)) for i in exp), default=None),
                "evidence": [
                    e1.evidence_check(d, resumed=False, last=OWNER_STEPS, commit=sha, gpu=False)
                    for d in (one, two)
                ],
            }

    elif kind == "owner_resume":
        res["cases"] = {}
        for case, (cfg, sets) in OWNER_RESUME_CASES.items():
            s = steps_sets(cfg, sets, OWNER_STEPS)
            cont = train(cfg, 2, runs / case, log, s)
            first = train(cfg, 2, runs / case, log, s, ["--stop-after-steps", str(OWNER_SPLIT)])
            resumed = train(cfg, 2, runs / case, log, s, ["--resume", str(first)])
            cc, cf, cr = (
                e1.final_checkpoint(cont),
                e1.final_checkpoint(first),
                e1.final_checkpoint(resumed),
            )
            rep = compare_states(cc, cr)
            rep.pop("items", None)
            ids_c, ids_r = next_ids(cc, cfg, s), next_ids(cr, cfg, s)
            expected = fresh_ids(cfg, s, OWNER_STEPS)
            mods = all(
                _same(load_rank_state(cc, r)["modules"], load_rank_state(cr, r)["modules"])
                for r in (0, 1)
            )
            res["cases"][case] = {
                "runs": [str(cont), str(first), str(resumed)],
                "compare": e1._slim(rep),
                "exact": e1._exact_checks(rep),
                "finite": [checkpoint_finite(cc), checkpoint_finite(cr)],
                "module_private_state_equal": mods,
                "next_ids_equal": ids_c == ids_r,
                "next_ids_absolute_ok": all(
                    v == expected for v in [*ids_c.values(), *ids_r.values()]
                )
                and len(ids_r) == 2,
                "split_steps": e1._read_steps(cf),
                "cursor_steps": {
                    "continuous": e1.cursor_steps(cc),
                    "first": e1.cursor_steps(cf),
                    "resumed": e1.cursor_steps(cr),
                },
                "evidence": [
                    e1.evidence_check(cont, resumed=False, last=OWNER_STEPS, commit=sha, gpu=False),
                    e1.evidence_check(
                        first, resumed=False, last=OWNER_SPLIT, commit=sha, gpu=False, stopped=True
                    ),
                    e1.evidence_check(
                        resumed,
                        resumed=True,
                        first=OWNER_SPLIT + 1,
                        last=OWNER_STEPS,
                        commit=sha,
                        gpu=False,
                    ),
                ],
            }

    elif kind == "routing":
        res["cases"] = {}
        for case, (cfg, sets, variants) in ROUTE_CASES.items():
            expect = routing_expectation(load_spec(cfg, sets))
            assert expect is not None, case
            dirs = {}
            for ranks, mb in variants:
                s = steps_sets(
                    cfg,
                    [*sets, f"runtime.microbatch_size={mb}", "protocol.checkpoint_every=1"],
                    ROUTE_STEPS,
                )
                dirs[f"w{ranks}_mb{mb}"] = train(cfg, ranks, runs / case, log, s)
            tables = {
                v: [
                    module_tensors(step_checkpoint(d, st), "exposure")
                    for st in range(1, ROUTE_STEPS + 1)
                ]
                for v, d in dirs.items()
            }
            ref = next(iter(tables))
            equal_steps = []
            for st in range(ROUTE_STEPS):
                a = tables[ref][st]
                equal_steps.append(
                    all(
                        set(tables[v][st]) == set(a)
                        and all(bool((tables[v][st][k] == a[k]).all()) for k in a)
                        for v in tables
                    )
                    and len(a) > 0
                )
            # per-step increments of the committed table [routed layers, experts]: every layer adds exactly k * N_t,
            # with k and the table's shape from the size tables and N_t the step's own token count
            incr_ok = {}
            shape = (expect["layers"], expect["experts"])
            for v, d in dirs.items():
                n_tok = {
                    int(r["step"]): int(r["n_tokens"]) for r in metrics_rows(d) if r.get("accepted")
                }
                prev = None
                ok = set(n_tok) == set(range(1, ROUTE_STEPS + 1))
                for st in range(ROUTE_STEPS):
                    tabs = list(tables[v][st].values())
                    if not ok or len(tabs) != 1 or tuple(tabs[0].shape) != shape:
                        ok = False
                        break
                    t = tabs[0]
                    inc = t if prev is None else t - prev
                    want = float(expect["k"]) * float(n_tok[st + 1])
                    ok = all(float(x) == want for x in inc.sum(dim=1).tolist())
                    prev = t
                incr_ok[v] = ok
            res["cases"][case] = {
                "runs": {v: str(d) for v, d in dirs.items()},
                "routing_expect": expect,
                "tables_equal_every_step": equal_steps,
                "increments_equal_k_times_n": incr_ok,
                "routing_rows": {
                    v: routing_rows_ok(d, 1, ROUTE_STEPS, expect) for v, d in dirs.items()
                },
                "evidence": {
                    v: e1.evidence_check(d, resumed=False, last=ROUTE_STEPS, commit=sha, gpu=False)
                    for v, d in dirs.items()
                },
            }

    elif kind == "expert_refresh":
        cfg, sets, variants = EXPERT_CASE
        spec = load_spec(cfg, sets)
        expect = routing_expectation(spec)
        layers = moe_layer_numbers(spec)
        assert expect is not None and layers is not None and len(layers) == expect["layers"]
        res["routing_expect"] = expect
        res["moe_layers"] = layers
        res["soap_expected"] = expected_soap_matrices(spec)
        res["variants"] = {}
        for ranks, mb in variants:
            s = steps_sets(
                cfg,
                [*sets, f"runtime.microbatch_size={mb}", "protocol.checkpoint_every=1"],
                EXPERT_STEPS,
            )
            d = train(cfg, ranks, runs / f"w{ranks}_mb{mb}", log, s)
            res["variants"][f"w{ranks}_mb{mb}"] = {
                "run": str(d),
                "ranks": ranks,
                "topology": run_topology(d, step_checkpoint(d, EXPERT_STEPS)),
                "per_step": expert_refresh_steps(d, EXPERT_STEPS, layers, expect["experts"]),
                "routing_rows": routing_rows_ok(d, 1, EXPERT_STEPS, expect),
                "final_checkpoint_finite": checkpoint_finite(step_checkpoint(d, EXPERT_STEPS)),
                "evidence": e1.evidence_check(
                    d, resumed=False, last=EXPERT_STEPS, commit=sha, gpu=False
                ),
            }

    elif kind == "clip":
        res["cases"] = {
            k: {**clip_check(c, s, rule, CLIP_STEPS), "tight_unit": tight}
            for k, (c, s, rule, tight) in CLIP_CASES.items()
        }

    elif kind == "l4_resume":
        cfg, sets = L4_RESUME_ARMS[name]
        # every run also saves at the split, so the continuous trajectory's state there can be compared
        s = steps_sets(cfg, [*sets, f"protocol.checkpoint_every={RESUME_SPLIT}"], RESUME_STEPS)
        spec = load_spec(cfg, s)
        res["optimizer"] = spec.optimizer.name
        res["routing_expect"] = expect = routing_expectation(spec)
        res["soap_expected"] = soap_expected = expected_soap_matrices(spec)
        attempt = runs / f"attempt-{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"
        res["attempt_dir"] = str(attempt)
        sampler = GpuSampler().start()
        reps = [train(cfg, 1, runs, log, s) for _ in range(2)]
        first = train(cfg, 1, runs, log, s, ["--stop-after-steps", str(RESUME_SPLIT)])
        resumed = train(cfg, 1, runs, log, s, ["--resume", str(first)])
        # context for the drift after the split (reported, not a control): the same config with default kernels
        s_def = [
            *[x for x in s if not x.startswith("runtime.deterministic=")],
            "runtime.deterministic=false",
        ]
        reps_def = [train(cfg, 1, runs, log, s_def) for _ in range(2)]
        cf = e1.final_checkpoint(first)
        me = [sys.executable, "-m", "physopt.experiments.e2_m2"]
        set_args = [a for x in s for a in ("--set", x)]
        # cold process: load the split checkpoint and save the live state again without a step
        rl_json = adir / "reload_state.json"
        e1._run(
            [*me, "reload-state", "--config", cfg, *set_args, "--ckpt", str(cf)]
            + ["--work", str(attempt / "reload"), "--json", str(rl_json)],
            log,
        )
        # one process: save at the split, continue, restore into a fresh Runner, continue (same horizon)
        ip_json = adir / "inprocess_resume.json"
        e1._run(
            [*me, "inprocess-resume", "--config", cfg, *[a for x in sets for a in ("--set", x)]]
            + ["--steps", str(RESUME_STEPS), "--split", str(RESUME_SPLIT)]
            + ["--work", str(attempt / "inprocess"), "--json", str(ip_json)],
            log,
        )
        res["gpu"] = sampler.stop("from the first to the last process of this arm")
        res["reload"] = json.loads(rl_json.read_text())
        res["inprocess_resume"] = json.loads(ip_json.read_text())
        cks = [e1.final_checkpoint(d) for d in reps]
        cr = e1.final_checkpoint(resumed)
        c_at_split = step_checkpoint(reps[0], RESUME_SPLIT)
        res["runs"] = [str(d) for d in reps]
        res["first_half_run"], res["resumed_run"] = str(first), str(resumed)
        res["pairs"] = [
            {
                "a": 0,
                "b": 1,
                **e1._slim(e1._compare(cks[0], cks[1])),
                "module_private_state_equal": module_state_same(cks[0], cks[1]),
            }
        ]
        # exact restore: the saved split state is the continuous trajectory's state at the split, and the
        # cold-process reload reproduces it in full
        res["split_vs_continuous_at_split"] = e1._slim(e1._compare(c_at_split, cf))
        res["split_module_state_equal"] = module_state_same(c_at_split, cf)
        res["reload_vs_continuous_at_split"] = e1._slim(
            e1._compare(c_at_split, Path(res["reload"]["reloaded"]))
        )
        lc, lr_ = e1.losses(reps[0]), e1.losses(resumed)
        res["first_resumed_loss"] = {
            "continuous": lc.get(RESUME_SPLIT + 1),
            "resumed": lr_.get(RESUME_SPLIT + 1),
        }
        # after the split, across processes: structure exact, values reported
        res["compare"] = e1._slim(e1._compare(cks[0], cr))
        res["resume_structure"] = resume_structure(cks[0], cr)
        res["resumed_losses_finite"] = all(
            math.isfinite(v) for st, v in lr_.items() if st > RESUME_SPLIT
        ) and sorted(lr_) == list(range(RESUME_SPLIT + 1, RESUME_STEPS + 1))
        cks_def = [e1.final_checkpoint(d) for d in reps_def]
        ipw = Path(res["inprocess_resume"]["work"])
        res["finite"] = {
            "continuous_0": checkpoint_finite(cks[0]),
            "continuous_1": checkpoint_finite(cks[1]),
            "first_half": checkpoint_finite(cf),
            "resumed": checkpoint_finite(cr),
            "reloaded": checkpoint_finite(Path(res["reload"]["reloaded"])),
            "inprocess_continuous": checkpoint_finite(ipw / "continuous"),
            "inprocess_restored": checkpoint_finite(ipw / "restored"),
            "default_0": checkpoint_finite(cks_def[0]),
            "default_1": checkpoint_finite(cks_def[1]),
        }
        res["runs_default_mode"] = [str(d) for d in reps_def]
        res["pairs_default_mode"] = [
            {"a": 0, "b": 1, **e1._slim(e1._compare(cks_def[0], cks_def[1]))}
        ]
        ids_c, ids_r = next_ids(cks[0], cfg, s), next_ids(cr, cfg, s)
        expected = fresh_ids(cfg, s, RESUME_STEPS)
        res["next_ids_equal"] = ids_c == ids_r
        res["next_ids_absolute_ok"] = all(v == expected for v in [*ids_c.values(), *ids_r.values()])
        res["split_steps"] = e1._read_steps(cf)
        res["cursor_steps"] = {
            "continuous": e1.cursor_steps(cks[0]),
            "first": e1.cursor_steps(cf),
            "resumed": e1.cursor_steps(cr),
        }
        soap_problems: list[str] = []
        res["soap_counter_problems"] = soap_problems
        res["soap_refresh_counts"] = {
            "continuous": soap_refresh_counts(cks[0], soap_problems),
            "first": soap_refresh_counts(cf, soap_problems),
            "resumed": soap_refresh_counts(cr, soap_problems),
        }
        ev = {"commit": sha, "gpu": True}
        res["evidence"] = [
            *[
                e1.evidence_check(d, resumed=False, last=RESUME_STEPS, **ev)
                for d in [*reps, *reps_def]
            ],
            e1.evidence_check(first, resumed=False, last=RESUME_SPLIT, stopped=True, **ev),
            e1.evidence_check(
                resumed, resumed=True, first=RESUME_SPLIT + 1, last=RESUME_STEPS, **ev
            ),
        ]
        if expect is not None:
            # every executed step of every process: both continuous and both default-kernel repeats over
            # 1..100, the first half over 1..50 and the resumed process over 51..100 (the join included)
            res["routing_rows"] = {
                **{
                    f"continuous_{i}": routing_rows_ok(d, 1, RESUME_STEPS, expect)
                    for i, d in enumerate(reps)
                },
                **{
                    f"default_{i}": routing_rows_ok(d, 1, RESUME_STEPS, expect)
                    for i, d in enumerate(reps_def)
                },
                "first_half": routing_rows_ok(first, 1, RESUME_SPLIT, expect),
                "resumed": routing_rows_ok(resumed, RESUME_SPLIT + 1, RESUME_STEPS, expect),
            }
        res["throughput"] = [e1.throughput(d, skip=TIMING_SKIP) for d in reps]

    elif kind == "l4_runs":
        res["runs"] = {}
        for run_name, (cfg, sets) in L4_RUNS.items():
            s = steps_sets(cfg, sets, L4_STEPS)
            spec = load_spec(cfg, s)
            expect = routing_expectation(spec)
            soap_expected = expected_soap_matrices(spec)
            sampler = GpuSampler().start()
            d = train(cfg, 1, runs, log, s)
            gpu = sampler.stop("the whole run (launch to exit)")
            ck = e1.final_checkpoint(d)
            rec: dict[str, Any] = {
                "run": str(d),
                "config": cfg,
                "sets": s,
                "optimizer": spec.optimizer.name,
                "model": spec.model.name,
                "recipe": (json.loads((d / "manifest.json").read_text()).get("recipe") or {}),
                "gpu": gpu,
                "evidence": e1.evidence_check(
                    d, resumed=False, last=L4_STEPS, commit=sha, gpu=True
                ),
                "final_checkpoint_finite": checkpoint_finite(ck),
                "loss": loss_trend(d),
                "throughput": e1.throughput(d, skip=TIMING_SKIP),
                "median_step_seconds": median_step_seconds(d, TIMING_SKIP),
                "segments_mean_seconds": segments(d, TIMING_SKIP),
                "routing_expect": expect,
            }
            if expect is not None:
                rec["routing_rows"] = routing_rows_ok(d, 1, L4_STEPS, expect)
            layers = moe_layer_numbers(spec)
            rec["moe_layers"] = layers
            if layers is not None:  # common MoE: idle experts per layer from the routing telemetry
                rec["expert_activity"] = expert_activity(d, 1, L4_STEPS, expect)
            if spec.optimizer.name == "soap_eo_stock":
                rec["soap_expected"] = soap_expected
                rec["soap_counter_problems"] = []
                rec["soap_refresh_counts"] = soap_refresh_counts(ck, rec["soap_counter_problems"])
            if "ref" in cfg:
                bu = module_tensors(ck, "bias_updates")
                rec["bias_updates"] = [int(v.item()) for v in bu.values()]
                rows = [r for r in metrics_rows(d) if r.get("accepted")]
                units = ["adamw"] + (["matrix"] if spec.optimizer.name != "adamw" else [])
                rec["clip_metrics_every_step"] = clip_telemetry_ok(rows, units, L4_STEPS)
            res["runs"][run_name] = rec

    res["seconds"] = time.time() - t0
    (adir / "result.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    return res


# ---------------------------------------------------------------------------------------------
# criteria (fixed before the runs; protected)
# ---------------------------------------------------------------------------------------------
def _sa_ok(case: dict[str, Any], device: str, key: str | None = None) -> dict[str, Any]:
    """C2 for one case. ``key``: the optimizer the arm asked for (RV-0028 F2): the result must be that case
    (optimizer, config and overrides of _sa_case, device, steps) and its stock class the one stated for ``key``,
    never one derived from the result itself."""
    steps = case["per_step"]
    accepted = len(steps) == SA_STEPS and all(s["accepted"] for s in steps)
    covered = all(
        s["adapter_vs_stock"]["n"] > case["n_params"]
        and s["adapter_vs_stock"]["structure_ok"]
        and s["stock_vs_floor"]["structure_ok"]
        for s in steps
    )
    finite = all(s["adapter_vs_stock"]["finite"] and s["stock_vs_floor"]["finite"] for s in steps)
    if device == "cpu":
        equal = all(
            s["adapter_vs_stock"]["bitwise"] and s["stock_vs_floor"]["bitwise"] for s in steps
        )
    else:
        # per tensor: a tensor where adapter and stock differ must also differ between the two stock copies, by
        # at least half as much (noise in one tensor never licenses an error in another)
        equal = all(
            all(
                k in s["stock_vs_floor"]["differing"]
                and d <= FLOOR_FACTOR * s["stock_vs_floor"]["differing"][k]
                for k, d in s["adapter_vs_stock"]["differing"].items()
            )
            for s in steps
        )
    key = case.get("optimizer") if key is None else key
    want = STOCK_PROVENANCE.get(key)
    cfg, sets = _sa_case(device, key) if key in OPTIMIZERS else (None, [])
    # the complete override sequence of the planned run (no later override may change it: RV-0028 F2)
    planned_sets = steps_sets(cfg, sets, SA_STEPS) if cfg is not None else None
    return {
        "case_is_the_planned_one": key in OPTIMIZERS
        and case.get("optimizer") == key
        and case.get("config") == cfg
        and list(case.get("sets") or []) == planned_sets
        and str(case.get("device", "")).split(":")[0] == device
        and case.get("steps") == SA_STEPS,
        "stock_class_upstream": case.get("stock_classes") == ([".".join(want)] if want else []),
        "initial_weights_equal": bool(case["initial_weights_equal"]),
        "all_steps_accepted": accepted,
        "params_and_state_compared": covered,
        "finite": finite,
        "equal": equal,
    }


def _grouping_ok(c: dict[str, Any]) -> bool:
    return (
        not c["duplicated"]
        and not c["missing"]
        and not c["extra"]
        and c["numel_groups"] == c["numel_model"] == c["total_parameters"]
        and c["matrix_equals_expected"]
        and not c["decay_rule_violations"]
        and (c["n_matrix"] > 0) == (c["optimizer"] not in ("adamw", "adamw_torch"))
    )


def _exposure_ok(c: dict[str, Any]) -> bool:
    """MoE: exactly one exposure table on both sides, shaped [routed layers, experts] as the size tables state,
    and equal (max abs 0); Dense: no table."""
    e = c["routing_expect"]
    if e is None:
        return c["exposure_keys"] == [[], []] and c["exposure_max_abs"] is None
    want = [[e["layers"], e["experts"]]]
    return (
        len(c["exposure_keys"][0]) == 1
        and c["exposure_keys"][0] == c["exposure_keys"][1]
        and c["exposure_shapes"] == [want, want]
        and c["exposure_max_abs"] == 0.0
    )


def _owner_ok(c: dict[str, Any]) -> bool:
    return (
        c["world_sizes"] == [1, 2]
        and c["keys_equal"]
        and c["n_model_tensors"] > 0
        and c["shapes_dtypes_equal"]
        and c["model_rel_l2_max"] <= c["tolerance"]
        and c["loss_steps"][0] == c["loss_steps"][1] == list(range(1, OWNER_STEPS + 1))
        and c["loss_rel_diff_max"] <= c["tolerance"]
        and (
            not c["is_matrix_optimizer"]
            or (c["owner_ranks"] == [0, 1] and all(c["private_state_on_rank"].values()))
        )
        and _exposure_ok(c)
        and len(c["finite"]) == 2
        and all(f["finite"] for f in c["finite"])
        and all(e["ok"] for e in c["evidence"])
    )


def _owner_resume_ok(c: dict[str, Any]) -> bool:
    cs = c["cursor_steps"]
    return (
        bool(c["compare"]["identical"])
        and all(c["exact"].values())
        and len(c["finite"]) == 2
        and all(f["finite"] for f in c["finite"])
        and c["module_private_state_equal"]
        and c["next_ids_equal"]
        and c["next_ids_absolute_ok"]
        and c["split_steps"] == OWNER_SPLIT
        and all(
            int(v) == OWNER_STEPS for v in [*cs["continuous"].values(), *cs["resumed"].values()]
        )
        and all(int(v) == OWNER_SPLIT for v in cs["first"].values())
        and len(cs["resumed"]) == 2
        and all(e["ok"] for e in c["evidence"])
    )


def _routing_ok(c: dict[str, Any], variants: list[tuple[int, int]]) -> bool:
    names = {f"w{r}_mb{mb}" for r, mb in variants}
    return (
        set(c["runs"]) == names
        and set(c["increments_equal_k_times_n"]) == names
        and set(c["routing_rows"]) == names
        and set(c["evidence"]) == names
        and len(c["tables_equal_every_step"]) == ROUTE_STEPS
        and all(c["tables_equal_every_step"])
        and all(c["increments_equal_k_times_n"].values())
        and all(
            r["steps_complete"] and r["all_ok"] and (r["first"], r["last"]) == (1, ROUTE_STEPS)
            for r in c["routing_rows"].values()
        )
        and all(e["ok"] for e in c["evidence"].values())
    )


def _clip_ok(c: dict[str, Any]) -> dict[str, bool]:
    steps = [s for s in c["per_step"] if s.get("accepted")]
    units = list(c["units"])
    formula = all(
        s[u]["finite"]
        and s[u]["n_with_grad"] > 0
        and s[u]["post_rel_err"] <= CLIP_RTOL
        and (s[u]["unchanged_when_not_binding"] in (None, True))
        and s[u]["logged_norm_rel_err"] is not None
        and s[u]["logged_norm_rel_err"] <= NORM_RTOL
        and s[u]["fp32_vs_fp64_rel"] <= FP64_NORM_RTOL
        and s[u]["logged_coef"] is not None
        and abs(float(s[u]["logged_coef"]) - s[u]["coef"]) <= CLIP_RTOL
        for s in steps
        for u in units
    )
    out = {
        "all_steps_accepted": len(steps) == CLIP_STEPS,
        "all_params_covered": bool(c["all_params_covered"]),
        "formula_every_step": formula,
        "gradient_presence_kept": all(s.get("presence_match") is True for s in steps),
        "tight_unit_binds": c["tight_unit"] in units
        and any(s[c["tight_unit"]]["binds"] for s in steps),
    }
    if c["rule"] == "global":
        out["some_step_does_not_bind"] = any(not s["global"]["binds"] for s in steps)
    else:
        out["hook_units_match"] = bool(c["hook_units_match"])
        if len(units) > 1:  # per-unit, not global: the units' coefficients differ on some step
            out["coefficients_differ_between_units"] = any(
                len({round(s[u]["coef"], 12) for u in units}) > 1 for s in steps
            )
    return out


def _l4_run_ok(r: dict[str, Any], name: str | None = None) -> dict[str, bool]:
    """C10 for one run. ``name``: the planned run (RV-0028 F3): the record must be that run (config, optimizer,
    model), and the measurements its plan requires (count check for MoE / reference, routing telemetry for MoE,
    SOAP counters for SOAP, bias updates and clip telemetry for the reference) must be there; nothing is chosen
    from the record itself."""
    plan = l4_run_plan(name) if name in L4_RUNS else None
    out = {
        "run_is_the_planned_one": plan is not None
        and r.get("config") == plan["config"]
        and r.get("optimizer") == plan["optimizer"]
        and r.get("model") == plan["model"],
        "evidence_pack": bool(r["evidence"]["ok"]),
        "final_checkpoint_finite": bool(r["final_checkpoint_finite"]["finite"]),
        "loss_finite_and_decreased": bool(r["loss"]["finite"] and r["loss"]["decreased"]),
    }
    family = plan["family"] if plan else ("moe" if r["model"].startswith("moe") else "dense")
    opt = plan["optimizer"] if plan else r["optimizer"]
    if family in ("moe", "ref") or r["routing_expect"] is not None:
        rr = r.get("routing_rows") or {}
        out["count_check_every_step"] = bool(
            r["routing_expect"] is not None
            and rr.get("steps_complete")
            and rr.get("all_ok")
            and (rr.get("first"), rr.get("last")) == (1, L4_STEPS)
        )
    if family == "moe":
        act = r.get("expert_activity") or {}
        out["routing_telemetry_every_step"] = bool(
            r.get("moe_layers")
            and act.get("complete")
            and (act.get("first"), act.get("last")) == (1, L4_STEPS)
        )
    if opt == "soap_eo_stock":
        # Dense: every expected matrix (independent rule), and no other, refreshed at each of the 200 steps;
        # common MoE: idle experts are not refreshed on their idle steps (soap_counts_routed_ok), >= 2 events each
        is_moe = family == "moe"
        layers = r.get("moe_layers")
        sub = soap_counts_routed_ok(
            r.get("soap_refresh_counts") or {},
            r.get("soap_expected") or [],
            L4_STEPS,
            r.get("expert_activity"),
            layers,
            (r.get("routing_expect") or {}).get("experts"),
        )
        out["soap_refresh_events"] = (
            (
                not is_moe
                or (bool(layers) and len(layers) == (r.get("routing_expect") or {}).get("layers"))
            )
            and len(sub) == (5 if is_moe else 1)
            and all(sub.values())
            and r.get("soap_counter_problems") == []
        )
    if family == "ref":
        bu = r.get("bias_updates")
        out["bias_updated_every_successful_step"] = bool(bu) and all(b == L4_STEPS for b in bu)
        out["clip_metrics_every_step"] = bool(r.get("clip_metrics_every_step"))
    return out


def _l4_resume_ok(r: dict[str, Any]) -> dict[str, bool]:
    """L4 resume, deterministic algorithms. Exact restore at the split: the saved split state is bitwise the
    continuous trajectory's state at step 50 (every replicated and owner-private item, module state, RNG, cursor);
    a cold process that loads it holds exactly that state (saved again without a step); the first resumed step's
    loss is bitwise; save / restore / continue at step 50 of the same 100-step horizon is bitwise in one process
    (optimizer updates after the split included). After the split, across processes: the layout of every
    replicated and private tensor, the private scalars (SOAP refresh counters), structure, clock, schedule, RNG,
    cursor and next batch exact; the values are reported (FP32 GEMMs in a fresh process can differ by 1 ulp,
    which SOAP amplifies; see arms.yaml resume_tolerance_note)."""
    cmp, sc = r["compare"], r["compare"]["scalars"]
    rs = r["resume_structure"]
    ip, rl = r["inprocess_resume"], r["reload"]
    fl = r["first_resumed_loss"]
    cs = r["cursor_steps"]
    private = list(rs["private"].values())
    out = {
        **e1._exact_checks(cmp),
        "optimizer_class_composite_structure_equal": bool(
            sc["optimizer_class_equal"]
            and sc["optimizer_composite_equal"]
            and sc["optimizer_structure_equal"]
        ),
        "replicated_layout_equal": bool(rs["replicated_layout_equal"]),
        "private_layout_scalars_structure_equal": bool(private)
        and all(
            e["present_in_both"]
            and e["layout_equal"]
            and e["scalars_equal"]
            and e["structure_equal"]
            for e in private
        ),
        "module_layout_and_counters_equal": bool(private)
        and all(e["module_layout_equal"] and e["module_counters_equal"] for e in private),
        # every tensor of every checkpoint of the arm read back and finite (a NaN written by the last update
        # included), private values finite, every resumed loss finite
        "all_values_finite": set(r["finite"]) == set(FINITE_CHECKPOINTS)
        and all(f["finite"] for f in r["finite"].values())
        and all(e["finite"] in (None, True) for e in private)
        and bool(r["resumed_losses_finite"]),
        "deterministic_repeats_bitwise": bool(r["pairs"])
        and all(
            bool(p["identical"]) and p["module_private_state_equal"] is True for p in r["pairs"]
        ),
        "split_state_equals_continuous_at_split": bool(
            r["split_vs_continuous_at_split"]["identical"]
        )
        and bool(r["split_module_state_equal"]),
        "cold_reload_holds_the_split_state": bool(rl["verification_ok"])
        and bool(rl["compare"]["identical"])
        and bool(rl["module_private_state_equal"])
        and bool(r["reload_vs_continuous_at_split"]["identical"]),
        "first_resumed_loss_bitwise": fl["continuous"] is not None
        and fl["continuous"] == fl["resumed"],
        "inprocess_resume_at_split_bitwise": ip["steps"] == RESUME_STEPS
        and ip["split"] == RESUME_SPLIT
        and bool(ip["first_accepted"])
        and bool(ip["verification_ok"])
        and bool(ip["losses_equal"])
        and bool(ip["compare"]["identical"])
        and bool(ip["module_private_state_equal"]),
        "next_ids_equal": bool(r["next_ids_equal"]),
        "next_ids_absolute_ok": bool(r["next_ids_absolute_ok"]),
        "split_at_50": r["split_steps"] == RESUME_SPLIT,
        "cursor_steps_ok": bool(cs["continuous"])
        and bool(cs["resumed"])
        and all(
            int(v) == RESUME_STEPS for v in [*cs["continuous"].values(), *cs["resumed"].values()]
        )
        and all(int(v) == RESUME_SPLIT for v in cs["first"].values()),
        "evidence_packs": len(r["evidence"]) == 6 and all(e["ok"] for e in r["evidence"]),
    }
    if r["optimizer"] == "soap_eo_stock":
        # keyed by matrix against the independent rule: 100 / 50 / 100 refreshes (the state crosses the split)
        sr, want = r["soap_refresh_counts"], r["soap_expected"]
        out["soap_refresh_crosses_split"] = (
            soap_counts_ok(sr["continuous"], want, RESUME_STEPS)
            and soap_counts_ok(sr["first"], want, RESUME_SPLIT)
            and soap_counts_ok(sr["resumed"], want, RESUME_STEPS)
            and r.get("soap_counter_problems") == []
        )
    if r["routing_expect"] is not None or r.get("is_moe"):
        rr = r.get("routing_rows") or {}
        ranges = {
            "continuous_0": (1, RESUME_STEPS),
            "continuous_1": (1, RESUME_STEPS),
            "default_0": (1, RESUME_STEPS),
            "default_1": (1, RESUME_STEPS),
            "first_half": (1, RESUME_SPLIT),
            "resumed": (RESUME_SPLIT + 1, RESUME_STEPS),
        }
        out["count_check_every_step"] = (
            r["routing_expect"] is not None
            and set(rr) == set(ranges)
            and all(
                rr[k]["steps_complete"] and rr[k]["all_ok"] and (rr[k]["first"], rr[k]["last"]) == v
                for k, v in ranges.items()
            )
        )
    return out


def _recipes_ok(rc: dict[str, Any]) -> dict[str, bool]:
    com, com2, ref = rc.get("common") or {}, rc.get("common_top2") or {}, rc.get("reference") or {}
    # the vendor checkout of the checkout that ran the probe (recorded by the probe itself), so that the
    # results judge the same way when summarized from another checkout
    # it must also be the vendor checkout of the repository that ran the arm (where the arm checked HEAD and
    # cleanliness), and every probe imported physopt from that repository's src/
    root, repo = ref.get("vendor_root"), rc.get("repo")
    root_ok = (
        isinstance(root, str)
        and isinstance(repo, str)
        and root == rc.get("vendor_dir") == f"{repo}/vendor/muon-moe-routing"
        and all(x.get("vendor_root") == root for x in (com, com2))
        and all(str(x.get("physopt_file", "")).startswith(f"{repo}/src/") for x in (com, com2, ref))
    )
    vdir = f"{root}/"
    ref_tfg = ref.get("tfg_modules") or {}
    rec = {
        "probes_ran": all(x.get("ok") for x in (com, com2, ref)),
        "common_loads_no_vendor_code": all(
            x.get("tfg_modules", {"?": None}) == {} and x.get("vendor_files", ["?"]) == []
            for x in (com, com2)
        ),
        # every tfg module the reference recipe used was loaded from the pinned, clean vendor checkout
        "reference_loads_tfg_from_vendor": root_ok
        and bool(ref_tfg)
        and all(isinstance(f, str) and f.startswith(vdir) for f in ref_tfg.values()),
        # checked by the arm and inside every probe, at the root the probe used
        "vendor_at_pin": rc.get("vendor_head") == VENDOR_COMMIT
        and rc.get("vendor_clean") is True
        and all(
            x.get("vendor_head") == VENDOR_COMMIT and x.get("vendor_clean") is True
            for x in (com, com2, ref)
        ),
        "identities_differ": all(
            (x.get("identity") or {}).get("recipe") == "common_hypotheses" for x in (com, com2)
        )
        and (ref.get("identity") or {}).get("recipe") == "reference_reproduction",
    }
    return rec


def _expert_refresh_ok(r: dict[str, Any]) -> dict[str, bool]:
    """Learned top-2 x EO SOAP, every stated variant (1 process, 2 ranks), every step 1..EXPERT_STEPS: each
    expert projection's SOAP counter advanced by 1 exactly when its expert received a token (committed table) and
    by 0 when it received none, every other matrix by 1; the matrix set = the independent rule; both idle and active
    (step, expert) pairs occurred (so both branches of the rule were exercised); count check bound to the size
    tables; final checkpoint finite; evidence packs complete."""
    expect = r.get("routing_expect") or {}
    layers = r.get("moe_layers") or []
    variants = r.get("variants") or {}
    want = {f"w{ranks}_mb{mb}" for ranks, mb in EXPERT_CASE[2]}
    out = {
        "variants_complete": set(variants) == want,
        "layers_from_size_table": bool(layers) and len(layers) == expect.get("layers"),
    }
    planned = {f"w{ranks}_mb{mb}": (ranks, mb) for ranks, mb in EXPERT_CASE[2]}
    for v, c in variants.items():
        ps = c.get("per_step") or {}
        rr = c.get("routing_rows") or {}
        topo = c.get("topology") or {}
        ranks, mb = planned.get(v, (None, None))
        out[f"{v}/topology_as_planned"] = bool(
            ranks is not None
            and topo.get("run_world_size") == ranks
            and topo.get("checkpoint_world_size") == ranks
            and topo.get("checkpoint_rank_states") == ranks
            and topo.get("microbatch_size") == mb
        )
        out[f"{v}/counter_follows_tokens"] = bool(
            ps.get("steps") == EXPERT_STEPS
            and ps.get("table_shape_ok")
            and ps.get("n_mismatches", 1) == 0
            and ps.get("n_counter_problems", 1) == 0
            and ps.get("matrices") == sorted(r.get("soap_expected") or [])
            and bool(r.get("soap_expected"))
        )
        out[f"{v}/idle_and_active_seen"] = bool(
            ps.get("idle_expert_steps", 0) > 0 and ps.get("active_expert_steps", 0) > 0
        )
        out[f"{v}/count_check_every_step"] = bool(
            rr.get("steps_complete")
            and rr.get("all_ok")
            and (rr.get("first"), rr.get("last")) == (1, EXPERT_STEPS)
        )
        out[f"{v}/final_checkpoint_finite"] = bool(
            (c.get("final_checkpoint_finite") or {}).get("finite")
        )
        out[f"{v}/evidence_pack"] = bool((c.get("evidence") or {}).get("ok"))
    return out


def criteria(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """M2 acceptance (local part). Every item must hold for E-2 to pass."""
    out: dict[str, Any] = {}
    commits = [r.get("commit") or {} for r in results.values()]
    shas = {c.get("sha") for c in commits}
    out["C0_one_clean_commit"] = {
        "pass": len(shas) == 1
        and None not in shas
        and not any(c.get("dirty") for c in commits)
        and set(results) == set(ARMS),
        "shas": sorted(str(s) for s in shas),
        "arms": sorted(results),
    }
    cc = results.get("cpu_contracts") or {}
    pt = cc.get("pytest") or {}
    col = cc.get("collected") or {}
    req = col.get("required_present") or {}
    out["C1_contract_tests"] = {
        "pass": pt.get("returncode") == 0
        and pt.get("tests") == CONTRACT_TEST_COUNT
        and col.get("n") == CONTRACT_TEST_COUNT
        and set(req) == set(REQUIRED_CONTRACT_TESTS)
        and all(req.values())
        and pt.get("failures", 1) == 0
        and pt.get("errors", 1) == 0
        and pt.get("skipped", 1) == 0,
        "expected_tests": CONTRACT_TEST_COUNT,
        "collected": col,
        **pt,
    }
    sa = {}
    for arm, dev in (("stock_adapter_cpu", "cpu"), ("stock_adapter_l4", "cuda")):
        cases = (results.get(arm) or {}).get("cases") or {}
        sa[arm] = {k: _sa_ok(v, dev, k) for k, v in cases.items()}
        sa[arm]["_complete"] = set(cases) == set(OPTIMIZERS)
    out["C2_stock_equals_adapter"] = {
        "pass": all(
            v if isinstance(v, bool) else all(v.values())
            for arm in sa.values()
            for v in arm.values()
        ),
        **sa,
    }
    g = (results.get("grouping") or {}).get("cases") or {}
    out["C3_unique_grouping"] = {
        "pass": set(g) == set(GROUP_CASES) and all(_grouping_ok(c) for c in g.values()),
        "cases": {k: _grouping_ok(c) for k, c in g.items()},
    }
    rec = _recipes_ok(results.get("recipes") or {})
    out["C4_recipes_apart"] = {"pass": all(rec.values()), **rec}
    ow = (results.get("owner_w2") or {}).get("cases") or {}
    out["C5_owner_w2_equals_w1"] = {
        "pass": set(ow) == set(OWNER_CASES) and all(_owner_ok(c) for c in ow.values()),
        "cases": {k: _owner_ok(c) for k, c in ow.items()},
    }
    orr = (results.get("owner_resume_w2") or {}).get("cases") or {}
    out["C6_owner_resume_w2"] = {
        "pass": set(orr) == set(OWNER_RESUME_CASES)
        and all(_owner_resume_ok(c) for c in orr.values()),
        "cases": {k: _owner_resume_ok(c) for k, c in orr.items()},
    }
    rt = (results.get("routing_counts") or {}).get("cases") or {}
    rtv = {k: _routing_ok(c, ROUTE_CASES[k][2]) for k, c in rt.items() if k in ROUTE_CASES}
    out["C7_routing_counts"] = {
        "pass": set(rt) == set(ROUTE_CASES) and all(rtv.values()),
        "cases": rtv,
    }
    cl = (results.get("clipping") or {}).get("cases") or {}
    clv = {k: _clip_ok(c) for k, c in cl.items()}
    out["C8_clipping_rules"] = {
        "pass": set(cl) == set(CLIP_CASES) and all(all(v.values()) for v in clv.values()),
        "cases": clv,
    }
    lr = {a: _l4_resume_ok(results[a]) for a in L4_RESUME_ARMS if a in results}
    out["C9_l4_resume"] = {
        "pass": set(lr) == set(L4_RESUME_ARMS) and all(all(v.values()) for v in lr.values()),
        "arms": lr,
    }
    runs = (results.get("l4_runs") or {}).get("runs") or {}
    rv = {k: _l4_run_ok(r, k) for k, r in runs.items()}
    out["C10_l4_runs"] = {
        "pass": set(runs) == set(L4_RUNS) and all(all(v.values()) for v in rv.values()),
        "runs": rv,
    }
    er = _expert_refresh_ok(results.get("expert_refresh_cpu") or {})
    out["C11_expert_refresh_rule"] = {"pass": all(er.values()), **er}
    out["pass"] = all(v["pass"] for k, v in out.items() if k.startswith("C"))
    return out


# ---------------------------------------------------------------------------------------------
# report (not part of the criteria)
# ---------------------------------------------------------------------------------------------
def report(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rep: dict[str, Any] = {"timing": {}, "stock_adapter_bitwise": {}}
    for k, r in ((results.get("l4_runs") or {}).get("runs") or {}).items():
        t = r["throughput"]
        rep["timing"][k] = {
            # throughput: steps 21-200 (segment times of the accepted steps after the warm-up)
            "tokens_per_second": t["tokens_per_second"],
            # the conventional median over steps 21-200 (mean of the two central steps of 180)
            "median_step_seconds": r["median_step_seconds"],
            # memory: torch.cuda.max_memory_* high-water marks of the whole process (never reset, so warm-up
            # and step 1 included), as read at the last step
            "lifetime_peak_allocated_gib": t["peak_allocated_bytes"] / 2**30,
            "lifetime_peak_reserved_gib": t["peak_reserved_bytes"] / 2**30,
            "segments": r["segments_mean_seconds"],
            # True / False / None (unknown: a GPU query failed and no other job was seen)
            "gpu_contended": r["gpu"]["contended"],
            "gpu_sampling": {
                x: r["gpu"][x]
                for x in ("window", "interval_seconds", "n_samples", "n_failed_queries")
            },
        }
    # learned routing: (step, expert) pairs without a token per routed layer, and the last step that had one
    rep["idle_experts"] = {
        k: {
            "idle_expert_steps": r["expert_activity"]["idle_expert_steps"],
            "last_step_with_idle_expert": max(
                (max(v) for v in r["expert_activity"]["steps_with_idle_expert"].values()),
                default=None,
            ),
        }
        for k, r in ((results.get("l4_runs") or {}).get("runs") or {}).items()
        if r.get("expert_activity")
    }
    for arm in ("stock_adapter_cpu", "stock_adapter_l4"):
        for k, c in ((results.get(arm) or {}).get("cases") or {}).items():
            rep["stock_adapter_bitwise"][f"{arm}/{k}"] = all(
                s["adapter_vs_stock"]["bitwise"] for s in c["per_step"]
            )
    return rep


def summarize(out: Path) -> dict[str, Any]:
    results = {}
    for name in ARMS:
        f = out / name / "result.json"
        if f.is_file():
            results[name] = json.loads(f.read_text())
    crit = criteria(results)
    rep = report(results)
    summary = {"criteria": crit, "report": rep, "arms": sorted(results)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=str))
    lines = ["# E-2 summary (M2 local acceptance)", "", f"pass: **{crit['pass']}**", ""]
    for k, v in crit.items():
        if k.startswith("C"):
            lines.append(f"- {k}: {'pass' if v['pass'] else 'FAIL'}")
    lines += [
        "",
        "## L4 throughput / memory (report only)",
        "",
        "Throughput and median step time over steps 21-200. Memory: process-lifetime CUDA high-water marks",
        "(torch.cuda.max_memory_allocated / _reserved, never reset: warm-up included). Contention: nvidia-smi",
        f"sampled every {GPU_SAMPLE_SECONDS:g} s over the whole run; None = unknown (a query failed).",
        "",
        "| run | tok/s | median s/step | lifetime peak alloc GiB | lifetime peak reserved GiB | contended |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for k, t in rep["timing"].items():
        lines.append(
            f"| {k} | {t['tokens_per_second']:.0f} | {t['median_step_seconds']:.3f} | {t['lifetime_peak_allocated_gib']:.2f} | {t['lifetime_peak_reserved_gib']:.2f} | {t['gpu_contended']} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m physopt.experiments.e2_m2")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run-arm")
    a.add_argument("--arm", required=True, choices=list(ARMS))
    a.add_argument("--out", required=True)
    a.add_argument(
        "--runs-root",
        default=os.environ.get("PHYSOPT_RUNS_ROOT", "/home/yu/workspace/llm-opt-runs"),
    )
    s = sub.add_parser("summarize")
    s.add_argument("--out", required=True)
    ip = sub.add_parser("inprocess-resume")
    ip.add_argument("--config", required=True)
    ip.add_argument("--set", action="append", default=[])
    ip.add_argument("--steps", type=int, default=RESUME_STEPS)
    ip.add_argument("--split", type=int, default=RESUME_SPLIT)
    ip.add_argument("--work", required=True)
    ip.add_argument("--json", required=True)
    rs = sub.add_parser("reload-state")
    rs.add_argument("--config", required=True)
    rs.add_argument("--set", action="append", default=[])
    rs.add_argument("--ckpt", required=True)
    rs.add_argument("--work", required=True)
    rs.add_argument("--json", required=True)
    args = p.parse_args(argv)
    if args.cmd in ("inprocess-resume", "reload-state"):
        os.chdir(REPO)
        if args.cmd == "inprocess-resume":
            rep = inprocess_resume(
                args.config, list(args.set), args.steps, args.split, Path(args.work)
            )
        else:
            rep = reload_state(args.config, list(args.set), Path(args.ckpt), Path(args.work))
        Path(args.json).write_text(json.dumps(rep, indent=1, sort_keys=True, default=str))
        return 0
    out = Path(args.out).resolve()
    if args.cmd == "run-arm":
        res = run_arm(args.arm, out, Path(args.runs_root))
        print(json.dumps({"arm": args.arm, "seconds": res["seconds"]}))
        return 0
    summary = summarize(out)
    print(json.dumps({"pass": summary["criteria"]["pass"]}))
    return 0 if summary["criteria"]["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
