"""Helpers shared by the optimizer-layer tests: complete optimizer configurations, tiny-model
Runner factories, state digests and a multi-rank (gloo) launcher.

``run_ranks(fn, world, **kwargs)`` runs ``fn(env, **kwargs)`` on ``world`` CPU ranks (spawned
processes, file rendezvous) and returns the per-rank results. ``fn`` must be a module-level function
of this module returning something picklable.
"""

from __future__ import annotations

import importlib
import queue
import tempfile
import time
import traceback
from typing import Any

import torch
import torch.multiprocessing as mp

from physopt.models.dense import DenseSpec, build_dense
from physopt.optim import OptimizerPlan, build_optimizer
from physopt.runtime.checkpoint import load_checkpoint, save_checkpoint, tensor_digest
from physopt.runtime.clock import capture_rng, rng_digests
from physopt.runtime.data import SyntheticSource
from physopt.runtime.dist import DistEnv, init_dist
from physopt.runtime.runner import Runner, RunnerConfig

# A real (Llama-style, tied) decoder that is small enough for the second-order optimizers on CPU:
# 7 hidden matrices (q/k/v/o 16x16, gate/up 32x16, down 16x32), embedding, 5 norm vectors.
MICRO = DenseSpec("micro", 1, 16, 32, 1, vocab=64, head_dim=16, max_positions=64)
VOCAB = MICRO.vocab
SEQ = 16
REF_LR = 3e-3

# Complete constructor configurations (no defaults are ever filled in by physopt).
MATRIX_CONFIGS: dict[str, dict[str, Any]] = {
    "muon_eo_stock": {
        "lr": 0.02,
        "momentum": 0.95,
        "weight_decay": 0.1,
        "nesterov": True,
        "weight_decay_method": "decoupled",
        "fp32_matmul_prec": "medium",
        "coefficient_type": "polar_express",
        "num_ns_steps": 5,
        "scale_mode": "spectral",
        "extra_scale_factor": 0.2,
        "use_syrk": False,
    },
    "soap_eo_stock": {
        "lr": 0.01,
        "betas": (0.9, 0.95),
        "shampoo_beta": 0.95,
        "eps": 1e-8,
        "weight_decay": 0.1,
        "weight_decay_method": "decoupled",
        "nesterov": False,
        "correct_bias": True,
        "fp32_matmul_prec": "highest",
        "use_eigh": False,
        "qr_fp32_matmul_prec": "high",
        "power_iter_steps": 1,
        "max_update_rms": 0.0,
        "use_kl_shampoo": True,
        "correct_shampoo_beta_bias": None,
    },
    "shampoo_eo_stock": {
        "lr": 0.01,
        "momentum": 0.9,
        "shampoo_beta": 0.95,
        "eps": 1e-8,
        "weight_decay": 0.1,
        "p_root_inv": 4,
        "scale_mode": "spectral",
    },
    "kl_shampoo_eo_stock": {
        "lr": 0.01,
        "momentum": 0.9,
        "shampoo_beta": 0.95,
        "eps": 1e-8,
        "weight_decay": 0.1,
        "p_root_inv": 2,
        "scale_mode": "spectral",
    },
    "kl_soap_v3_eo_stock": {
        "lr": 0.01,
        "betas": (0.9, 0.95),
        "shampoo_beta": 0.95,
        "eps": 1e-8,
        "weight_decay": 0.1,
    },
}
ADAMW_CONFIG = {"lr": REF_LR, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.1}
# the three the task names, in the order of the reports
MAIN_MATRIX = ("muon_eo_stock", "soap_eo_stock", "shampoo_eo_stock")


def make_plan(name: str | None, **overrides: Any) -> OptimizerPlan:
    kwargs: dict[str, Any] = {
        "adamw": dict(ADAMW_CONFIG),
        "reference_lr": REF_LR,
        "matrix_name": name,
        "matrix": dict(MATRIX_CONFIGS[name]) if name else None,
        "clip_norm": 1.0,
    }
    kwargs.update(overrides)
    return OptimizerPlan(**kwargs)


def make_source(*, G=8, num_sequences=96, seed=3, empty_ids=(), min_valid_fraction=0.25):
    return SyntheticSource(
        vocab_size=VOCAB,
        sequence_length=SEQ,
        global_batch_sequences=G,
        num_sequences=num_sequences,
        seed=seed,
        empty_ids=empty_ids,
        min_valid_fraction=min_valid_fraction,
    )


def make_runner(
    env: DistEnv,
    name: str | None,
    *,
    dtype=torch.float32,
    model_seed=0,
    G=8,
    mb=2,
    plan: OptimizerPlan | None = None,
    **cfg_kwargs: Any,
) -> Runner:
    adapter = build_dense(MICRO, seed=model_seed, dtype=dtype, device=env.device)
    plan = plan or make_plan(name)
    opt = build_optimizer(adapter, plan, env)
    cfg = RunnerConfig(
        microbatch_size=mb,
        lr=REF_LR,
        target_tokens=10_000,
        nonfinite_policy=cfg_kwargs.pop("nonfinite_policy", "reject"),
        **cfg_kwargs,
    )
    return Runner(adapter, make_source(G=G), cfg, env, optimizer=opt, group_specs=opt.group_specs)


def entry_digests(prefix: str, entry: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in entry.items():
        out[f"{prefix}/{k}"] = (
            (str(v.dtype), tensor_digest(v)) if isinstance(v, torch.Tensor) else ("scalar", v)
        )
    return out


def state_digests(runner: Runner) -> dict[str, Any]:
    """Everything that must come back bit-exact: parameters, every optimizer state entry (value
    digest + dtype), counters, data cursor."""
    out: dict[str, Any] = {}
    for n, p in runner.adapter.named_parameters():
        out[f"param/{n}"] = (str(p.dtype), tensor_digest(p))
    names = runner.adapter.names()
    names_by_param = {id(p): n for n, p in runner.adapter.named_parameters()}
    sd = runner.optimizer.state_dict()
    flat = [p for g in runner.optimizer.param_groups for p in g["params"]]
    for idx in sorted(sd["state"]):
        out.update(entry_digests(f"opt/{names_by_param[id(flat[idx])]}", sd["state"][idx]))
    del names
    out["clock"] = runner.clock.as_dict()
    out["cursor"] = runner.source.state_dict()
    out["rng"] = rng_digests(capture_rng(runner.env.device))
    return out


def rel_diff(a: dict[str, Any], b: dict[str, Any]) -> tuple[float, str]:
    """Largest per-parameter relative L2 difference and the parameter that has it (values are
    tensors or numpy arrays)."""
    worst, where = 0.0, ""
    for n, xa in a.items():
        x, y = torch.as_tensor(xa).double(), torch.as_tensor(b[n]).double()
        r = float((x - y).norm() / y.norm().clamp_min(1e-300))
        if r > worst:
            worst, where = r, n
    return worst, where


# ---------------------------------------------------------------------------------------------
# multi-rank launcher (importable jobs: module + function name)
# ---------------------------------------------------------------------------------------------
def _entry(mod: str, fn_name: str, rank: int, world: int, rdzv: str, kwargs: dict, q) -> None:
    try:
        env = (
            init_dist(
                "cpu",
                environ={"RANK": str(rank), "WORLD_SIZE": str(world), "LOCAL_RANK": "0"},
                init_method=f"file://{rdzv}",
                timeout_s=240,
            )
            if world > 1
            else DistEnv()
        )
        try:
            result = getattr(importlib.import_module(mod), fn_name)(env, **kwargs)
        finally:
            env.close()
        q.put((rank, "ok", result))
    except BaseException:  # noqa: BLE001 - report to the parent instead of hanging it
        q.put((rank, "err", traceback.format_exc()))


def run_ranks(
    fn, world: int, *, spawn: bool | None = None, timeout: float = 600, **kwargs
) -> list[Any]:
    """Run ``fn(env, **kwargs)`` on ``world`` ranks; results ordered by rank. ``world == 1`` runs in
    this process unless ``spawn=True`` (a fresh process, e.g. to resume)."""
    if world == 1 and not spawn:
        return [fn(DistEnv(), **kwargs)]
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    results: dict[int, Any] = {}
    with tempfile.TemporaryDirectory() as d:
        procs = [
            ctx.Process(
                target=_entry, args=(fn.__module__, fn.__name__, r, world, f"{d}/rdzv", kwargs, q)
            )
            for r in range(world)
        ]
        for p in procs:
            p.start()
        deadline = time.time() + timeout
        try:
            while len(results) < world:
                try:
                    rank, status, payload = q.get(timeout=max(0.1, deadline - time.time()))
                except queue.Empty:
                    raise TimeoutError(
                        f"ranks {sorted(set(range(world)) - set(results))} timed out"
                    ) from None
                if status == "err":
                    raise RuntimeError(f"rank {rank} failed:\n{payload}")
                results[rank] = payload
        finally:
            for p in procs:
                p.join(timeout=20)
                if p.is_alive():
                    p.terminate()
                    p.join()
    return [results[r] for r in range(world)]


# ---------------------------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------------------------
def job_train(
    env: DistEnv,
    name: str,
    dtype_name: str,
    steps: int,
    mb: int = 2,
    matrix_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train ``steps`` steps; report parameters (numpy), digests, and the owner-private state
    this rank holds. ``matrix_overrides`` changes entries of the matrix optimizer configuration."""
    dtype = getattr(torch, dtype_name)
    plan = make_plan(name, matrix={**MATRIX_CONFIGS[name], **(matrix_overrides or {})})
    runner = make_runner(env, name, dtype=dtype, mb=mb, plan=plan)
    losses = [runner.train_step().loss for _ in range(steps)]
    held = (
        sorted(
            n
            for n, p in runner.adapter.named_parameters()
            if p in runner.optimizer.parts[0].opt.state and runner.optimizer.parts[0].opt.state[p]
        )
        if name
        else []
    )
    return {
        # numpy, not tensors: tensors would travel through torch's shared-memory handoff, which
        # fails once the child process has exited
        "params": {n: p.detach().cpu().numpy() for n, p in runner.adapter.named_parameters()},
        "digests": state_digests(runner),
        "losses": losses,
        "held_matrix_state": held,
        "owners": runner.optimizer.describe().get("owners"),
        "times": dict(runner.cost.time_s),
    }


def run_steps_save(
    env: DistEnv, name: str, root: str, first: int, extra: int = 0
) -> dict[str, Any]:
    """``first`` steps, save a checkpoint, then ``extra`` more steps (the continuous reference)."""
    runner = make_runner(env, name)
    for _ in range(first):
        runner.train_step()
    save_checkpoint(runner, f"{root}/step-{first}")
    for _ in range(extra):
        runner.train_step()
    if extra:  # the end state as a checkpoint too, for compare_states
        save_checkpoint(runner, f"{root}/end-continuous")
    return {"digests": state_digests(runner), "ids_next": runner.source.next_global_batch()}


def resume_run(
    env: DistEnv, name: str, root: str, first: int, extra: int, model_seed: int = 99
) -> dict[str, Any]:
    """New process: build a fresh runner (different init), load the checkpoint, run ``extra`` steps."""
    runner = make_runner(env, name, model_seed=model_seed)
    report = load_checkpoint(runner, f"{root}/step-{first}")
    for _ in range(extra):
        runner.train_step()
    save_checkpoint(runner, f"{root}/end-resumed")
    return {
        "digests": state_digests(runner),
        "ids_next": runner.source.next_global_batch(),
        "report_ok": report["ok"],
    }


# ---------------------------------------------------------------------------------------------
# stock EO class vs registry / composite adapter, step by step
# ---------------------------------------------------------------------------------------------
def _stock_classes():
    # imported here, directly from upstream: the "stock" side must not go through physopt.optim
    from emerging_optimizers.legacy_soap import SOAP
    from emerging_optimizers.orthogonalized_optimizers import Muon
    from emerging_optimizers.shampoo import KlShampoo, KlSoapV3, Shampoo

    return {
        "muon_eo_stock": Muon,
        "soap_eo_stock": SOAP,
        "shampoo_eo_stock": Shampoo,
        "kl_shampoo_eo_stock": KlShampoo,
        "kl_soap_v3_eo_stock": KlSoapV3,
    }


def gradient_sequence(adapter, steps: int, seed: int = 1234, scale: float = 0.05):
    """Deterministic gradients for every parameter and step (CPU generator, then cast)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(steps):
        out.append(
            [
                (torch.randn(p.shape, generator=g, dtype=torch.float64) * scale).to(p.dtype)
                for p in adapter.params
            ]
        )
    return out


def _flat_states(opt) -> dict[int, dict[str, Any]]:
    """id(param) -> state entry of a plain torch optimizer."""
    return {id(p): e for p, e in opt.state.items() if e}


def compare_entries(a: dict[str, Any], b: dict[str, Any], where: str, bad: list, acc: dict) -> None:
    if set(a) != set(b):
        bad.append(f"{where}: keys {sorted(a)} vs {sorted(b)}")
        return
    for k, x in a.items():
        y = b[k]
        if isinstance(x, torch.Tensor):
            if x.dtype != y.dtype or x.shape != y.shape:
                bad.append(
                    f"{where}/{k}: dtype/shape {x.dtype}{tuple(x.shape)} vs {y.dtype}{tuple(y.shape)}"
                )
                continue
            acc["n"] += 1
            if not torch.equal(x, y):
                d = (x.double() - y.double()).abs()
                acc["max_abs"] = max(acc["max_abs"], float(d.max()))
                acc["max_rel"] = max(
                    acc["max_rel"], float((d / y.double().abs().clamp_min(1e-30)).max())
                )
                bad.append(f"{where}/{k}: differs (max abs {float(d.max()):.3e})")
        elif x != y:
            bad.append(f"{where}/{k}: {x!r} vs {y!r}")


def stock_vs_adapter(
    name: str | None, *, device="cpu", dtype=torch.float32, steps: int = 20
) -> dict[str, Any]:
    """Two identical micro models receive the same gradients and the same LR sequence; one is
    updated by the upstream classes constructed directly, the other by the registry / composite
    path. ``name=None`` is AdamW on every parameter. Returns whether parameters and *all* optimizer
    state agree bit for bit (and the largest differences when not)."""
    from physopt.models.spec import decay_groups
    from physopt.optim import grouping

    cfg = {**MATRIX_CONFIGS[name], "lr": REF_LR} if name else None
    stock_adapter = build_dense(MICRO, seed=0, dtype=dtype, device=device)
    adapter = build_dense(MICRO, seed=0, dtype=dtype, device=device)
    grads = [[g.to(device) for g in step] for step in gradient_sequence(stock_adapter, steps)]

    # ---- stock side: upstream constructors, nothing from physopt.optim.build -------------------
    matrix, adamw = grouping.partition(stock_adapter) if name else ([], stock_adapter.names())
    stock_opts = []
    if name:
        cls = _stock_classes()[name]
        kwargs = {k: (tuple(v) if k == "betas" else v) for k, v in cfg.items()}
        stock_opts.append(cls([stock_adapter.parameter(n) for n in matrix], **kwargs))
    keep = set(adamw)
    groups = [
        {
            "params": [stock_adapter.parameter(n) for n in gs.params if n in keep],
            "weight_decay": gs.weight_decay,
        }
        for gs in decay_groups(stock_adapter, ADAMW_CONFIG["weight_decay"], "ndim_lt_2", ())
    ]
    stock_opts.append(
        torch.optim.AdamW(
            [g for g in groups if g["params"]],
            lr=REF_LR,
            betas=ADAMW_CONFIG["betas"],
            eps=ADAMW_CONFIG["eps"],
        )
    )

    # ---- adapter side -----------------------------------------------------------------------
    plan = make_plan(name, matrix=cfg)
    comp = build_optimizer(adapter, plan, DistEnv(device=torch.device(device)))

    for i in range(steps):
        lr_i = REF_LR * (1.0 - 0.9 * i / steps)
        for p, g in zip(stock_adapter.params, grads[i], strict=True):
            p.grad = g.clone()
        for p, g in zip(adapter.params, grads[i], strict=True):
            p.grad = g.clone()
        for opt in stock_opts:
            for grp in opt.param_groups:
                grp["lr"] = lr_i
            opt.step()
        comp.set_lr(lr_i)
        comp.step()

    bad: list[str] = []
    acc = {"n": 0, "max_abs": 0.0, "max_rel": 0.0}
    for (n, a), b in zip(stock_adapter.named_parameters(), adapter.params, strict=True):
        compare_entries({"param": a.detach()}, {"param": b.detach()}, n, bad, acc)
    stock_state: dict[int, dict] = {}
    for opt in stock_opts:
        stock_state.update(_flat_states(opt))
    sd = comp.state_dict()
    flat = comp.all_params()
    names = {id(p): n for n, p in adapter.named_parameters()}
    stock_by_name = {n: stock_state.get(id(p), {}) for n, p in stock_adapter.named_parameters()}
    comp_by_name = {names[id(flat[i])]: e for i, e in sd["state"].items()}
    for n, entry in stock_by_name.items():
        compare_entries(entry, comp_by_name.get(n, {}), f"state/{n}", bad, acc)
    return {
        "name": name or "adamw_torch",
        "device": str(device),
        "dtype": str(dtype),
        "steps": steps,
        "bitwise": not bad,
        "tensors_compared": acc["n"],
        "max_abs": acc["max_abs"],
        "max_rel": acc["max_rel"],
        "mismatches": bad[:8],
    }


def job_identical_grads(env: DistEnv, name: str, dtype_name: str, steps: int) -> dict[str, Any]:
    """The composite fed *the same already-reduced gradients* on every rank (no model, no
    all-reduce): isolates owner update + broadcast from every summation-order effect. The result
    must equal the single-process run bit for bit."""
    dtype = getattr(torch, dtype_name)
    adapter = build_dense(MICRO, seed=0, dtype=dtype, device=env.device)
    plan = make_plan(name, matrix={**MATRIX_CONFIGS[name], "lr": REF_LR})
    comp = build_optimizer(adapter, plan, env)
    grads = gradient_sequence(adapter, steps)
    for i in range(steps):
        for p, g in zip(adapter.params, grads[i], strict=True):
            p.grad = g.clone().to(env.device)
        comp.set_lr(REF_LR * (1.0 - 0.9 * i / steps))
        comp.step()
    held = sorted(
        n
        for n, p in adapter.named_parameters()
        if p in comp.parts[0].opt.state and comp.parts[0].opt.state[p]
    )
    cons = comp.consolidated_state_dict()  # collective: the single-process equivalent state
    consolidated = {}
    for i, entry in cons["state"].items():
        consolidated.update(entry_digests(f"state/{i}", entry))
    return {
        "params": {n: p.detach().cpu().numpy() for n, p in adapter.named_parameters()},
        "digests": {n: tensor_digest(p) for n, p in adapter.named_parameters()},
        "held": held,
        "owners": comp.describe()["owners"],
        "consolidated": consolidated,
    }


# ---------------------------------------------------------------------------------------------
# resume / rejection jobs
# ---------------------------------------------------------------------------------------------
def job_resume_rejected(
    env: DistEnv, name: str, root: str, first: int, owner_rule: str = "round_robin"
) -> dict[str, Any]:
    """Load the checkpoint into a runner whose owner table (rule) differs; report the outcome and
    the ``resume_verification`` event this rank emitted (if it got that far)."""
    from physopt.runtime.checkpoint import CheckpointMismatchError

    plan = make_plan(name, owner_rule=owner_rule)
    runner = make_runner(env, name, plan=plan)
    events: list[tuple[str, dict]] = []
    runner.event_sink = lambda n, payload: events.append((n, payload))
    verification = None
    try:
        load_checkpoint(runner, f"{root}/step-{first}")
        rejected, message = False, ""
    except CheckpointMismatchError as exc:
        rejected, message = True, str(exc)
    for n, payload in events:
        if n == "resume_verification":
            verification = {"ok": payload["ok"], "mismatches": payload["mismatches"]}
    return {"rejected": rejected, "message": message, "verification": verification}


def job_comm_wait(env: DistEnv, name: str, delay: float) -> dict[str, Any]:
    """Rank 1's update is slow (``delay`` seconds): rank 0 pays for it while it waits for the
    outcome and the broadcasts, and that wait must be booked as communication."""
    adapter = build_dense(MICRO, seed=0, device=env.device)
    comp = build_optimizer(adapter, make_plan(name), env)
    grads = gradient_sequence(adapter, 1)[0]
    for p, g in zip(adapter.params, grads, strict=True):
        p.grad = g.clone()
    if env.rank == 1:
        real = comp.parts[0].opt.step

        def slow(closure=None):
            time.sleep(delay)
            return real(closure)

        comp.parts[0].opt.step = slow  # type: ignore[method-assign]
    comp.set_lr(1e-3)
    comp.step()
    return {
        "communication": comp.last_step["communication"],
        "total": comp.last_step["total"],
        "popped": comp.pop_comm_seconds(),
    }


def job_nonfinite(env: DistEnv, name: str) -> dict[str, Any]:
    """One rank sees a NaN gradient at the third step: every rank rejects it, and neither the
    matrix optimizer nor AdamW commits anything."""
    runner = make_runner(env, name, nonfinite_policy="reject")
    calls = {"n": 0}

    def hook(r, ctx):
        calls["n"] += 1
        if calls["n"] == 3 and env.rank == env.world_size - 1:
            r.adapter.params[1].grad.view(-1)[0] = float("nan")  # only this rank is poisoned

    runner.add_post_backward_hook(hook)
    steps = []
    for _ in range(5):
        before = state_digests(runner)
        res = runner.train_step()
        after = state_digests(runner)
        changed = sorted(
            k
            for k in set(before) | set(after)
            if k not in ("clock", "rng", "cursor") and before.get(k) != after.get(k)
        )
        steps.append(
            {
                "accepted": res.accepted,
                "reason": res.reason,
                "changed_keys": changed,
                "rejected_steps": runner.clock.rejected_steps,
                "successful_steps": runner.clock.successful_steps,
                "param_version": runner.clock.param_version,
            }
        )
    return {"steps": steps, "digests": state_digests(runner)}


def job_direct_nonfinite(env: DistEnv, name: str) -> dict[str, Any]:
    """``optimizer.step()`` called directly with a NaN gradient on ONE rank: all ranks raise
    before anything is written (no state created, no parameter moved, no collective left open)."""
    from physopt.optim import NonFiniteUpdateError

    adapter = build_dense(MICRO, seed=0, device=env.device)
    comp = build_optimizer(adapter, make_plan(name), env)
    grads = gradient_sequence(adapter, 1)[0]
    for p, g in zip(adapter.params, grads, strict=True):
        p.grad = g.clone()
    if env.rank == env.world_size - 1:
        adapter.params[3].grad.view(-1)[0] = float("nan")
    before = {n: tensor_digest(p) for n, p in adapter.named_parameters()}
    comp.set_lr(1e-3)
    raised = False
    try:
        comp.step()
    except NonFiniteUpdateError:
        raised = True
    after = {n: tensor_digest(p) for n, p in adapter.named_parameters()}
    # the collective path is intact afterwards
    total = env.sum_int(env.rank + 1)
    return {
        "raised": raised,
        "params_unchanged": before == after,
        "n_states": len(comp.state_dict()["state"]),
        "total": total,
    }


def job_decisions(env: DistEnv) -> dict[str, Any]:
    """RefreshGate (rank-0-only RNG) and a failing decision procedure; every rank must see the same
    values, run the same collectives in the same order, and stay in sync afterwards."""
    import torch.distributed as dist

    from physopt.optim import RefreshGate, decide_int_on_rank0
    from physopt.runtime.dist import RankZeroError

    calls: list[tuple[str, tuple[int, ...]]] = []
    real_broadcast, real_all_reduce = dist.broadcast, dist.all_reduce

    def spy_broadcast(t, *a, **k):
        calls.append(("broadcast", tuple(t.shape)))
        return real_broadcast(t, *a, **k)

    def spy_all_reduce(t, *a, **k):
        calls.append(("all_reduce", tuple(t.shape)))
        return real_all_reduce(t, *a, **k)

    dist.broadcast, dist.all_reduce = spy_broadcast, spy_all_reduce
    try:
        gate = RefreshGate(
            env, probability=0.5, seed=env.rank + 17
        )  # rank-dependent seeds on purpose
        refreshes = []
        for step in range(12):
            if gate.should_refresh(step):  # a refresh = one collective, only when decided
                t = torch.ones(3, device=env.device)
                env.all_reduce(t)
                refreshes.append(step)
        try:
            decide_int_on_rank0(env, lambda: 1 // 0)
            failure = None
        except RankZeroError as exc:
            failure = str(exc)
        total = env.sum_int(env.rank + 1)  # still in sync after the failed decision
    finally:
        dist.broadcast, dist.all_reduce = real_broadcast, real_all_reduce
    return {
        "decisions": gate.decisions,
        "refreshes": refreshes,
        "calls": calls,
        "failure": failure,
        "total": total,
    }


def job_driver(env: DistEnv, config: str, root: str, backend: str) -> dict[str, Any]:
    """The experiment driver end to end on ``env`` ranks: 3 steps, checkpoint, then resume to the
    end of the protocol in the same call (fresh Runner, different initial weights)."""
    import json
    from pathlib import Path

    from physopt.configs import __file__ as cfg_init
    from physopt.experiments.driver import run_training
    from physopt.experiments.ledger import RunLedger
    from physopt.experiments.runspec import load_runspec

    spec = load_runspec(
        Path(cfg_init).parent / config,
        [f"runtime.backend={backend}", "resources.max_gpus=1"],
    )
    ledger = RunLedger(Path(root) / "ledger.jsonl")
    first = run_training(spec, env, root=root, ledger=ledger, stop_after_steps=3)
    second = run_training(
        spec, env, root=root, ledger=ledger, resume=first.checkpoint, init_seed_offset=1
    )
    # rank 0 alone writes the run's files at the end of run_training and the other ranks return without
    # waiting for it: wait here before any rank reads them (on NFS rank 1 otherwise reads before the write)
    env.barrier()
    manifest = json.loads((second.run_dir / "manifest.json").read_text())
    cost = json.loads((second.run_dir / "cost.json").read_text())
    return {
        "first": first.exit_reason,
        "second": second.exit_reason,
        "ok": first.ok and second.ok,
        "steps": second.clock["successful_steps"],
        "optimizer": manifest["optimizer"],
        "time_s": cost["time_s"],
    }


class NestedStateSGD(torch.optim.Optimizer):
    """SGD whose state holds a list of tensors, a nested dict, a tuple, a string, None and, added
    after those containers, a plain tensor."""

    def __init__(self, params, lr):
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["history"] = [torch.zeros_like(p), torch.zeros_like(p)]
                    st["nested"] = {"a": torch.zeros(3, dtype=torch.float64), 2: {"deep": [1, 2.5]}}
                    st["pair"] = (torch.zeros(2), "tag", None)
                    st["count"] = 0
                    st["buf"] = torch.zeros_like(p)  # a plain tensor AFTER the containers
                st["history"][0].add_(p.grad)
                st["history"][1].lerp_(p.grad, 0.1)
                st["nested"]["a"] += float(p.grad.abs().mean())
                st["nested"][2]["deep"].append(len(st["nested"][2]["deep"]))
                st["pair"] = (st["pair"][0] + 1, st["pair"][1], None)
                st["count"] += 1
                st["buf"].mul_(0.9).add_(p.grad)
                p.add_(st["history"][1], alpha=-g["lr"])


def job_step_failure(env: DistEnv, name: str) -> dict[str, Any]:
    """The owner-side update raises on ONE rank. Every rank must leave ``step()`` with an error
    (no rank may wait in the broadcast), the stashed gradients must be back, and the next
    collective must work."""
    from physopt.optim import OptimizerStepError

    adapter = build_dense(MICRO, seed=0, device=env.device)
    comp = build_optimizer(adapter, make_plan(name), env)
    grads = gradient_sequence(adapter, 1)[0]
    for p, g in zip(adapter.params, grads, strict=True):
        p.grad = g.clone()
    if env.rank == env.world_size - 1:

        def boom(closure=None):
            raise RuntimeError("injected update failure")

        comp.parts[0].opt.step = boom  # type: ignore[method-assign]
    comp.set_lr(1e-3)
    t0 = time.time()
    raised = False
    try:
        comp.step()
    except OptimizerStepError as exc:
        raised = True
        chained = type(exc.__cause__).__name__
    elapsed = time.time() - t0
    grads_back = all(p.grad is not None for p in adapter.params)
    total = env.sum_int(env.rank + 1)
    return {
        "raised": raised,
        "chained": chained if raised else None,
        "elapsed": elapsed,
        "grads_back": grads_back,
        "total": total,
    }
