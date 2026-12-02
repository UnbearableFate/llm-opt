"""``ScheduledShampoo``: Shampoo whose stored preconditioner is replaced only at scheduled events
(registered as ``shampoo_refresh``; H02-P1, docs/start/H02_preconditioner_resonance.md section 2).

Math after Emerging-Optimizers v0.5.0 ``Shampoo`` (Apache-2.0, NVIDIA): EMA momentum ``m``,
Kronecker factors ``L``, ``R`` updated every step with the bias-corrected ``shampoo_beta``
(``eps * I`` is added once before the first update), Tikhonov root inverse from eigenpairs,
spectral update scale from the current factor traces, decoupled weight decay. What differs:

* **Blocks.** Rows and columns of every matrix are split into chunks of at most ``block_size``
  (1376 -> 1024 + 352); every block has its own ``L``, ``R`` and preconditioner. With
  ``block_size`` >= both dimensions a matrix is one block.
* **Events.** The root inverses ``P_L = Q f(lam) Q^T`` and ``P_R`` are recomputed (eigh of the
  *current* factors, which already contain the current gradient) only at the steps of the
  schedule (:mod:`.schedules`); between events the stored ones are used unchanged.
  ``every`` (an event every step) is the stock algorithm.
* **S (blend).** After an event the direction is ``(1 - a) P_old m + a P_new m`` with
  ``a = min(1, j/q)`` (``j = 1`` on the event step); the old preconditioner is kept only while
  blending (bytes counted).
* **Repair.** ``qr_full`` (arXiv 2607.20548 Alg. 2 style) replaces eigh by one warm-started power /
  QR step per non-event step (``Q <- QR(L Q).Q``, ``lam <- diag(Q^T L Q)``, columns sorted
  descending as EO's ``orthogonal_iteration`` does); ``qr_basis`` updates the basis the same way
  but keeps ``lam`` of the last event (paired by rank: the k-th largest held value goes with the
  k-th largest current estimate). Both rebuild ``P`` every step.

Order of one step (per parameter, schedule-relative step ``t``)
---------------------------------------------------------------
1. ``g`` in FP32; ``m <- lerp(m, g, 1 - momentum)`` on the whole matrix.
2. per block: ``L <- lerp(L, g g^T, 1 - b)``, ``R <- lerp(R, g^T g, 1 - b)``, ``b`` bias-corrected
   (every step in every arm).
3. refresh at an event, repair on other steps if requested (all blocks and layers together;
   same-shaped blocks go through one batched call on CUDA).
4. ``d = P_L m P_R`` per block (blend for S).
5. ``d`` times the EO scale factor of the block's *current* ``L``, ``R``; decoupled weight decay;
   ``p <- p - lr d``.

Everything runs in FP32 with TF32 off (matmul precision ``highest``; the previous setting is
restored). A failed eigh / QR or a non-finite value raises :class:`RefreshError` before any
parameter of the step is written.

Configuration lives in the parameter group (``momentum``, ``shampoo_beta``, ``lr``,
``weight_decay`` as in EO, plus ``arm, K, delta, window, q, schedule_seed, repair``), never only
in the constructor: the checkpoint stores the groups and the state, so a checkpoint resumes with
the schedule and ``momentum`` it was *saved* with, which is how a fork resumes as the fork.
:meth:`ScheduledShampoo.install_arm` changes them at a fork.
"""

from __future__ import annotations

import contextlib
import inspect
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from physopt.methods.h02_refresh.schedules import (
    EventSchedule,
    ScheduleError,
    ScheduleSpec,
)
from physopt.optim import eo_adapter

REPAIRS = ("none", "qr_full", "qr_basis")
SCALE_MODES = ("shape_scaling", "spectral", "unit_rms_norm", None)

# group keys that describe the schedule and the repair (installed per fork)
ARM_KEYS = ("arm", "K", "delta", "window", "q", "schedule_seed", "repair")

# state keys holding per-block lists of tensors (in this order)
BLOCK_LISTS = ("L", "R", "QL", "QR", "lamL", "lamR", "PL", "PR")
OLD_LISTS = ("PL_old", "PR_old")

# eigh of a batch of matrices up to this size goes through cusolver's batched Jacobi solver, whose
# result differs from the single-matrix solver: only larger matrices are batched
_BATCH_MIN_N = 33


class RefreshError(RuntimeError):
    """An eigh or QR failed, or a refresh produced a non-finite value. Raised before any parameter
    of the step was written; ``step`` / ``stage`` / ``param`` say where. ``m``, ``L`` and ``R`` of
    that step were already updated in place (the step counters were not advanced): the optimizer
    state after a ``RefreshError`` is mid-step and must not be resumed from."""

    def __init__(self, message: str, *, step: int | None, stage: str, param: str | None = None):
        super().__init__(message)
        self.step = step
        self.stage = stage
        self.param = param


# ---------------------------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------------------------
def config_keys() -> tuple[str, ...]:
    """Every constructor argument that is configuration, in signature order (all are required)."""
    sig = inspect.signature(ScheduledShampoo.__init__)
    return tuple(p for p in sig.parameters if p not in ("self", "params"))


def check_config(config: Mapping[str, Any]) -> list[str]:
    """Problems with a ``shampoo_refresh`` configuration (empty = acceptable): unknown and missing
    keys, then the values themselves."""
    keys = config_keys()
    problems = []
    unknown = sorted(set(config) - set(keys))
    if unknown:
        problems.append(
            f"shampoo_refresh: unknown constructor argument(s) {unknown} (the class reads: "
            f"{list(keys)}); an argument it does not read would be ignored"
        )
    missing = [k for k in keys if k not in config]
    if missing:
        problems.append(
            f"shampoo_refresh: missing constructor argument(s) {missing}: every hyper-parameter "
            "must be given explicitly, there are no silent defaults"
        )
    if problems:
        return problems
    try:
        _validate(**{k: config[k] for k in keys})
    except (ValueError, TypeError) as exc:  # ScheduleError is a ValueError
        problems.append(f"shampoo_refresh: {exc}")
    return problems


def normalise_config(config: Mapping[str, Any]) -> dict[str, Any]:
    problems = check_config(config)
    if problems:
        from physopt.optim.registry import OptimizerConfigError

        raise OptimizerConfigError("; ".join(problems))
    return {k: config[k] for k in config_keys()}


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _validate(
    *,
    lr,
    momentum,
    shampoo_beta,
    eps,
    weight_decay,
    p_root_inv,
    scale_mode,
    block_size,
    arm,
    K,
    delta,
    window,
    q,
    schedule_seed,
    repair,
) -> ScheduleSpec:
    for name, v in (("lr", lr), ("weight_decay", weight_decay), ("eps", eps)):
        if not _is_number(v) or v < 0:
            raise ValueError(f"{name} must be a number >= 0, got {v!r}")
    if not _is_number(eps) or eps <= 0:
        raise ValueError(f"eps must be > 0, got {eps!r}")
    for name, v in (("momentum", momentum), ("shampoo_beta", shampoo_beta)):
        if not _is_number(v) or not 0.0 <= v < 1.0:
            raise ValueError(f"{name} must be in [0, 1), got {v!r}")
    if not _is_number(p_root_inv) or p_root_inv <= 0 or round(p_root_inv) != p_root_inv:
        raise ValueError(f"p_root_inv must be a positive integer, got {p_root_inv!r}")
    if scale_mode not in SCALE_MODES:
        raise ValueError(f"scale_mode must be one of {list(SCALE_MODES)}, got {scale_mode!r}")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ValueError(f"block_size must be a positive integer, got {block_size!r}")
    if repair not in REPAIRS:
        raise ValueError(f"repair must be one of {list(REPAIRS)}, got {repair!r}")
    spec = ScheduleSpec(arm, K, delta, window, q, schedule_seed)  # raises ScheduleError
    if arm == "S" and repair != "none":
        raise ScheduleError("arm S (blend) does not combine with a repair mode")
    return spec


# ---------------------------------------------------------------------------------------------
# math pieces
# ---------------------------------------------------------------------------------------------
def root_inverse_from_eigens(
    eigvals: torch.Tensor, eigvecs: torch.Tensor, p_root_inv: float, eps: float
) -> torch.Tensor:
    """``Q f(lam) Q^T`` with EO's Tikhonov rule, ``f = lam^(1/p) / (lam^(2/p) + eps^(2/p))``.

    Same arithmetic as ``emerging_optimizers.shampoo.shampoo._get_root_inverse_from_eigens``
    (v0.5.0, Apache-2.0, NVIDIA; that function is private, so it is restated here). Works on a
    single matrix (``[n]``, ``[n, n]``) and on a batch (``[B, n]``, ``[B, n, n]``).
    """
    eigvals = eigvals.clamp_min(0)  # eigh can return tiny negative values for numerical zeros
    exp = 1.0 / p_root_inv
    inv_root_scale = eigvals**exp / (eigvals ** (2 * exp) + eps ** (2 * exp))
    return (eigvecs * inv_root_scale.unsqueeze(-2)) @ eigvecs.mT


def _flip(x: torch.Tensor) -> torch.Tensor:
    return torch.flip(x, [-1])


def eigh_descending(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """``torch.linalg.eigh`` with EO's FP64 fallback (``eigh_with_fallback``), eigenvalues in
    descending order. Returns ``(eigenvalues, eigenvectors, fell_back)``."""
    fell_back = False
    try:
        lam, vec = torch.linalg.eigh(x)
    except (torch.linalg.LinAlgError, RuntimeError):
        fell_back = True
        lam, vec = torch.linalg.eigh(x.to(torch.float64))
    return _flip(lam.to(x.dtype)), _flip(vec.to(x.dtype)), fell_back


def conjugate_diag(a: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """``diag(P^T A P)`` as EO's ``conjugate(..., diag=True)``."""
    pta = p.mT @ a
    return (pta * p.mT).sum(dim=-1)


@contextlib.contextmanager
def matmul_highest() -> Iterator[None]:
    """FP32 matmul precision ``highest`` (TF32 off) for the duration, previous value restored."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


_EMA_UPDATE: Callable[..., None] | None = None


def ema_update(exp_avg: torch.Tensor, grad: torch.Tensor, momentum: float) -> None:
    """``exp_avg <- lerp(exp_avg, grad, 1 - momentum)`` as EO's ``Shampoo._scalar_update`` computes it:
    through ``torch.compile`` (Inductor). On CPU the compiled ``lerp`` differs from the eager one in
    the last bit, so this is what makes the ``every`` arm bitwise equal to ``shampoo_eo_stock``; on
    CUDA the two agree on the L4 (checked). ``ScheduledShampoo.compile_momentum = False`` uses the
    eager ``lerp_`` instead."""
    global _EMA_UPDATE
    if _EMA_UPDATE is None:

        def impl(exp_avg: torch.Tensor, grad: torch.Tensor, *, momentum: float) -> torch.Tensor:
            exp_avg.lerp_(grad, 1 - momentum)
            return exp_avg

        _EMA_UPDATE = torch.compile(impl)
    _EMA_UPDATE(exp_avg, grad, momentum=momentum)


# ---------------------------------------------------------------------------------------------
# blocks
# ---------------------------------------------------------------------------------------------
def chunks(n: int, block_size: int) -> list[tuple[int, int]]:
    """Chunks of at most ``block_size`` covering ``range(n)`` (1376, 1024 -> [0:1024], [1024:1376])."""
    return [(i, min(i + block_size, n)) for i in range(0, n, block_size)]


def block_grid(shape: Sequence[int], block_size: int) -> list[tuple[int, int, int, int]]:
    """``(r0, r1, c0, c1)`` of every block, row-major."""
    m, n = shape
    return [
        (r0, r1, c0, c1) for r0, r1 in chunks(m, block_size) for c0, c1 in chunks(n, block_size)
    ]


def _view(t: torch.Tensor, blk: tuple[int, int, int, int]) -> torch.Tensor:
    r0, r1, c0, c1 = blk
    if r0 == 0 and c0 == 0 and r1 == t.shape[0] and c1 == t.shape[1]:
        return t  # the whole matrix: the very same tensor the stock class uses
    return t[r0:r1, c0:c1]


# ---------------------------------------------------------------------------------------------
# timing and counters
# ---------------------------------------------------------------------------------------------
class SectionTimer:
    """Seconds spent in named sections of the step. CUDA events (no synchronisation until
    :meth:`finish`) on GPU, ``perf_counter`` on CPU. Disabled: every call is a no-op."""

    def __init__(self) -> None:
        self.enabled = False
        self._events: list[tuple[str, Any, Any]] = []
        self._cpu: dict[str, float] = {}
        self.device_type = "cpu"

    @contextlib.contextmanager
    def section(self, name: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        if self.device_type == "cuda":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            try:
                yield
            finally:
                end.record()
                self._events.append((name, start, end))
        else:
            t0 = time.perf_counter()
            try:
                yield
            finally:
                self._cpu[name] = self._cpu.get(name, 0.0) + time.perf_counter() - t0

    def finish(self) -> dict[str, float]:
        """Synchronise once (timing on, CUDA) and return seconds per section; resets."""
        out = dict(self._cpu)
        if self._events:
            torch.cuda.synchronize()
            for name, s, e in self._events:
                out[name] = out.get(name, 0.0) + s.elapsed_time(e) / 1000.0
        self._events, self._cpu = [], {}
        return out


@dataclass
class Counters:
    """Cumulative cost counters of this optimizer instance (not part of the saved state)."""

    steps: int = 0
    event_steps: int = 0  # steps on which the preconditioner was refreshed (counted once per step)
    repair_steps: int = 0
    eigh_matrices: int = 0  # matrices decomposed (L and R of every block count one each)
    qr_matrices: int = 0
    eigh_fallbacks: int = 0  # FP64 fallbacks of eigh (EO behaviour)
    factor_seconds: float = 0.0
    eigh_seconds: float = 0.0  # refresh at events: eigh and the root-inverse rebuild
    qr_seconds: float = 0.0  # repair steps: QR, eigenvalue estimate and the root-inverse rebuild
    apply_seconds: float = 0.0
    old_p_bytes: int = 0  # bytes of the old preconditioners held for blending right now
    old_p_bytes_peak: int = 0

    def as_dict(self) -> dict[str, float | int]:
        return dict(vars(self))


@dataclass
class _Work:
    """One parameter's step."""

    group: dict[str, Any]
    cfg: _ArmConfig
    p: torch.nn.Parameter
    st: dict[str, Any]
    grad: torch.Tensor
    blocks: list[tuple[int, int, int, int]]
    t: int = 0
    event: bool = False
    # new eigenpairs / preconditioners of an event or repair, not yet stored: lamL, lamR, QL, QR, PL, PR
    pending: dict[str, list[Any]] | None = None
    j: int = 0  # blend step of S (0 = not blending); alpha = min(1, j / q)
    old: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None  # (PL, PR) being blended out


@dataclass(frozen=True)
class _ArmConfig:
    spec: ScheduleSpec
    schedule: EventSchedule
    repair: str


@dataclass
class DiagConfig:
    """What the optimizer records per step (all off by default: the cheap counters always run)."""

    timing: bool = False  # section times (CUDA events; one synchronisation at the end of the step)
    update_rms: bool = False  # RMS of the applied update (before lr) per role group
    r_t: bool = True  # R_t at events (two extra block products per block at an event)
    every: int = 1  # emit a report every n-th step (events are always reported)


class ScheduledShampoo(torch.optim.Optimizer):
    """Shampoo with block-wise factors and an event schedule for its stored preconditioner.

    Args (all required; the registry rejects a configuration that omits or adds one):
        params: 2-D FP32 / FP64 parameters or parameter groups.
        lr, momentum, shampoo_beta, eps, weight_decay, p_root_inv, scale_mode: as EO ``Shampoo``
            (``momentum`` is the EMA coefficient beta1; ``scale_mode`` ``None`` disables the scale).
        block_size: maximum edge of a block.
        arm, K, delta, window, q, schedule_seed: the event schedule (:class:`ScheduleSpec`);
            ``delta`` ``None`` means ``K/4``.
        repair: ``none`` | ``qr_full`` | ``qr_basis``.
    """

    # one batched call per set of same-shaped blocks on CUDA (False: one call per block; tests and
    # the timing report switch it). Mathematically the same; the rounding of a batched call may differ.
    batched_linalg: bool = True
    # the momentum EMA through torch.compile as EO does (bitwise equal to the stock class on CPU)
    compile_momentum: bool = True

    def __init__(
        self,
        params,
        lr: float,
        momentum: float,
        shampoo_beta: float,
        eps: float,
        weight_decay: float,
        p_root_inv: float,
        scale_mode: str | None,
        block_size: int,
        arm: str,
        K: int,
        delta: float | None,
        window: int,
        q: int,
        schedule_seed: int,
        repair: str,
    ) -> None:
        _validate(
            lr=lr,
            momentum=momentum,
            shampoo_beta=shampoo_beta,
            eps=eps,
            weight_decay=weight_decay,
            p_root_inv=p_root_inv,
            scale_mode=scale_mode,
            block_size=block_size,
            arm=arm,
            K=K,
            delta=delta,
            window=window,
            q=q,
            schedule_seed=schedule_seed,
            repair=repair,
        )
        self.eps = eps
        self.p_root_inv = p_root_inv
        self.scale_mode = scale_mode
        self.block_size = block_size
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "shampoo_beta": shampoo_beta,
            "weight_decay": weight_decay,
            "arm": arm,
            "K": K,
            "delta": delta,
            "window": window,
            "q": q,
            "schedule_seed": schedule_seed,
            "repair": repair,
        }
        super().__init__(params, defaults)
        self.diag = DiagConfig()
        self.counters = Counters()
        self._timer = SectionTimer()
        self._arm_cache: dict[tuple, _ArmConfig] = {}
        self._names: dict[int, tuple[str, str]] = {}  # id(param) -> (name, role)
        self._report: dict[str, Any] | None = None
        self.last_step: dict[str, Any] = {}

    # ---- diagnostics wiring ------------------------------------------------------------------
    def attach_names(self, names: Mapping[int, tuple[str, str]]) -> None:
        """``{id(parameter): (logical name, role)}`` for the diagnostics (the build step calls it)."""
        self._names = dict(names)

    def configure_diagnostics(self, **kwargs: Any) -> DiagConfig:
        """Set fields of :class:`DiagConfig` (``timing``, ``update_rms``, ``r_t``, ``every``)."""
        for k, v in kwargs.items():
            if not hasattr(self.diag, k):
                raise TypeError(f"unknown diagnostics option {k!r}")
            setattr(self.diag, k, v)
        return self.diag

    def pop_report(self) -> dict[str, Any] | None:
        """The report of the last step (None if there is none or it was not due); read once."""
        out, self._report = self._report, None
        return out

    def cost_counters(self) -> dict[str, float | int]:
        return self.counters.as_dict()

    # ---- arm configuration -------------------------------------------------------------------
    def _arm_config(self, group: Mapping[str, Any]) -> _ArmConfig:
        key = tuple(group[k] for k in ARM_KEYS)
        cfg = self._arm_cache.get(key)
        if cfg is None:
            arm, K, delta, window, q, seed, repair = key
            spec = ScheduleSpec(arm, K, delta, window, q, seed)
            if repair not in REPAIRS:
                raise ValueError(f"repair must be one of {list(REPAIRS)}, got {repair!r}")
            if arm == "S" and repair != "none":
                raise ScheduleError("arm S (blend) does not combine with a repair mode")
            cfg = _ArmConfig(spec, EventSchedule(spec), repair)
            self._arm_cache[key] = cfg
        return cfg

    def arm_config(self) -> dict[str, Any]:
        """The effective schedule / repair / momentum of the (first) group, as a plain dict."""
        g = self.param_groups[0]
        return {k: g[k] for k in (*ARM_KEYS, "momentum")}

    def install_arm(
        self,
        *,
        arm: str,
        K: int,
        delta: float | None,
        window: int,
        q: int,
        schedule_seed: int,
        repair: str,
        momentum: float | None = None,
    ) -> dict[str, Any]:
        """Install a new schedule at the next step (a fork): every parameter's schedule position
        is reset so that the next step is the schedule's step 0, an event. ``momentum`` (beta1)
        is set for every group when given. The momentum buffer, the factors (and the step counter
        that bias-corrects them) are kept. Returns the effective configuration."""
        if repair not in REPAIRS:
            raise ValueError(f"repair must be one of {list(REPAIRS)}, got {repair!r}")
        ScheduleSpec(arm, K, delta, window, q, schedule_seed)  # validates the schedule
        if arm == "S" and repair != "none":
            raise ScheduleError("arm S (blend) does not combine with a repair mode")
        if momentum is not None and not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum!r}")
        for g in self.param_groups:
            g.update(
                arm=arm,
                K=K,
                delta=delta,
                window=window,
                q=q,
                schedule_seed=schedule_seed,
                repair=repair,
            )
            if momentum is not None:
                g["momentum"] = momentum
            for p in g["params"]:
                st = self.state.get(p)
                if st:
                    st.update(sched_step=0, last_event=-1, n_events=0, blend_j=0)
                    for k in OLD_LISTS:
                        st[k] = []
        self._recount_old_bytes()
        return self.arm_config()

    # ---- state -------------------------------------------------------------------------------
    def _init_state(self, p: torch.nn.Parameter, st: dict[str, Any]) -> None:
        if p.dim() != 2:
            raise TypeError(f"{type(self).__name__} is only supported for 2D tensors")
        st["step"] = 0
        st["sched_step"] = 0
        st["last_event"] = -1
        st["n_events"] = 0
        st["blend_j"] = 0
        st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
        blocks = block_grid(p.shape, self.block_size)
        st["L"] = [torch.zeros(r1 - r0, r1 - r0, device=p.device) for r0, r1, _, _ in blocks]
        st["R"] = [torch.zeros(c1 - c0, c1 - c0, device=p.device) for _, _, c0, c1 in blocks]
        for k in ("QL", "QR", "lamL", "lamR", "PL", "PR", *OLD_LISTS):
            st[k] = []

    def state_bytes(self) -> int:
        """Bytes of every tensor in the optimizer state (not counting shared storage twice)."""
        seen: set[tuple[str, int]] = set()
        total = 0

        def add(v: Any) -> None:
            nonlocal total
            if isinstance(v, torch.Tensor):
                key = (str(v.device), v.untyped_storage().data_ptr())
                if key not in seen:
                    seen.add(key)
                    total += v.untyped_storage().nbytes()
            elif isinstance(v, (list, tuple)):
                for x in v:
                    add(x)

        for st in self.state.values():
            for v in st.values():
                add(v)
        return total

    def _recount_old_bytes(self) -> None:
        n = 0
        for st in self.state.values():
            for k in OLD_LISTS:
                n += sum(t.numel() * t.element_size() for t in st.get(k, []))
        self.counters.old_p_bytes = n
        self.counters.old_p_bytes_peak = max(self.counters.old_p_bytes_peak, n)

    # ---- the step ----------------------------------------------------------------------------
    @torch.no_grad()  # type: ignore[misc]
    def step(self, closure: Callable[[], float] | None = None) -> None:
        if closure is not None:
            raise ValueError("closure is not supported")
        with matmul_highest():
            self._step()

    def _name(self, p: torch.nn.Parameter) -> str:
        return self._names.get(id(p), (f"param{id(p) % 100000}", "unknown"))[0]

    def _role(self, p: torch.nn.Parameter) -> str:
        return self._names.get(id(p), ("", "unknown"))[1]

    def _step(self) -> None:
        works: list[_Work] = []
        for group in self.param_groups:
            cfg = self._arm_config(group)
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if len(st) == 0:
                    self._init_state(p, st)
                works.append(
                    _Work(
                        group,
                        cfg,
                        p,
                        st,
                        p.grad.to(torch.float32),
                        block_grid(p.shape, self.block_size),
                    )
                )
        if not works:
            return
        timer = self._timer
        timer.enabled = self.diag.timing
        timer.device_type = works[0].p.device.type

        # (1) momentum and (2) the factors, every step in every arm
        with timer.section("factor"):
            for w in works:
                self._momentum_and_factors(w)

        # (3) refresh at events, repair elsewhere: new eigenpairs / preconditioners, not yet stored
        for w in works:
            w.t = w.st["sched_step"]
            w.event = w.cfg.schedule.is_event(w.t)
        event_works = [w for w in works if w.event]
        repair_works = [w for w in works if not w.event and w.cfg.repair != "none"]
        if event_works:
            with timer.section("eigh"):
                self._refresh(event_works)
        if repair_works:
            with timer.section("qr"):
                self._repair(repair_works)

        # (4)+(5) directions, scale, weight decay, update; then commit the schedule bookkeeping
        step_info: dict[str, Any] = {}
        with timer.section("apply"):
            step_info = self._apply(works)
        self._commit(works, step_info)

    # -- phase 1 --
    def _momentum_and_factors(self, w: _Work) -> None:
        st, grad = w.st, w.grad
        # EO: exp_avg.lerp_(grad, 1 - momentum) on the whole matrix (compiled there, see ema_update)
        if self.compile_momentum:
            ema_update(st["exp_avg"], grad, w.group["momentum"])
        else:
            st["exp_avg"].lerp_(grad, 1 - w.group["momentum"])
        beta = w.group["shampoo_beta"]
        beta = 1 - (1 - beta) / (1 - beta ** (st["step"] + 1))  # bias correction as EO
        first = st["step"] == 0
        for i, blk in enumerate(w.blocks):
            g = _view(grad, blk)
            L, R = st["L"][i], st["R"][i]
            if first:  # EO init_step: epsilon on the diagonal of the zero factors, then update
                L += self.eps * torch.eye(g.shape[-2], device=g.device)
                R += self.eps * torch.eye(g.shape[-1], device=g.device)
            L.lerp_(g @ g.T, 1 - beta)
            R.lerp_(g.T @ g, 1 - beta)

    # -- phase 2: refresh --
    @staticmethod
    def _new_pending(w: _Work) -> dict[str, list[Any]]:
        n = len(w.blocks)
        return {k: [None] * n for k in ("lamL", "lamR", "QL", "QR", "PL", "PR")}

    def _refresh(self, works: list[_Work]) -> None:
        """Eigh of every block factor of ``works`` (the current ones): new ``lam``, ``Q``, ``P``."""
        jobs = [(w, side, i) for w in works for i in range(len(w.blocks)) for side in ("L", "R")]
        eig = self._eigh_many(jobs)
        for w in works:
            w.pending = self._new_pending(w)
        for (w, side, i), (lam, vec) in zip(jobs, eig, strict=True):
            assert w.pending is not None
            w.pending["lam" + side][i], w.pending["Q" + side][i] = lam, vec
        ps = self._root_inverse_many(eig)
        for (w, side, i), pmat in zip(jobs, ps, strict=True):
            assert w.pending is not None
            w.pending["P" + side][i] = pmat
        self.counters.eigh_matrices += len(jobs)

    def _batches(self, jobs: list[tuple[_Work, str, int]]) -> list[list[int]]:
        """Indices of ``jobs`` grouped for one linear-algebra call: same-shaped blocks of at
        least ``_BATCH_MIN_N`` together on CUDA (``batched_linalg``), every other block alone."""
        groups: dict[int, list[int]] = {}
        singles: list[list[int]] = []
        for idx, (w, side, i) in enumerate(jobs):
            n = w.st[side][i].shape[-1]
            if self.batched_linalg and w.p.device.type == "cuda" and n >= _BATCH_MIN_N:
                groups.setdefault(n, []).append(idx)
            else:
                singles.append([idx])
        return [*groups.values(), *singles]

    def _fail(
        self, w: _Work, side: str, i: int, stage: str, what: str, exc: Exception | None = None
    ):
        name = self._name(w.p)
        err = RefreshError(
            f"{what} on block {i} factor {side} of {name} at schedule step {w.t}"
            + (f": {exc}" if exc is not None else ""),
            step=w.st["step"],
            stage=stage,
            param=name,
        )
        if exc is not None:
            raise err from exc
        raise err

    def _eigh_many(
        self, jobs: list[tuple[_Work, str, int]]
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """``(lam, Q)`` (descending) of the factor of every job (EO's FP64 fallback per matrix)."""
        out: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(jobs)
        for idxs in self._batches(jobs):
            mats = [jobs[i][0].st[jobs[i][1]][jobs[i][2]] for i in idxs]
            if len(idxs) > 1:
                try:
                    lam, vec = torch.linalg.eigh(torch.stack(mats))
                    lam, vec = _flip(lam), _flip(vec)
                    for k, i in enumerate(idxs):
                        out[i] = (lam[k], vec[k])
                    continue
                except (torch.linalg.LinAlgError, RuntimeError):
                    pass  # one matrix of the batch failed: one by one, with the FP64 fallback
            for i, m in zip(idxs, mats, strict=True):
                w, side, bi = jobs[i]
                try:
                    lam1, vec1, fell = eigh_descending(m)
                except (torch.linalg.LinAlgError, RuntimeError) as exc:
                    self._fail(w, side, bi, "eigh", "eigh failed", exc)
                self.counters.eigh_fallbacks += int(fell)
                out[i] = (lam1, vec1)
        for i, (lam, vec) in enumerate(out):  # type: ignore[misc]
            if not (bool(torch.isfinite(lam).all()) and bool(torch.isfinite(vec).all())):
                w, side, bi = jobs[i]
                self._fail(w, side, bi, "eigh", "non-finite eigenpairs")
        return out  # type: ignore[return-value]

    def _root_inverse_many(
        self, pairs: list[tuple[torch.Tensor, torch.Tensor]]
    ) -> list[torch.Tensor]:
        """``Q f(lam) Q^T`` for every ``(lam, Q)``; same-shaped pairs in one batched product on CUDA."""
        out: list[torch.Tensor | None] = [None] * len(pairs)
        groups: dict[int, list[int]] = {}
        if self.batched_linalg and pairs and pairs[0][0].device.type == "cuda":
            for idx, (lam, _) in enumerate(pairs):
                if lam.shape[-1] >= _BATCH_MIN_N:
                    groups.setdefault(lam.shape[-1], []).append(idx)
        for idxs in groups.values():
            if len(idxs) < 2:
                continue
            res = root_inverse_from_eigens(
                torch.stack([pairs[i][0] for i in idxs]),
                torch.stack([pairs[i][1] for i in idxs]),
                self.p_root_inv,
                self.eps,
            )
            for k, i in enumerate(idxs):
                out[i] = res[k]
        for i, (lam, vec) in enumerate(pairs):
            if out[i] is None:
                out[i] = root_inverse_from_eigens(lam, vec, self.p_root_inv, self.eps)
        return out  # type: ignore[return-value]

    # -- phase 2: repair --
    def _repair(self, works: list[_Work]) -> None:
        """One warm-started power / QR step per block factor: ``Q <- QR(L Q).Q``, ``lam <- diag(Q^T L Q)``
        (sorted descending). ``qr_full`` uses the new ``lam``; ``qr_basis`` keeps the held one."""
        jobs = [(w, side, i) for w in works for i in range(len(w.blocks)) for side in ("L", "R")]
        for w, side, i in jobs:
            if not w.st["Q" + side]:
                self._fail(w, side, i, "qr", "repair has no stored eigenbasis (no event yet)")
        new: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(jobs)  # (lam_est, Q)
        for idxs in self._batches(jobs):
            L = [jobs[i][0].st[jobs[i][1]][jobs[i][2]] for i in idxs]
            Q = [jobs[i][0].st["Q" + jobs[i][1]][jobs[i][2]] for i in idxs]
            w, side, bi = jobs[idxs[0]]
            try:
                if len(idxs) == 1:  # EO's own function (power step, QR, estimate, sort)
                    lam1, q1 = eo_adapter.orthogonal_iteration(L[0], Q[0], 1)
                    res = [(lam1, q1)]
                else:
                    stack_l = torch.stack(L)
                    z = torch.linalg.qr(stack_l @ torch.stack(Q)).Q
                    est = conjugate_diag(stack_l, z)
                    order = torch.argsort(est, dim=-1, descending=True)
                    est = torch.gather(est, -1, order)
                    z = torch.gather(z, -1, order.unsqueeze(-2).expand_as(z))
                    res = [(est[k], z[k]) for k in range(len(idxs))]
            except (torch.linalg.LinAlgError, RuntimeError) as exc:
                self._fail(w, side, bi, "qr", "QR repair failed", exc)
            for k, i in enumerate(idxs):
                lam, vec = res[k]
                if not (bool(torch.isfinite(lam).all()) and bool(torch.isfinite(vec).all())):
                    self._fail(*jobs[i], "qr", "non-finite QR repair")
                new[i] = res[k]
        pairs = []
        for (w, side, i), (est, vec) in zip(jobs, new, strict=True):  # type: ignore[misc]
            lam = est if w.cfg.repair == "qr_full" else w.st["lam" + side][i]
            pairs.append((lam, vec))
        ps = self._root_inverse_many(pairs)
        for w in works:
            w.pending = self._new_pending(w)
        for (w, side, i), (lam, vec), pmat in zip(jobs, pairs, ps, strict=True):
            assert w.pending is not None
            w.pending["lam" + side][i], w.pending["Q" + side][i] = lam, vec
            w.pending["P" + side][i] = pmat
        self.counters.qr_matrices += len(jobs)

    # -- phase 3: directions, scale, weight decay, update --
    def _plan_blend(self, w: _Work) -> None:
        """Which preconditioner is being blended out (S) and at which blend step ``j``."""
        st = w.st
        if w.event and w.cfg.spec.arm == "S" and w.t > 0 and st["PL"]:
            w.old, w.j = (
                (st["PL"], st["PR"]),
                1,
            )  # a blend starts: the stored ones become the old ones
        elif st["blend_j"] > 0 and st["PL_old"]:
            w.old, w.j = (st["PL_old"], st["PR_old"]), st["blend_j"] + 1
        else:
            w.old, w.j = None, 0

    def _apply(self, works: list[_Work]) -> dict[str, Any]:
        rms_sq: dict[str, torch.Tensor] = {}
        rms_n: dict[str, int] = {}
        r_blocks: list[
            torch.Tensor
        ] = []  # per block: [||new - old|| ^ 2, ||old|| ^ 2] of the direction
        r_index: list[tuple[_Work, int]] = []
        alpha_seen: float | None = None
        for w in works:
            st, p, g = w.st, w.p, w.group
            if w.pending is None and not st["PL"]:
                self._fail(w, "L", 0, "apply", "no preconditioner stored")
            self._plan_blend(w)
            alpha = min(1.0, w.j / w.cfg.spec.q) if w.j > 0 else 1.0
            if w.j > 0:
                alpha_seen = alpha
            PL = w.pending["PL"] if w.pending is not None else st["PL"]
            PR = w.pending["PR"] if w.pending is not None else st["PR"]
            prev = w.old if w.old is not None else (st["PL"], st["PR"])  # before this step's event
            blend = w.j > 0 and alpha < 1.0
            want_r = self.diag.r_t and w.event and bool(prev[0])
            upd = torch.empty_like(st["exp_avg"]) if len(w.blocks) > 1 else None
            for i, blk in enumerate(w.blocks):
                m = _view(st["exp_avg"], blk)
                d = (PL[i] @ m) @ PR[i]  # EO: root_inv_L @ x @ root_inv_R
                if blend or want_r:
                    d_prev = (prev[0][i] @ m) @ prev[1][i]
                    if want_r:
                        r_blocks.append(
                            torch.stack(
                                [
                                    torch.linalg.vector_norm(d - d_prev) ** 2,
                                    torch.linalg.vector_norm(d_prev) ** 2,
                                ]
                            )
                        )
                        r_index.append((w, i))
                    if blend:  # d = (1 - a) P_old m + a P_new m
                        d = (1 - alpha) * d_prev + alpha * d
                if (
                    self.scale_mode is not None
                ):  # the fixed grafting rule: current L, R of the block
                    d = d * eo_adapter.shampoo_scale_factor(
                        st["L"][i], st["R"][i], self.p_root_inv, self.scale_mode, eps=self.eps
                    )
                if upd is None:
                    upd = d
                else:
                    r0, r1, c0, c1 = blk
                    upd[r0:r1, c0:c1] = d
            assert upd is not None
            if self.diag.update_rms:
                role = role_group(self._role(p))
                rms_sq[role] = rms_sq.get(role, 0) + (upd.to(torch.float64) ** 2).sum()
                rms_n[role] = rms_n.get(role, 0) + upd.numel()
            # decoupled weight decay (EO WeightDecayMixin), then the update
            if g["weight_decay"] != 0.0:
                p.add_(p, alpha=(-g["weight_decay"] * g["lr"]))
            p.add_(upd.to(p.dtype), alpha=-g["lr"])
        info: dict[str, Any] = {"alpha": alpha_seen}
        if rms_sq:
            roles = sorted(rms_sq)
            sums = torch.stack([rms_sq[r] for r in roles]).cpu().tolist()
            info["update_rms"] = {
                r: (v / rms_n[r]) ** 0.5 for r, v in zip(roles, sums, strict=True)
            }
        if r_blocks:
            vals = torch.stack(r_blocks).to(torch.float64).cpu().tolist()
            info["r_blocks"] = [
                (self._name(w.p), role_group(self._role(w.p)), i, dsq, osq)
                for (w, i), (dsq, osq) in zip(r_index, vals, strict=True)
            ]
        return info

    # -- commit: store the new preconditioners and advance the schedule --
    def _commit(self, works: list[_Work], info: dict[str, Any]) -> None:
        for w in works:
            st, q = w.st, w.cfg.spec.q
            if w.pending is not None:
                st.update(w.pending)
                if w.event:
                    st["last_event"] = w.t
                    st["n_events"] += 1
            if w.j > 0:
                assert w.old is not None
                if w.j >= q:  # the blend is over: the old preconditioner is dropped
                    st["PL_old"], st["PR_old"], st["blend_j"] = [], [], 0
                else:
                    st["PL_old"], st["PR_old"], st["blend_j"] = w.old[0], w.old[1], w.j
            st["step"] += 1
            st["sched_step"] += 1
            w.pending, w.old = None, None
        self._recount_old_bytes()
        c = self.counters
        c.steps += 1
        any_event = any(w.event for w in works)
        c.event_steps += int(any_event)
        c.repair_steps += int(any(not w.event and w.cfg.repair != "none" for w in works))
        times = self._timer.finish() if self.diag.timing else {}
        c.factor_seconds += times.get("factor", 0.0)
        c.eigh_seconds += times.get("eigh", 0.0)
        c.qr_seconds += times.get("qr", 0.0)
        c.apply_seconds += times.get("apply", 0.0)
        w0 = works[0]
        report: dict[str, Any] = {
            "step": w0.st["step"],  # steps completed, this one included
            "sched_step": w0.t,
            "event": any_event,
            "age": w0.t - w0.st["last_event"],
            "n_events": w0.st["n_events"],
            "arm": w0.cfg.spec.arm,
            "repair": w0.cfg.repair,
            "alpha": info.get("alpha"),
            "old_p_bytes": c.old_p_bytes,
        }
        if self.diag.timing:
            report["times"] = times
        if "update_rms" in info:
            report["update_rms"] = info["update_rms"]
        if "r_blocks" in info:
            report["r_t"] = summarise_r(info["r_blocks"])
        self.last_step = report
        if any_event or self.diag.every <= 1 or c.steps % self.diag.every == 0:
            self._report = report


def role_group(role: str) -> str:
    """``attention`` (attn_*), ``mlp`` (mlp_*), ``other`` for the update-RMS and R_t summaries."""
    if role.startswith("attn"):
        return "attention"
    if role.startswith("mlp"):
        return "mlp"
    return "other"


def summarise_r(blocks: Sequence[tuple[str, str, int, float, float]]) -> dict[str, Any]:
    """R_t of every block ``(param, role group, block index, ||new - old m||^2, ||old m||^2)``.

    Per block ``sqrt(delta_sq) / (sqrt(old_sq) + 1e-12)``; per parameter the same over all its
    blocks (Frobenius norms of a partition add in squares); per role group and globally the median
    and the maximum over blocks."""
    import statistics

    def r(dsq: float, osq: float) -> float:
        return dsq**0.5 / (osq**0.5 + 1e-12)

    per_block = [r(d, o) for _, _, _, d, o in blocks]
    by_role: dict[str, list[float]] = {}
    sums: dict[str, list[float]] = {}
    for (name, role, _i, d, o), rb in zip(blocks, per_block, strict=True):
        by_role.setdefault(role, []).append(rb)
        s = sums.setdefault(name, [0.0, 0.0])
        s[0] += d
        s[1] += o
    return {
        "median": statistics.median(per_block),
        "max": max(per_block),
        "n_blocks": len(per_block),
        "by_param": {name: r(d, o) for name, (d, o) in sums.items()},
        "by_role": {
            role: {"median": statistics.median(v), "max": max(v), "n_blocks": len(v)}
            for role, v in by_role.items()
        },
    }
