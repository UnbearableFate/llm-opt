"""``h08_rowcol``: the H08-P1 research optimizer (docs/start/H08 § 2.1, research/work/T-0039/prep1).

It replaces AdamW for every trainable parameter of the run (no composite with an EO optimizer).

Second moment (all arms share it, so "full momentum" and "compressed history" differ only in the
history):

* 2-D parameters (embeddings included): ``R_i = EMA(mean_j G_ij²)``, ``C_j = EMA(mean_i G_ij²)``,
  both bias-corrected by ``1 / (1 - β2^t)``; ``ṽ_ij = R̂_i Ĉ_j / (mean R̂ + ε1)``;
  ``P = 1 / (sqrt(ṽ) + ε)``.
* 1-D parameters: ``v = EMA(G²)``, ``v̂ = v / (1 - β2^t)``, ``P = 1 / (sqrt(v̂) + ε)``.

Momentum, no bias correction: ``V_t = (1 - β1) G_t + β1 M_{t-1}`` and ``W <- W - lr (P ⊙ V) - lr wd W``
(decoupled decay, the group's ``weight_decay`` from the framework's ``decay_rule``). The Runner keeps
its learning-rate schedule and the global clip.

History modes (selected matrices only; every other parameter keeps the full momentum):

``full``       ``M = V``.
``lowrank(r)`` oriented ``m <= n``; ``U`` is ``m x r`` with orthonormal columns, ``M`` is ``r x n``;
               ``V = (1 - β1) G + β1 U M`` (the whole current gradient enters), ``M = Uᵀ V``. ``U`` is
               rebuilt from the current ``G`` every ``K`` updates (``n % K == 0``, ``n`` = updates done
               before this one) and the history is transported ``M <- U_newᵀ U_old M``.
``none``       ``V = (1 - β1) G``.
``mlorc(r)``   the momentum is kept as a randomized rank-r SVD ``U S Vᵀ``; every step
               ``V = (1 - β1) G + β1 U S Vᵀ`` and ``V`` is recompressed to rank ``r``.

Order in a refresh step: ``G -> R/C update -> refresh + transport -> V, M -> update``.

A mode or rank is changed with :meth:`H08RowCol.request`; it takes effect at the next refresh step
(a new basis at the new rank from the current ``G``; the history is transported, nothing is
restored). ``full -> compressed`` is the projection ``M <- U_newᵀ M_full`` (``U_old = I``) or, with
``from_zero``, a compressed state that starts empty.

State. Everything an entry needs to continue the run is in ``self.state[p]`` (tensors, ints, strings
and ``None``), so a checkpoint through :mod:`physopt.runtime.opt_state` and a resume are bitwise: the
update count, mode and rank, the pending request, the refresh counter, ``R``/``C``/``v`` and the
history tensors. Refresh bases are a pure function of ``(seed, parameter index, n // K)``.

Byte accounting (:meth:`H08RowCol.metrics`) is taken from the tensors actually stored.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch import Tensor

from physopt.optim import h08_history as H
from physopt.optim.h08_observer import ObserverConfig, ShadowObserver, StepInfo

NAME = "h08_rowcol"

# what the RunSpec's ``optimizer.matrix`` section must give (no silent defaults); learning rate,
# β1/β2 (``optimizer.betas``), ε (``optimizer.eps``) and the weight decay come from the spec itself
CONFIG_KEYS = (
    "eps1",
    "refresh_interval",
    "oversampling",
    "seed",
    "history",
    "from_zero",
    "observer",
)
OBSERVER_KEYS = ("enabled", "ranks", "sketch_dim", "sketch_seed", "shadow_from_zero")
CONSTRUCTOR_KEYS = ("lr", "beta1", "beta2", "eps", "weight_decay", *CONFIG_KEYS)


class H08ConfigError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------------------------
def _plain(obj: Any) -> Any:
    """Mappings -> dict, sequences -> list (JSON-friendly copy)."""
    if isinstance(obj, Mapping):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def check_config(config: Mapping[str, Any]) -> list[str]:
    """Problems with the ``optimizer.matrix`` section of an ``h08_rowcol`` run (empty = acceptable)."""
    p: list[str] = []
    unknown = sorted(set(config) - set(CONFIG_KEYS))
    if unknown:
        p.append(
            f"{NAME}: unknown argument(s) {unknown} (it reads: {list(CONFIG_KEYS)}); an argument "
            "it does not read would be ignored"
        )
    missing = [k for k in CONFIG_KEYS if k not in config]
    if missing:
        p.append(f"{NAME}: missing argument(s) {missing}: no silent defaults")
    if p:
        return p
    if not (_is_num(config["eps1"]) and config["eps1"] > 0):
        p.append(f"{NAME}: eps1 must be a finite number > 0")
    if not (_is_int(config["refresh_interval"]) and config["refresh_interval"] >= 1):
        p.append(f"{NAME}: refresh_interval must be an integer >= 1")
    if not (_is_int(config["oversampling"]) and config["oversampling"] >= 0):
        p.append(f"{NAME}: oversampling must be an integer >= 0")
    if not (_is_int(config["seed"]) and config["seed"] >= 0):
        p.append(f"{NAME}: seed must be an integer >= 0")
    if not isinstance(config["from_zero"], bool):
        p.append(f"{NAME}: from_zero must be true or false")
    hist = config["history"]
    if not isinstance(hist, Mapping):
        p.append(f"{NAME}: history must map parameter names to {{mode, rank}}")
    else:
        for name, h in hist.items():
            if not isinstance(h, Mapping) or set(h) != {"mode", "rank"}:
                p.append(f"{NAME}: history[{name!r}] must be a mapping with exactly mode and rank")
                continue
            if h["mode"] not in H.MODES:
                p.append(f"{NAME}: history[{name!r}].mode must be one of {H.MODES}")
            elif h["mode"] in H.RANKED_MODES and not (_is_int(h["rank"]) and h["rank"] >= 1):
                p.append(f"{NAME}: history[{name!r}] needs rank >= 1 for mode {h['mode']}")
            elif h["mode"] not in H.RANKED_MODES and h["rank"] != 0:
                p.append(f"{NAME}: history[{name!r}] mode {h['mode']} has no rank (write rank: 0)")
    obs = config["observer"]
    if not isinstance(obs, Mapping):
        p.append(f"{NAME}: observer must be a mapping with {list(OBSERVER_KEYS)}")
    else:
        bad = sorted(set(obs) ^ set(OBSERVER_KEYS))
        if bad:
            p.append(
                f"{NAME}: observer keys must be exactly {list(OBSERVER_KEYS)} (differs: {bad})"
            )
        else:
            if not isinstance(obs["enabled"], bool) or not isinstance(
                obs["shadow_from_zero"], bool
            ):
                p.append(f"{NAME}: observer.enabled and observer.shadow_from_zero must be booleans")
            ranks = obs["ranks"]
            if not (
                isinstance(ranks, (list, tuple))
                and ranks
                and all(_is_int(r) and r >= 1 for r in ranks)
                and len(set(ranks)) == len(ranks)
            ):
                p.append(f"{NAME}: observer.ranks must be distinct integers >= 1")
            if not (_is_int(obs["sketch_dim"]) and obs["sketch_dim"] >= 1):
                p.append(f"{NAME}: observer.sketch_dim must be an integer >= 1")
            if not (_is_int(obs["sketch_seed"]) and obs["sketch_seed"] >= 0):
                p.append(f"{NAME}: observer.sketch_seed must be an integer >= 0")
            if obs["enabled"] and isinstance(hist, Mapping) and not hist:
                p.append(f"{NAME}: the observer needs at least one selected matrix in history")
    return p


def normalise_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validated plain-Python copy of the ``optimizer.matrix`` section, in a canonical key order."""
    problems = check_config(config)
    if problems:
        raise H08ConfigError("; ".join(problems))
    out = _plain({k: config[k] for k in CONFIG_KEYS})
    out["eps1"] = float(out["eps1"])
    out["history"] = {
        n: {"mode": h["mode"], "rank": int(h["rank"])} for n, h in out["history"].items()
    }
    out["observer"] = {k: out["observer"][k] for k in OBSERVER_KEYS}
    return out


def merge_config(adamw: Mapping[str, Any], matrix: Mapping[str, Any]) -> dict[str, Any]:
    """Constructor configuration: lr, β1/β2, ε and the weight decay from the spec, the rest from
    ``optimizer.matrix``. ``betas`` of the spec are ``(β1, β2)``."""
    betas = tuple(adamw["betas"])
    if len(betas) != 2 or not all(_is_num(b) and 0 <= b < 1 for b in betas):
        raise H08ConfigError(f"{NAME}: optimizer.betas must be (β1, β2), both in [0, 1)")
    cfg = {
        "lr": adamw["lr"],
        "beta1": float(betas[0]),
        "beta2": float(betas[1]),
        "eps": adamw["eps"],
        "weight_decay": adamw["weight_decay"],
    }
    cfg.update(normalise_config(matrix))
    return cfg


def resolve_selected(
    names: Iterable[str], history: Mapping[str, Any]
) -> dict[str, tuple[str, int]]:
    """Map every history key to one model parameter: an exact name, or a name that ends with
    ``.<key>`` (``layers.1.mlp.down_proj.weight`` selects ``model.layers.1.mlp.down_proj.weight``).
    A key that matches nothing, or more than one parameter, is an error."""
    names = list(names)
    out: dict[str, tuple[str, int]] = {}
    for key, h in history.items():
        hits = [n for n in names if n == key] or [n for n in names if n.endswith("." + key)]
        if len(hits) != 1:
            raise H08ConfigError(
                f"{NAME}: history key {key!r} matches {len(hits)} parameters {hits[:3]} (needs one)"
            )
        if hits[0] in out:
            raise H08ConfigError(f"{NAME}: two history keys select {hits[0]!r}")
        out[hits[0]] = (h["mode"], int(h["rank"]))
    return out


# ---------------------------------------------------------------------------------------------
# the optimizer
# ---------------------------------------------------------------------------------------------
class H08RowCol(torch.optim.Optimizer):
    """See the module docstring. ``names`` maps ``id(param)`` to the model's parameter name,
    ``indices`` to its position in the model's parameter order (the parameter index of the seeds)."""

    def __init__(
        self,
        params: Any,
        config: Mapping[str, Any],
        *,
        names: Mapping[int, str],
        indices: Mapping[int, int],
        history: Mapping[str, tuple[str, int]],
    ) -> None:
        missing = [k for k in CONSTRUCTOR_KEYS if k not in config]
        if missing:
            raise H08ConfigError(f"{NAME}: missing constructor argument(s) {missing}")
        self.config = dict(config)
        self.beta1: float = float(config["beta1"])
        self.beta2: float = float(config["beta2"])
        self.eps: float = float(config["eps"])
        self.eps1: float = float(config["eps1"])
        self.refresh_interval: int = int(config["refresh_interval"])
        self.oversampling: int = int(config["oversampling"])
        self.seed: int = int(config["seed"])
        self.from_zero: bool = bool(config["from_zero"])
        super().__init__(
            params, {"lr": float(config["lr"]), "weight_decay": float(config["weight_decay"])}
        )
        self._names = dict(names)
        self._indices = dict(indices)
        self._by_name: dict[str, Tensor] = {}
        for g in self.param_groups:
            for p in g["params"]:
                if id(p) not in self._names or id(p) not in self._indices:
                    raise H08ConfigError(f"{NAME}: parameter without a name / index")
                if p.ndim not in (1, 2):
                    raise H08ConfigError(
                        f"{NAME}: {self._names[id(p)]} has shape {tuple(p.shape)}; only 1-D and 2-D "
                        "parameters are supported"
                    )
                self._by_name[self._names[id(p)]] = p
        self.history: dict[str, tuple[str, int]] = dict(history)
        for name, (mode, rank) in self.history.items():
            if name not in self._by_name:
                raise H08ConfigError(f"{NAME}: selected parameter {name!r} is not in the optimizer")
            p = self._by_name[name]
            if p.ndim != 2:
                raise H08ConfigError(f"{NAME}: {name} is not a matrix, no history mode applies")
            H.check_mode(mode, rank, min(p.shape))
        obs_cfg = config["observer"]
        self.observer: ShadowObserver | None = None
        if obs_cfg["enabled"]:
            self.observer = ShadowObserver(
                ObserverConfig(
                    ranks=tuple(int(r) for r in obs_cfg["ranks"]),
                    sketch_dim=int(obs_cfg["sketch_dim"]),
                    sketch_seed=int(obs_cfg["sketch_seed"]),
                    shadow_from_zero=bool(obs_cfg["shadow_from_zero"]),
                    beta1=self.beta1,
                    oversampling=self.oversampling,
                    seed=self.seed,
                    refresh_interval=self.refresh_interval,
                ),
                {n: tuple(self._by_name[n].shape) for n in self.history},
            )
        self._events: list[dict[str, Any]] = []

    # ---- state -----------------------------------------------------------------------------
    def _init_state(self, p: Tensor) -> dict[str, Any]:
        name = self._names[id(p)]
        st: dict[str, Any] = {
            "step": 0,
            "refreshes": 0,
            "pending_mode": None,
            "pending_rank": None,
            "pending_zero": None,
        }
        if p.ndim == 2:
            st["R"] = torch.zeros(p.shape[0], dtype=p.dtype, device=p.device)
            st["C"] = torch.zeros(p.shape[1], dtype=p.dtype, device=p.device)
        else:
            st["v"] = torch.zeros_like(p)
        mode, rank = self.history.get(name, ("full", 0))
        st["mode"], st["rank"] = mode, rank
        if mode == "full":
            st["M"] = torch.zeros_like(p)
        # lowrank / mlorc / none start without history tensors; the refresh at n = 0 builds them
        return st

    def _entry(self, p: Tensor) -> dict[str, Any]:
        st = self.state[p]
        if not st:
            st.update(self._init_state(p))
        return st

    # ---- requests --------------------------------------------------------------------------
    def request(
        self, name: str, mode: str, rank: int = 0, *, from_zero: bool | None = None
    ) -> None:
        """Ask for ``(mode, rank)`` on the selected matrix ``name``; it takes effect at the next
        refresh step (``n % K == 0``; this very step if called while ``n % K == 0``), with the
        history transported and nothing restored. Asking for what is already in force cancels a
        pending request. ``from_zero`` (default: the configuration's) starts a compressed state from
        zero when the history was full."""
        if name not in self.history:
            raise H08ConfigError(f"{NAME}: {name!r} is not a selected matrix")
        p = self._by_name[name]
        H.check_mode(mode, rank, min(p.shape))
        st = self._entry(p)
        if (mode, rank) == (st["mode"], st["rank"]):
            st["pending_mode"] = st["pending_rank"] = st["pending_zero"] = None
            return
        st["pending_mode"], st["pending_rank"] = mode, rank
        st["pending_zero"] = self.from_zero if from_zero is None else bool(from_zero)

    def mode_of(self, name: str) -> tuple[str, int]:
        """The mode and rank in force (a pending request is not in force yet)."""
        st = self.state.get(self._by_name[name])
        if not st:
            return self.history[name]
        return st["mode"], st["rank"]

    def pending_of(self, name: str) -> tuple[str, int] | None:
        st = self.state.get(self._by_name[name])
        if not st or st["pending_mode"] is None:
            return None
        return st["pending_mode"], st["pending_rank"]

    # ---- the step --------------------------------------------------------------------------
    @torch.no_grad()
    def step(self, closure: Any = None) -> None:
        if closure is not None:
            raise ValueError(f"{NAME} does not take a closure")
        for group in self.param_groups:
            lr, wd = float(group["lr"]), float(group["weight_decay"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                self._update(p, lr, wd)

    def _second_moment(self, st: dict[str, Any], g: Tensor, t: int) -> Tensor:
        b2 = self.beta2
        bias = 1.0 - b2**t
        if g.ndim == 2:
            sq = g.square()
            st["R"].mul_(b2).add_(sq.mean(dim=1), alpha=1.0 - b2)
            st["C"].mul_(b2).add_(sq.mean(dim=0), alpha=1.0 - b2)
            r_hat, c_hat = st["R"] / bias, st["C"] / bias
            v_tilde = torch.outer(r_hat, c_hat).div_(r_hat.mean() + self.eps1)
            return v_tilde.sqrt_().add_(self.eps).reciprocal_()
        st["v"].mul_(b2).addcmul_(g, g, value=1.0 - b2)
        return (st["v"] / bias).sqrt_().add_(self.eps).reciprocal_()

    def _update(self, p: Tensor, lr: float, wd: float) -> None:
        st = self._entry(p)
        g = p.grad
        if g.is_sparse:
            raise H08ConfigError(f"{NAME} does not support sparse gradients")
        name = self._names[id(p)]
        n = st["step"]
        precond = self._second_moment(st, g, n + 1)
        if name in self.history:
            v = self._history_step(p, name, st, g, precond, n)
        else:
            v = H.full_v(g, st["M"], self.beta1)
            st["M"] = v
        if wd != 0.0:
            p.mul_(1.0 - lr * wd)
        p.addcmul_(precond, v, value=-lr)
        st["step"] = n + 1

    # ---- history of the selected matrices ----------------------------------------------------
    def _history_step(
        self, p: Tensor, name: str, st: dict[str, Any], g: Tensor, precond: Tensor, n: int
    ) -> Tensor:
        beta1 = self.beta1
        go, tall = H.orient(g)
        pre_mode = st["mode"]
        pre = {k: st[k] for k in ("M", "U", "Uf", "S", "Vh") if k in st}
        pre_rank = st["rank"]
        refresh = n % self.refresh_interval == 0
        carry: dict[str, Any] = {}
        info = {"u_old": pre.get("U"), "ms": None, "lost": None}
        if refresh:
            carry = self._refresh(p, name, st, go, tall, n, info)
        mode = st["mode"]
        if mode == "full":
            v = H.full_v(g, st["M"], beta1)
            st["M"] = v
            v_o = v.mT if tall else v
        elif mode == "lowrank":
            v_o = H.lowrank_v(go, st["U"], st["M"], beta1)
            st["M"] = H.lowrank_m(st["U"], v_o)
            v = v_o.mT if tall else v_o
        elif mode == "none":
            v_o = torch.mul(go, H.one_minus(beta1))
            v = v_o.mT if tall else v_o
        else:  # mlorc
            if "dense" in carry:
                v_o = carry["dense"].mul_(beta1).add_(go, alpha=H.one_minus(beta1))
            else:
                v_o = H.mlorc_v(go, st["Uf"], st["S"], st["Vh"], beta1)
            seed = H.mlorc_seed(self.seed, self._indices[id(p)], n)
            st["Uf"], st["S"], st["Vh"] = H.randomized_svd(v_o, st["rank"], seed, self.oversampling)
            v = v_o.mT if tall else v_o
        if self.observer is not None:
            po = precond.mT if tall else precond
            self.observer.observe(
                name=name,
                index=self._indices[id(p)],
                entry=st,
                g=go,
                grad=g,
                precond=po,
                v_run=v_o,
                info=StepInfo(
                    step=n,
                    refresh=refresh,
                    tall=tall,
                    pre_mode=pre_mode,
                    pre_rank=pre_rank,
                    pre=pre,
                    run_mode=mode,
                    run_rank=st["rank"],
                    run_u=st.get("U"),
                    run_u_old=info["u_old"],
                    run_refresh_ms=info["ms"],
                    run_lost=info["lost"],
                ),
            )
        return v

    def _dense_history(self, mode: str, parts: Mapping[str, Tensor], like: Tensor) -> Tensor | None:
        """The old history as a dense oriented matrix (``None``: no history)."""
        if mode == "full":
            m = parts["M"]
            return m.mT if m.shape != like.shape else m
        if mode == "lowrank":
            return parts["U"] @ parts["M"]
        if mode == "mlorc":
            return (parts["Uf"] * parts["S"]) @ parts["Vh"]
        return None

    def _refresh(
        self,
        p: Tensor,
        name: str,
        st: dict[str, Any],
        go: Tensor,
        tall: bool,
        n: int,
        info: dict[str, Any],
    ) -> dict[str, Any]:
        """Apply a pending request and rebuild the basis. Returns what the step still needs
        (``dense``: the dense old history of a switch into mlorc)."""
        old_mode, old_rank = st["mode"], st["rank"]
        configured_mode = old_mode
        if st["pending_mode"] is not None:
            mode, rank, from_zero = st["pending_mode"], st["pending_rank"], st["pending_zero"]
            st["pending_mode"] = st["pending_rank"] = st["pending_zero"] = None
        else:
            mode, rank, from_zero = old_mode, old_rank, self.from_zero
        if mode in ("full", "none") and configured_mode == mode:
            return {}  # nothing to refresh
        cuda = go.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(go.device)
        t0 = time.perf_counter()
        parts = {k: st[k] for k in ("M", "U", "Uf", "S", "Vh") if k in st}
        # a compressed mode that has not built its tensors yet (n = 0) has no history
        old_mode = old_mode if parts else "none"
        # oriented dense view of the history that is in force (None: no history)
        dense_old = self._dense_history(old_mode, parts, go) if parts else None
        carry: dict[str, Any] = {}
        lost: Tensor | None = None
        for k in ("M", "U", "Uf", "S", "Vh"):
            st.pop(k, None)
        if mode == "lowrank":
            u_new = H.range_basis(
                go,
                rank,
                H.refresh_seed(self.seed, self._indices[id(p)], n // self.refresh_interval),
                self.oversampling,
            )
            if old_mode == "lowrank":
                m_new = H.transport(parts["M"], parts["U"], u_new)
                lost = H.lost_history_norm(parts["M"], parts["U"], u_new)
            elif old_mode == "mlorc":
                low = parts["S"][:, None] * parts["Vh"]
                m_new = H.transport(low, parts["Uf"], u_new)
                lost = H.lost_dense_norm(dense_old, u_new)
            elif old_mode == "full" and not from_zero:
                m_new = H.project_dense(u_new, dense_old)
                lost = H.lost_dense_norm(dense_old, u_new)
            else:  # no history, or a compressed state started from zero
                m_new = torch.zeros(rank, go.shape[1], dtype=go.dtype, device=go.device)
                lost = torch.zeros((), dtype=go.dtype, device=go.device)
                if old_mode == "full" and dense_old is not None:
                    lost = torch.linalg.vector_norm(dense_old)
            st["U"], st["M"] = u_new.contiguous(), m_new.contiguous()
        elif mode == "full":
            if dense_old is None:
                st["M"] = torch.zeros_like(p)
            else:
                dense = dense_old.mT if tall else dense_old
                st["M"] = dense.contiguous()
        elif mode == "mlorc":
            if old_mode == "mlorc":  # the factors in force keep acting this step
                for k in ("Uf", "S", "Vh"):
                    st[k] = parts[k]
            else:
                zero = dense_old is None or (old_mode == "full" and from_zero)
                carry["dense"] = (
                    torch.zeros_like(go)
                    if zero
                    else dense_old.clone(memory_format=torch.contiguous_format)
                )
        # mode "none": every history tensor is dropped
        st["mode"], st["rank"] = mode, rank
        st["refreshes"] += 1
        if cuda:
            torch.cuda.synchronize(go.device)
        ms = (time.perf_counter() - t0) * 1000.0
        info["ms"] = ms
        info["lost"] = None if lost is None else float(lost)
        self._events.append(
            {
                "step": n,
                "name": name,
                "from": [old_mode, old_rank],
                "to": [mode, rank],
                "from_zero": bool(from_zero),
                "refresh_ms": ms,
                "lost_history_norm": info["lost"],
                "workspace_bytes": (
                    H.refresh_workspace_bytes(*go.shape, rank, self.oversampling, go.element_size())
                    if mode in H.RANKED_MODES
                    else 0
                ),
            }
        )
        return carry

    # ---- reports -----------------------------------------------------------------------------
    def drain_events(self) -> list[dict[str, Any]]:
        """Refresh and mode-change events since the last call (the driver writes them to the run)."""
        out, self._events = self._events, []
        return out

    def state_bytes(self, name: str) -> int:
        """Persistent state of one parameter from the tensors actually stored (observer excluded)."""
        st = self.state.get(self._by_name[name])
        return H.entry_bytes(st, skip=("obs",)) if st else 0

    def metrics(self) -> dict[str, Any]:
        """Persistent-state bytes (per selected matrix and in total) and the modes in force."""
        total = 0
        per: dict[str, int] = {}
        selected = 0
        for name in self._by_name:
            b = self.state_bytes(name)
            total += b
            if name in self.history:
                per[name] = b
                selected += b
        out: dict[str, Any] = {
            "state_bytes_total": total,
            "state_bytes_selected": selected,
            "state_bytes_by_selected": per,
            "modes": {n: list(self.mode_of(n)) for n in self.history},
            "pending": {n: list(self.pending_of(n) or []) for n in self.history},
            "refreshes": sum(
                (self.state.get(self._by_name[n]) or {}).get("refreshes", 0) for n in self.history
            ),
        }
        if self.observer is not None:
            out["observer"] = self.observer.metrics(
                [self.state.get(self._by_name[n]) or {} for n in self.history]
            )
        return out

    def formula_bytes(self, name: str) -> int:
        """The § 2.2 formula for the mode in force on a selected matrix (a check on the accounting)."""
        p = self._by_name[name]
        mode, rank = self.mode_of(name)
        return H.formula_bytes(mode, *p.shape, rank, p.element_size())

    def flush_observer(self, directory: Any, committed_steps: int) -> list[str]:
        """Write the observer's buffered rows for updates ``< committed_steps`` under
        ``directory`` (a no-op without an observer)."""
        if self.observer is None:
            return []
        return self.observer.flush(directory, committed_steps, list(self.history))
