"""H03-P0 generator B: online quadratic with factors estimated from gradients (FP64, CPU).

docs/start/H03_degenerate_subspace_soap.md § 4 P0 "生成器 B", § 2 (algorithm), § 5 (metrics).
Design and pre-registered decision rule: src/physopt/configs/h03_p0/arms_b.yaml (+ BRIEF_E4.md).

Loss f_t(W) = 1/2 tr((W - W*)^T H_L(t) (W - W*) H_R), gradient H_L (W - W*) H_R + noise. The left
curvature and noise spectra are (100, 10, 1 + delta, 1)/100; the near-degenerate pair sits at sorted
positions 2, 3. The axes of the curvature or of the noise rotate by `rot` rad per step (random
skew generator, fastest plane). Families:

- doc4x4: W 4 x 4, two-sided SOAP; H_R, S_R spectra (30, 10, 3, 1)/30; Kronecker noise.
- rep4x256: W 4 x 256, one-sided SOAP (right side identity, as SOAP does for a dimension it does not
  precondition); H_R = S_R = I; Kronecker noise. The left factor sees 256 columns per step, so the
  gap rule can resolve the pair (trial: research/work/T-0010/trials/gap_trial2.out).
- rep4x256_het16: rep4x256 with non-Kronecker noise: inside the noise pair the per-column variances
  alternate (16:1, 1:16) with equal row sums (the factor stays near-degenerate, the coordinates do
  not) -- the case where sharing may drop useful information.

    uv run --frozen python -m physopt.p0.h03.gen_b --out OUT [--workers 12]
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import subprocess
import time
import zlib
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from physopt.p0.h03 import core

STEPS = 4096
REFRESH = 16
BETA1, BETA2, SHAMPOO_BETA = 0.9, 0.95, 0.95
LRS = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
TUNE_SEEDS = (1000, 1001, 1002, 1003, 1004)
EVAL_SEEDS = tuple(range(20))
FINAL_WINDOW = 256
E_FLOOR = 1e-12
PAIR = 2  # sorted position of the first member of the designed near-degenerate pair (left)
DIVERGE_FACTOR = 1e6

FAMILIES = {
    "doc4x4": {"n": 4, "two_sided": True, "het": None},
    "rep4x256": {"n": 256, "two_sided": False, "het": None},
    "rep4x256_het16": {"n": 256, "two_sided": False, "het": 16.0},
}
# arm: (refresh, transport, align, share, omega)
ARMS = {
    "plain": ("eigh16", "none", False, None, 0.0),
    "eo_refresh": (
        "qr1",
        "none",
        False,
        None,
        0.0,
    ),  # refresh-only EO v0.5.0 control (see manifest)
    "transport": ("eigh16", "diag", False, None, 0.0),  # B1
    "align": ("eigh16", "diag", True, None, 0.0),  # B2
    "share": ("eigh16", "diag", True, "cluster", 1.0),  # B3
    "full_ref": ("eigh16", "exact", False, None, 0.0),
    "share_noalign": ("eigh16", "diag", False, "cluster", 1.0),
    "share_w0.5": ("eigh16", "diag", True, "cluster", 0.5),
    "share_random": ("eigh16", "diag", True, "random", 1.0),
}
PRIMARY = "share"
FEASIBLE = ("transport", "align")  # what a diagonal-state SOAP can do: the decision's comparators
REFERENCE = "full_ref"  # exact transport from the full C (not storable): its own endpoint
ADV_RATIO = 0.95  # a meaningful benefit is >= 5 % lower E_final
MIN_ENGAGED = 0.25  # exposure: share's designed pair linked in >= 25 % of 2nd-half refreshes
N_FOR_VERDICT = 4  # of the 6 predicted cells
N_BOOT = 10_000


class NumericalFailure(Exception):
    """Non-finite update or loss (H03 § 2.2 step 11): never imputed, invalidates the run."""


class Divergence(Exception):
    """Finite loss above DIVERGE_FACTOR x f0: the pre-declared penalty (E = f0) applies."""


@dataclass(frozen=True)
class Cell:
    family: str
    delta: float
    sigma: float
    rot: float
    target: str  # "curv" | "noise" | "none"

    @property
    def key(self) -> str:
        return f"{self.family};d={self.delta:g};s={self.sigma:g};r={self.rot:g};{self.target}"


def cells() -> list[Cell]:
    out: list[Cell] = []
    for fam in ("doc4x4", "rep4x256"):
        for d in (0.0, 0.01, 0.1):
            for s in (0.0, 0.1, 1.0):
                out.append(Cell(fam, d, s, 0.0, "none"))
            for r in (0.002, 0.01):
                for s in (0.0, 0.1, 1.0):
                    out.append(Cell(fam, d, s, r, "curv"))
                for s in (0.1, 1.0):
                    out.append(Cell(fam, d, s, r, "noise"))
    for d in (0.0, 0.01):
        out.append(Cell("rep4x256_het16", d, 1.0, 0.0, "none"))
        out.append(Cell("rep4x256_het16", d, 1.0, 0.002, "curv"))
        out.append(Cell("rep4x256_het16", d, 1.0, 0.002, "noise"))
    return out


def predicted(c: Cell) -> bool:
    """Pre-registered cells where the hypothesis predicts an online advantage (the gap rule engages:
    trial gap_trial2) -- rep4x256, delta in {0, 0.01}, sigma 1, rotation 0 or 0.002."""
    return (
        c.family == "rep4x256"
        and c.delta in (0.0, 0.01)
        and c.sigma == 1.0
        and c.rot in (0.0, 0.002)
    )


# ----------------------------------------------------------------------------- problem


def haar(rng: np.random.Generator, d: int) -> np.ndarray:
    Q, R = np.linalg.qr(rng.standard_normal((d, d)))
    return Q * np.sign(np.diag(R))


def expm_skew(S: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eig(S)
    return (V @ np.diag(np.exp(w)) @ np.linalg.inv(V)).real


class Problem:
    """One (cell, seed): everything but the optimizer. Identical across arms and lrs (common random
    numbers): W*, axes, rotation generator and the noise stream depend on (cell, seed) only."""

    def __init__(self, c: Cell, seed: int) -> None:
        fam = FAMILIES[c.family]
        self.c, self.m, self.n = c, 4, fam["n"]
        cid = zlib.crc32(c.key.encode())  # stable per cell, independent of the cell list
        rng = np.random.default_rng([seed, cid, 1])
        self.noise_rng = np.random.default_rng([seed, cid, 2])
        lam = np.array([100.0, 10.0, 1.0 + c.delta, 1.0]) / 100.0
        self.lam = lam
        U0 = haar(rng, self.m)
        self.Uc, self.Un = (
            U0.copy(),
            U0.copy(),
        )  # noise axes = curvature axes at t = 0 (Fisher-like)
        S = rng.standard_normal((self.m, self.m))
        S = S - S.T
        S /= np.abs(np.linalg.eigvals(S)).max()
        self.Rstep = expm_skew(c.rot * S)
        if fam["two_sided"]:
            mu = np.array([30.0, 10.0, 3.0, 1.0]) / 30.0
            Vc = haar(rng, self.n)
            self.HR = Vc @ np.diag(mu) @ Vc.T
            self.SR_half = Vc * np.sqrt(mu)
        else:
            self.HR = None
            self.SR_half = None
        self.het = fam["het"]
        if self.het is not None:
            r = self.het
            a, b = 2 * r / (1 + r), 2 / (1 + r)
            mult = np.ones((self.m, self.n))
            mult[PAIR, 0::2], mult[PAIR + 1, 0::2] = a, b
            mult[PAIR, 1::2], mult[PAIR + 1, 1::2] = b, a
            self.noise_mult_sqrt = np.sqrt(mult)  # in the noise eigenbasis coordinates
        self.Wstar = rng.standard_normal((self.m, self.n))
        self.t = 0

    def _HL(self) -> np.ndarray:
        return self.Uc @ np.diag(self.lam) @ self.Uc.T

    def loss(self, W: np.ndarray) -> float:
        E = W - self.Wstar
        HL = self._HL()
        if self.HR is None:
            return 0.5 * float(np.sum(E * (HL @ E)))
        return 0.5 * float(np.sum(E * (HL @ E @ self.HR)))

    def grad(self, W: np.ndarray) -> np.ndarray:
        """Gradient at the current time, then advance the rotation by one step."""
        E = W - self.Wstar
        HL = self._HL()
        G = HL @ E if self.HR is None else HL @ E @ self.HR
        if self.c.sigma > 0:
            Z = self.noise_rng.standard_normal((self.m, self.n))
            if self.het is not None:
                Z = Z * self.noise_mult_sqrt
            Ln = self.Un * np.sqrt(self.lam)
            G = G + self.c.sigma * (Ln @ Z if self.SR_half is None else Ln @ Z @ self.SR_half.T)
        else:
            self.noise_rng.standard_normal((self.m, self.n))  # keep the stream position
        if self.c.target == "curv":
            self.Uc = self.Rstep @ self.Uc
        elif self.c.target == "noise":
            self.Un = self.Rstep @ self.Un
        self.t += 1
        return G


# ----------------------------------------------------------------------------- optimizer


def lr_at(t: int, peak: float) -> float:
    """2 % linear warmup, constant to 82 %, cosine to 0 over the last 18 % (docs H03 § 3)."""
    w, c = int(0.02 * STEPS), int(0.82 * STEPS)
    if t <= w:
        return peak * t / w
    if t <= c:
        return peak
    return peak * 0.5 * (1 + np.cos(np.pi * (t - c) / (STEPS - c)))


class Soap:
    """Diagonal SOAP in a two- or one-sided eigenbasis, following docs H03 § 2.2 steps 1-10."""

    def __init__(self, arm: str, m: int, n: int, two_sided: bool, rng: np.random.Generator) -> None:
        self.arm = arm
        self.refresh, self.transport, self.align, self.share, self.omega = ARMS[arm]
        self.m, self.n, self.two = m, n, two_sided
        self.rng = rng
        self.M = np.zeros((m, n))
        self.V = np.zeros((m, n))
        self.L = np.zeros((m, m))
        self.R = np.zeros((n, n)) if two_sided else None
        self.QL = np.eye(m)
        self.QR = np.eye(n)
        self.wL = np.zeros(m)
        self.wR = np.zeros(n)
        if self.transport == "exact":
            self.C = np.zeros((m * n, m * n)) if two_sided else np.zeros((n, m, m))
        self.trL = core.ClusterTracker(m) if self.share else None
        self.trR = core.ClusterTracker(n) if (self.share and two_sided) else None
        self.groups_L = [np.array([i]) for i in range(m)]
        self.groups_R = [np.array([j]) for j in range(n)]
        self._sizes = {"L": [1] * m, "R": [1] * n}
        # refresh diagnostics (H03 § 2.2 step 4/5): residual of the solver basis, of the final
        # (post-alignment) basis, and orthogonality error, per active axis
        self.diag: dict[str, list[float]] = {
            k: []
            for k in (
                "recon_L_pre",
                "recon_L_post",
                "orth_L",
                "recon_R_pre",
                "recon_R_post",
                "orth_R",
            )
        }
        self.t = 0
        self.last_U: np.ndarray | None = None
        self.refreshed = False

    # -- V in the current basis (bias corrected) and the shared V_use
    def V_hat(self) -> np.ndarray:
        bc = 1 - BETA2**self.t
        if self.transport == "exact":  # a quadratic form of a PSD C: clip rounding below zero
            if self.two:
                return np.maximum(core.exact_diag(self.C, self.QL, self.QR), 0.0) / bc
            return np.maximum(np.einsum("ai,jab,bi->ij", self.QL, self.C, self.QL), 0.0) / bc
        return self.V / bc

    def V_use(self, Vh: np.ndarray, QL=None, QR=None) -> np.ndarray:
        if not self.share:
            return Vh
        rL = self.trL.ramp(self.t)
        rR = self.trR.ramp(self.t) if self.trR is not None else np.ones(self.n)
        Om = core.block_omega(self.omega, rL, rR)
        AL = core.averaging_matrix(self.groups_L, self.m)
        if self.trR is not None:
            AR = core.averaging_matrix(self.groups_R, self.n)
            return core.shared_V(Vh, AL, AR, Om)
        return (1 - Om) * Vh + Om * (AL @ Vh)

    def _new_basis(self, F: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.refresh == "qr1" and self.t > 1:  # EO v0.5.0 legacy SOAP: 1 power iteration + QR
            Qn = np.linalg.qr(F @ Q)[0]
            est = np.einsum("ai,ab,bi->i", Qn, F, Qn)
            idx = np.argsort(est)[::-1]
            return est[idx], Qn[:, idx]
        return core.eigh_desc(F)

    def _random_groups(self, sizes: list[int], d: int) -> list[np.ndarray]:
        perm = self.rng.permutation(d)
        out, k = [], 0
        for s in sizes:
            out.append(np.sort(perm[k : k + s]))
            k += s
        return out

    def _refresh(self) -> None:
        wL, QLn = self._new_basis(self.L, self.QL)
        if self.two:
            wR, QRn = self._new_basis(self.R, self.QR)
        else:
            wR, QRn = self.wR, self.QR
        self.diag["recon_L_pre"].append(core.recon_residual(self.L, QLn))
        if self.two:
            self.diag["recon_R_pre"].append(core.recon_residual(self.R, QRn))
        if self.align and self.t > 1:
            QLn = core.align_to(QLn, self.QL, core.gap_groups(wL, core.eps_lambda(self.L)))
            if self.two:
                QRn = core.align_to(QRn, self.QR, core.gap_groups(wR, core.eps_lambda(self.R)))
        self.diag["recon_L_post"].append(core.recon_residual(self.L, QLn))
        self.diag["orth_L"].append(core.orth_error(QLn))
        if self.two:
            self.diag["recon_R_post"].append(core.recon_residual(self.R, QRn))
            self.diag["orth_R"].append(core.orth_error(QRn))
        if self.transport == "diag":
            self.V = core.transport_diag(self.V, self.QL, QLn, self.QR, QRn)
        self.QL, self.QR, self.wL, self.wR = QLn, QRn, wL, wR
        if self.share:
            self.trL.update(wL, core.eps_lambda(self.L), self.t)
            if self.trR is not None:
                self.trR.update(wR, core.eps_lambda(self.R), self.t)
            if self.share == "cluster":
                self.groups_L = self.trL.groups
                if self.trR is not None:
                    self.groups_R = self.trR.groups
            else:
                # random groups of the tracker's sizes on every active axis, redrawn (and the ramp
                # restarted) when that axis's cluster sizes change
                axes = [("L", self.trL, self.m)] + (
                    [("R", self.trR, self.n)] if self.trR is not None else []
                )
                for ax, tr, d in axes:
                    sizes = sorted(tr.sizes())
                    if sizes != self._sizes[ax] or self.t == 1:
                        groups = self._random_groups(tr.sizes(), d)
                        if ax == "L":
                            self.groups_L = groups
                        else:
                            self.groups_R = groups
                        if sizes != self._sizes[ax]:
                            tr.changed_at[:] = self.t
                    self._sizes[ax] = sizes

    def step(self, G: np.ndarray) -> np.ndarray:
        """Returns the update direction U (the caller multiplies by the lr)."""
        self.t += 1
        self.M = BETA1 * self.M + (1 - BETA1) * G
        self.L = SHAMPOO_BETA * self.L + (1 - SHAMPOO_BETA) * (G @ G.T)
        if self.two:
            self.R = SHAMPOO_BETA * self.R + (1 - SHAMPOO_BETA) * (G.T @ G)
        if self.transport == "exact":
            if self.two:
                g = G.reshape(-1)
                self.C = BETA2 * self.C + (1 - BETA2) * np.outer(g, g)
            else:
                self.C = BETA2 * self.C + (1 - BETA2) * np.einsum("aj,bj->jab", G, G)
        self.refreshed = self.refresh == "qr1" or (self.t - 1) % REFRESH == 0
        if self.refreshed:
            self._refresh()
        if self.transport != "exact":
            Y = self.QL.T @ G @ self.QR
            self.V = BETA2 * self.V + (1 - BETA2) * Y * Y
        Mh = self.M / (1 - BETA1**self.t)
        U = core.soap_direction(Mh, self.QL, self.QR, self.V_use(self.V_hat()))
        if not np.all(np.isfinite(U)):
            raise NumericalFailure(f"non-finite update at step {self.t}")
        self.last_U = U
        return U

    def probe_S(self, rng: np.random.Generator) -> float | None:
        """Online S_basis: the same state in an equivalent basis -- rotate inside every static gap
        group (size >= 2) of the left spectrum and recompute the update with the arm's own V
        handling. None when the current spectrum has no such group."""
        groups = [g for g in core.gap_groups(self.wL, core.eps_lambda(self.L)) if len(g) > 1]
        if not groups:
            return None
        Q2 = self.QL.copy()
        for g in groups:
            Q2[:, g] = self.QL[:, g] @ haar(rng, len(g))
        Mh = self.M / (1 - BETA1**self.t)
        U0 = core.soap_direction(Mh, self.QL, self.QR, self.V_use(self.V_hat()))
        Q0 = self.QL
        if self.transport == "diag":
            V2 = core.transport_diag(self.V, Q0, Q2, self.QR, self.QR) / (1 - BETA2**self.t)
        elif self.transport == "exact":
            self.QL = Q2
            V2 = self.V_hat()
            self.QL = Q0
        else:
            V2 = self.V / (1 - BETA2**self.t)
        U2 = core.soap_direction(Mh, Q2, self.QR, self.V_use(V2))
        return core.rel_diff(U2, U0)


# ----------------------------------------------------------------------------- one run


def run_one(job: tuple[Cell, str, float, int, str]) -> dict:
    """One run; a solver or non-finite failure anywhere -- set-up included -- is returned as a
    numerical_failure row (H03 § 2.2 step 11), so the pool always finishes and analyse invalidates."""
    t0 = time.time()
    try:
        return _run_one(job)
    except (NumericalFailure, np.linalg.LinAlgError, FloatingPointError) as e:
        c, arm, lr, seed, phase = job
        row: dict = {k: float("nan") for k in FIELDS}
        row.update(
            cell=c.key, arm=arm, lr=lr, seed=seed, phase=phase, status="numerical_failure",
            diverged=False, fail_step=0, fail_cause=f"set-up: {type(e).__name__}: {e}", n_probe=0,
            merges=0, splits=0, n_refresh_steps_2nd_half=0, wall_s=time.time() - t0,
        )  # fmt: skip
        return row


def _run_one(job: tuple[Cell, str, float, int, str]) -> dict:
    c, arm, lr, seed, phase = job
    t0 = time.time()
    prob = Problem(c, seed)
    opt = Soap(
        arm, prob.m, prob.n, FAMILIES[c.family]["two_sided"], np.random.default_rng([seed, 99])
    )
    probe_rng = np.random.default_rng([seed, 98])
    W = np.zeros((prob.m, prob.n))
    f0 = prob.loss(W)
    losses = np.empty(STEPS)
    jumps_ref, jumps_non, S_probe, engaged = [], [], [], []
    status, fail_step, fail_cause = "ok", 0, ""
    prevU = None
    t = 0
    try:
        for t in range(1, STEPS + 1):
            G = prob.grad(W)
            U = opt.step(G)
            if t > STEPS // 2 and prevU is not None:
                j = float(np.linalg.norm(U - prevU) / (np.linalg.norm(prevU) + 1e-300))
                (jumps_ref if opt.refreshed else jumps_non).append(j)
                if (t - 1) % (4 * REFRESH) == 0:
                    s = opt.probe_S(probe_rng)
                    if s is not None:
                        S_probe.append(s)
                if opt.trL is not None and (t - 1) % REFRESH == 0:
                    engaged.append(bool(opt.trL.link[PAIR]) and t >= core.SHARE_START)
            prevU = U
            W = W - lr_at(t, lr) * U
            losses[t - 1] = prob.loss(W)
            if not np.isfinite(losses[t - 1]) or not np.all(np.isfinite(W)):
                raise NumericalFailure(f"non-finite loss or iterate at step {t}")
            if losses[t - 1] > DIVERGE_FACTOR * max(f0, 1e-12):
                raise Divergence(f"loss {losses[t - 1]:.3g} > {DIVERGE_FACTOR:g} f0 at step {t}")
    except Divergence as e:
        status, fail_step, fail_cause = "diverged", t, str(e)
        losses[t - 1 :] = f0  # pre-declared penalty: a finite divergence counts as no progress
    except (NumericalFailure, np.linalg.LinAlgError, FloatingPointError) as e:
        # non-finite values and solver failures (eigh, QR, Procrustes SVD): H03 § 2.2 step 11
        status, fail_step, fail_cause = "numerical_failure", t, f"{type(e).__name__}: {e}"
        losses[max(t - 1, 0) :] = np.nan  # never imputed: propagates into the validity decision
    E_final = float(np.mean(losses[-FINAL_WINDOW:]))

    def summ(key: str, fn) -> float:
        v = opt.diag[key]
        return float(fn(v)) if v else float("nan")

    checkpoints = {
        f"E_{k}": float(np.mean(losses[k - 64 : k])) if k <= STEPS else float("nan")
        for k in (512, 1024, 2048, 3072)
    }
    return {
        "cell": c.key,
        "arm": arm,
        "lr": lr,
        "seed": seed,
        "phase": phase,
        "E_final": E_final,
        "E_logmean": float(np.mean(np.log(np.maximum(losses, E_FLOOR))))
        if status != "numerical_failure"
        else float("nan"),
        **checkpoints,
        "f0": f0,
        "status": status,
        "diverged": status == "diverged",
        "fail_step": fail_step,
        "fail_cause": fail_cause,
        "jump_refresh_med": float(np.median(jumps_ref)) if jumps_ref else float("nan"),
        "jump_other_med": float(np.median(jumps_non)) if jumps_non else float("nan"),
        "S_probe_med": float(np.median(S_probe)) if S_probe else float("nan"),
        "n_probe": len(S_probe),
        "engaged_frac": float(np.mean(engaged)) if engaged else float("nan"),
        "merges": opt.trL.n_merges if opt.trL is not None else 0,
        "splits": opt.trL.n_splits if opt.trL is not None else 0,
        "n_refresh_steps_2nd_half": len(jumps_ref),
        "recon_L_pre_max": summ("recon_L_pre", np.max),
        "recon_L_post_med": summ("recon_L_post", np.median),
        "recon_L_post_max": summ("recon_L_post", np.max),
        "orth_L_max": summ("orth_L", np.max),
        "recon_R_post_max": summ("recon_R_post", np.max),
        "orth_R_max": summ("orth_R", np.max),
        "wall_s": time.time() - t0,
    }


# ----------------------------------------------------------------------------- statistics


def paired_log_ratio(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> dict:
    """Geometric-mean ratio a/b over paired seeds with a percentile bootstrap 95 % CI."""
    d = np.log(np.maximum(a, E_FLOOR)) - np.log(np.maximum(b, E_FLOOR))
    idx = rng.integers(0, len(d), (N_BOOT, len(d)))
    boot = d[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "gm_ratio": float(np.exp(d.mean())),
        "ci_lo": float(np.exp(lo)),
        "ci_hi": float(np.exp(hi)),
    }


def advantage(r: dict) -> bool:
    return r["gm_ratio"] <= ADV_RATIO and r["ci_hi"] < 1.0


def choose_lr(rows: list[dict]) -> dict[tuple[str, str], float]:
    """Per (cell, arm): the lr with the lowest mean log E_final over the tuning seeds (a finite
    divergence counts with its no-progress value); ties go to the smaller lr. An lr with a numerical
    failure on any tuning seed is not eligible (the failure itself invalidates the run); if no lr is
    eligible the smallest is used so the evaluation still runs and records what happens."""
    acc: dict[tuple[str, str, float], list[float]] = {}
    for r in rows:
        e = r["E_final"]
        acc.setdefault((r["cell"], r["arm"], r["lr"]), []).append(
            np.log(max(e, E_FLOOR)) if np.isfinite(e) else np.nan
        )
    best: dict[tuple[str, str], tuple[float, float]] = {}
    for (cell, arm, lr), v in sorted(acc.items(), key=lambda kv: kv[0][2]):
        score = float(np.mean(v))
        if not np.isfinite(score):
            best.setdefault((cell, arm), (lr, np.inf))
            continue
        if score < best.get((cell, arm), (lr, np.inf))[1] - 1e-12:
            best[(cell, arm)] = (lr, score)
    return {k: v[0] for k, v in best.items()}


def _nanmedian(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else float("nan")


def classify(res: dict) -> str:
    """Pre-registered class of a predicted cell (arms_b.yaml criteria):
    unexercised -- share's pair engagement < MIN_ENGAGED (sharing barely acted);
    advantage   -- share beats every FEASIBLE comparator: gm ratio <= ADV_RATIO and CI upper < 1;
    no_benefit  -- for at least one FEASIBLE comparator the CI lower bound is > ADV_RATIO, so a
                   meaningful (>= 5 %) benefit over transport/alignment is excluded;
    imprecise   -- otherwise."""
    eng = res["arms"][PRIMARY]["engaged_frac"]
    if eng is None or not np.isfinite(eng) or eng < MIN_ENGAGED:
        return "unexercised"
    if all(advantage(res["vs"][c]) for c in FEASIBLE):
        return "advantage"
    if any(res["vs"][c]["ci_lo"] > ADV_RATIO for c in FEASIBLE):
        return "no_benefit"
    return "imprecise"


def analyse(eval_rows: list[dict], lrs: dict, tune_rows: list[dict] | None = None) -> dict:
    """Per-cell comparisons, the mechanism decision (share vs FEASIBLE) and the separate reference
    endpoint (share vs REFERENCE), as pre-registered in arms_b.yaml."""
    rng = np.random.default_rng(12345)
    failures = [
        {k: r[k] for k in ("cell", "arm", "lr", "seed", "phase", "fail_step", "fail_cause")}
        for r in (tune_rows or []) + eval_rows
        if r.get("status") == "numerical_failure" or not np.isfinite(r["E_final"])
    ]
    by: dict[tuple[str, str], dict[int, dict]] = {}
    for r in eval_rows:
        by.setdefault((r["cell"], r["arm"]), {})[r["seed"]] = r
    out_cells = {}
    counts = {"advantage": 0, "no_benefit": 0, "imprecise": 0, "unexercised": 0}
    ref = {"share_beats_reference": 0, "reference_benefit_excluded": 0}
    for c in cells():
        res: dict = {"predicted": predicted(c), "lr": {}, "arms": {}, "vs": {}}
        for arm in ARMS:
            rows = by[(c.key, arm)]
            E = np.array([rows[s]["E_final"] for s in EVAL_SEEDS])
            res["lr"][arm] = lrs[(c.key, arm)]
            res["arms"][arm] = {
                "E_final_gm": float(np.exp(np.mean(np.log(np.maximum(E, E_FLOOR)))))
                if np.all(np.isfinite(E))
                else float("nan"),
                "diverged": int(sum(rows[s]["status"] == "diverged" for s in EVAL_SEEDS)),
                "numerical_failures": int(
                    sum(rows[s]["status"] == "numerical_failure" for s in EVAL_SEEDS)
                ),
                "lr_at_grid_edge": lrs[(c.key, arm)] in (LRS[0], LRS[-1]),
                "E_logmean_mean": float(np.mean([rows[s]["E_logmean"] for s in EVAL_SEEDS])),
                "jump_ratio_med": _nanmedian(
                    [rows[s]["jump_refresh_med"] / rows[s]["jump_other_med"] for s in EVAL_SEEDS]
                ),  # nan when the arm has no off-refresh steps (eo_refresh)
                "S_probe_med": _nanmedian([rows[s]["S_probe_med"] for s in EVAL_SEEDS]),
                "engaged_frac": float(np.nanmean([rows[s]["engaged_frac"] for s in EVAL_SEEDS]))
                if ARMS[arm][3]
                else None,
                "recon_L_post_max": float(
                    np.nanmax([rows[s]["recon_L_post_max"] for s in EVAL_SEEDS])
                ),
                "recon_L_post_med": _nanmedian([rows[s]["recon_L_post_med"] for s in EVAL_SEEDS]),
                "orth_L_max": float(np.nanmax([rows[s]["orth_L_max"] for s in EVAL_SEEDS])),
            }
        if any(not np.isfinite(by[(c.key, a)][s]["E_final"]) for a in ARMS for s in EVAL_SEEDS):
            res["class"] = "invalid"
            out_cells[c.key] = res
            continue
        Eshare = np.array([by[(c.key, PRIMARY)][s]["E_final"] for s in EVAL_SEEDS])
        for other in [a for a in ARMS if a != PRIMARY]:
            Eo = np.array([by[(c.key, other)][s]["E_final"] for s in EVAL_SEEDS])
            res["vs"][other] = paired_log_ratio(Eshare, Eo, rng)
        Etr = np.array([by[(c.key, "transport")][s]["E_final"] for s in EVAL_SEEDS])
        Epl = np.array([by[(c.key, "plain")][s]["E_final"] for s in EVAL_SEEDS])
        res["transport_vs_plain"] = paired_log_ratio(Etr, Epl, rng)
        res["class"] = classify(res) if predicted(c) else None
        res["mechanism_advantage"] = all(advantage(res["vs"][o]) for o in FEASIBLE)
        res["reference_advantage"] = advantage(res["vs"][REFERENCE])
        if predicted(c):
            counts[res["class"]] += 1
            ref["share_beats_reference"] += int(res["reference_advantage"])
            ref["reference_benefit_excluded"] += int(res["vs"][REFERENCE]["ci_lo"] > ADV_RATIO)
        out_cells[c.key] = res
    n_pred = sum(predicted(c) for c in cells())
    if failures:
        verdict = "invalid"
    elif counts["advantage"] >= N_FOR_VERDICT:
        verdict = "online_advantage"
    elif counts["no_benefit"] >= N_FOR_VERDICT:
        verdict = "no_online_advantage"
    else:
        verdict = "inconclusive"
    return {
        "cells": out_cells,
        "decision": {
            "n_predicted": n_pred,
            "classes": counts,
            "rule": (
                f"predicted cell: unexercised if share engagement < {MIN_ENGAGED}; advantage if share beats "
                f"each of {list(FEASIBLE)} with gm ratio <= {ADV_RATIO} and 95% CI upper < 1; no_benefit if "
                f"for some comparator in {list(FEASIBLE)} the CI lower bound > {ADV_RATIO}; else imprecise. "
                f"online_advantage if >= {N_FOR_VERDICT} advantage cells; no_online_advantage if >= "
                f"{N_FOR_VERDICT} no_benefit cells; else inconclusive; any numerical failure -> invalid"
            ),
            "verdict_B": verdict,
            "reference_endpoint": {
                "comparator": REFERENCE,
                **ref,
                "note": "reported, not part of verdict_B: exact transport needs the full C, which a "
                "diagonal-state SOAP cannot store",
            },
            "numerical_failures": failures,
        },
    }


# ----------------------------------------------------------------------------- driver


def strict_json(x):
    """Replace non-finite floats (unavailable summaries) by None so the output is strict JSON."""
    if isinstance(x, dict):
        return {k: strict_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [strict_json(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def dump_json(x) -> str:
    return json.dumps(strict_json(x), indent=2, allow_nan=False)


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


FIELDS = [
    "cell", "arm", "lr", "seed", "phase", "E_final", "E_logmean", "E_512", "E_1024", "E_2048",
    "E_3072", "f0", "status", "diverged", "fail_step", "fail_cause", "jump_refresh_med",
    "jump_other_med", "S_probe_med", "n_probe", "engaged_frac", "merges", "splits",
    "n_refresh_steps_2nd_half", "recon_L_pre_max", "recon_L_post_med", "recon_L_post_max",
    "orth_L_max", "recon_R_post_max", "orth_R_max", "wall_s",
]  # fmt: skip


def run(out: Path, workers: int, cell_filter: list[Cell] | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cs = cell_filter if cell_filter is not None else cells()
    tune_jobs = [
        (c, a, lr, s, "tune") for c, a, lr, s in itertools.product(cs, ARMS, LRS, TUNE_SEEDS)
    ]
    with Pool(workers) as pool:
        tune_rows = pool.map(run_one, tune_jobs, chunksize=8)
        lrs = choose_lr(tune_rows)
        eval_jobs = [
            (c, a, lrs[(c.key, a)], s, "eval") for c in cs for a in ARMS for s in EVAL_SEEDS
        ]
        eval_rows = pool.map(run_one, eval_jobs, chunksize=8)
    wall = time.time() - t0
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in tune_rows + eval_rows:
            w.writerow(r)
    result = analyse(eval_rows, lrs, tune_rows) if cell_filter is None else {"partial": True}
    prov = {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "numpy": np.__version__,
        "wall_seconds": wall,
        "cpu_seconds": float(sum(r["wall_s"] for r in tune_rows + eval_rows)),
        "workers": workers,
        "n_runs": len(tune_rows) + len(eval_rows),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
    }
    (out / "provenance.json").write_text(dump_json(prov))
    (out / "result.json").write_text(dump_json(result))
    if cell_filter is None:
        (out / "summary.md").write_text(render_md(result, prov))
    return result


def _md(x: str) -> str:
    return x.replace("|", "\\|")


def render_md(res: dict, prov: dict) -> str:
    dec = res["decision"]
    L = [
        "# E-4 · H03-P0 generator B",
        "",
        (
            f"commit {prov['commit']} dirty={prov['dirty']} wall {prov['wall_seconds']:.0f}s "
            f"cpu {prov['cpu_seconds']:.0f}s runs {prov['n_runs']}"
        ),
        "",
        f"**verdict_B: {dec['verdict_B']}** — predicted-cell classes {json.dumps(dec['classes'])}",
        "",
        f"Rule: {_md(dec['rule'])}",
        "",
        (
            f"Reference endpoint (share vs {REFERENCE}, not in verdict_B): "
            f"{_md(json.dumps({k: v for k, v in dec['reference_endpoint'].items() if k != 'note'}))}"
        ),
        "",
        f"Numerical failures: {len(dec['numerical_failures'])}",
        "",
        "## share vs other arms (gm ratio of E_final [95% CI]); engagement; class",
        "",
        (
            "| cell | pred | class | vs transport | vs align | vs full_ref | vs plain | vs eo_refresh "
            "| vs share_random | transport/plain | engaged |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def f(r: dict | None) -> str:
        return "n/a" if r is None else f"{r['gm_ratio']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"

    for key, c in res["cells"].items():
        v = c["vs"]
        eng = c["arms"]["share"]["engaged_frac"]
        L.append(
            f"| {_md(key)} | {'P' if c['predicted'] else ''} | {c.get('class') or ''} | "
            f"{f(v.get('transport'))} | {f(v.get('align'))} | {f(v.get('full_ref'))} | "
            f"{f(v.get('plain'))} | {f(v.get('eo_refresh'))} | {f(v.get('share_random'))} | "
            f"{f(c.get('transport_vs_plain'))} | {eng:.2f} |"
        )
    L += ["", "## per-arm E_final (geometric mean over 20 seeds), lr, divergences", ""]
    arms = list(ARMS)
    L.append("| cell | " + " | ".join(arms) + " |")
    L.append("|---|" + "---|" * len(arms))
    for key, c in res["cells"].items():
        vals = []
        for a in arms:
            x = c["arms"][a]
            edge = "*" if x["lr_at_grid_edge"] else ""
            div = f" div{x['diverged']}" if x["diverged"] else ""
            nf = f" NF{x['numerical_failures']}" if x["numerical_failures"] else ""
            vals.append(f"{x['E_final_gm']:.3g} ({c['lr'][a]:g}{edge}){div}{nf}")
        L.append(f"| {_md(key)} | " + " | ".join(vals) + " |")
    L += ["", "(* lr at the grid edge; divN finite divergences; NFN numerical failures)", ""]
    L += [
        "## refresh diagnostics (max post-alignment reconstruction residual / orthogonality error)",
        "",
    ]
    L.append("| cell | " + " | ".join(arms) + " |")
    L.append("|---|" + "---|" * len(arms))
    for key, c in res["cells"].items():
        vals = [
            f"{c['arms'][a]['recon_L_post_max']:.2g}/{c['arms'][a]['orth_L_max']:.1g}" for a in arms
        ]
        L.append(f"| {_md(key)} | " + " | ".join(vals) + " |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    res = run(a.out, a.workers)
    print(dump_json(res["decision"]))


if __name__ == "__main__":
    main()
