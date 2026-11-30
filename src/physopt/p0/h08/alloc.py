"""H08-P0 allocation arm (E-0011, reported, not gated): four setting-B blocks under one persistent-rank budget.

Blocks: d = 64, omega_b in (0, 1e-4, 1e-3, 3e-3), one sigma per arm, K = 32, tiers r in {4, 8, 16, 32}
(rho 1/16 .. 1/2), budget sum r_b = 64 (all blocks at 16). Problem seeds of block b: seed + 1000 b.
Policies: uniform (fixed 16); random (from t = 512, at every decision point a uniformly drawn tier vector with
the same total); residual (1-feature logistic on e_now, same calibration data) and indicator (the frozen
5-feature model), both under the source § 2.2 controller: decisions every 128 steps from t = 512; a block whose
risk is > 0.5 at two consecutive decisions requests one tier up; a block whose risk is < 0.1 at four consecutive
decisions is down-eligible; a changed block waits >= 256 steps; requests are served in order of risk / added
rank, funded first from spare budget, then by moving down-eligible blocks (lowest risk first) one tier; an
unfundable request is rejected and logged (frees are not applied then). Rank changes happen at decision points
(refresh steps): the new basis comes from the current G and M is transported (lost history is not restored).
"""

from __future__ import annotations

import itertools

import numpy as np

from physopt.p0.h08 import analysis as A
from physopt.p0.h08 import core as C

D = 64
OMEGAS = (0.0, 1e-4, 1e-3, 3e-3)
TIERS = (4, 8, 16, 32)
R0 = 16
BUDGET = R0 * len(OMEGAS)
K = 32
UP_RISK, UP_N = 0.5, 2
DOWN_RISK, DOWN_N = 0.1, 4
COOLDOWN = 256
POLICIES = ("uniform", "random", "residual", "indicator")
FEASIBLE = [v for v in itertools.product(TIERS, repeat=len(OMEGAS)) if sum(v) == BUDGET]


def _features(run: C.BRun, t0: int, i: int) -> np.ndarray:
    res, dsk = run.tr["res"][i], run.tr["dsk"][i]
    e_now = res[t0 - 1]
    e_4 = float(np.mean([res[t0 - 1 - k * A.STEP] for k in range(4)]))
    ds = float(np.mean(dsk[t0 - A.STEP : t0]))
    r = int(run.ranks[i])
    return np.array([e_now, e_4, ds, np.log2(K), np.log2(r / D)])


class Controller:
    def __init__(self, n_blocks: int):
        self.hist: list[list[float]] = [[] for _ in range(n_blocks)]
        self.last_change = [-(10**9)] * n_blocks
        self.n_changes = 0
        self.n_rejected = 0
        self.n_requests = 0

    def decide(self, t0: int, ranks: list[int], risks: list[float]) -> list[int]:
        nb = len(ranks)
        for b in range(nb):
            self.hist[b].append(risks[b])
        ranks = list(ranks)
        ready = [t0 - self.last_change[b] >= COOLDOWN for b in range(nb)]
        up = [
            b
            for b in range(nb)
            if ready[b]
            and ranks[b] < TIERS[-1]
            and len(self.hist[b]) >= UP_N
            and all(r > UP_RISK for r in self.hist[b][-UP_N:])
        ]
        down = [
            b
            for b in range(nb)
            if ready[b]
            and ranks[b] > TIERS[0]
            and len(self.hist[b]) >= DOWN_N
            and all(r < DOWN_RISK for r in self.hist[b][-DOWN_N:])
        ]

        def nxt(r, s):
            return TIERS[TIERS.index(r) + s]

        up.sort(key=lambda b: -risks[b] / (nxt(ranks[b], 1) - ranks[b]))
        down.sort(key=lambda b: risks[b])
        changed = set()
        for b in up:
            self.n_requests += 1
            need = nxt(ranks[b], 1) - ranks[b]
            spare = BUDGET - sum(ranks)
            trial = list(ranks)
            freed = []
            for c in down:
                if spare >= need:
                    break
                if c in changed or c == b or trial[c] <= TIERS[0]:
                    continue
                spare += trial[c] - nxt(trial[c], -1)
                trial[c] = nxt(trial[c], -1)
                freed.append(c)
            if spare >= need:
                trial[b] = nxt(trial[b], 1)
                ranks = trial
                for c in freed + [b]:
                    changed.add(c)
                    self.last_change[c] = t0
                    self.n_changes += 1
                down = [c for c in down if c not in changed]
            else:
                self.n_rejected += 1
        assert sum(ranks) <= BUDGET
        return ranks


def run_alloc(
    policy: str, sigma: float, seeds, T: int, eta: float, beta: float, models: dict
) -> dict:
    """Run one policy over all seeds; return per-seed summaries (failure fraction, mean cos, loss ratio vs the
    full-momentum blocks, rank changes, rejected requests) and the per-block rank trace."""
    n = len(seeds)
    runs = []
    fulls = []
    for b, om in enumerate(OMEGAS):
        prob = C.make_problem(D, tuple(int(s) + 1000 * b for s in seeds), om, sigma)
        runs.append(C.BRun(prob, R0, K, eta, beta, T))
        fulls.append(C.BRun(prob, D, K, eta, beta, T))
    ctrls = [Controller(len(OMEGAS)) for _ in range(n)]
    arng = [np.random.default_rng([int(s), C.ST_ALLOC, D]) for s in seeds]
    for t in range(T):
        if t >= A.BURN and t % A.STEP == 0 and policy != "uniform":
            for i in range(n):
                ranks = [int(runs[b].ranks[i]) for b in range(len(OMEGAS))]
                if policy == "random":
                    new = list(FEASIBLE[arng[i].integers(len(FEASIBLE))])
                    ctrls[i].n_changes += sum(int(a != b) for a, b in zip(new, ranks))
                else:
                    if policy == "indicator":
                        risks = [
                            float(A.predict(models["indicator"], _features(runs[b], t, i)[None])[0])
                            for b in range(len(OMEGAS))
                        ]
                    else:
                        risks = [
                            float(
                                A.predict(models["residual"], _features(runs[b], t, i)[None, :1])[0]
                            )
                            for b in range(len(OMEGAS))
                        ]
                    new = ctrls[i].decide(t, ranks, risks)
                for b in range(len(OMEGAS)):
                    r = runs[b].ranks.copy()
                    r[i] = new[b]
                    runs[b].set_ranks(r)
        for b in range(len(OMEGAS)):
            runs[b].step(t)
            fulls[b].step(t)
    t0s = A.decision_points(T)
    out = {
        "fail": [],
        "cos": [],
        "loss_ratio": [],
        "n_changes": [],
        "n_rejected": [],
        "n_requests": [],
    }
    for i in range(n):
        fails, coss, lr = [], [], []
        for b in range(len(OMEGAS)):
            cw = np.array([runs[b].tr["cos"][i, t : t + A.WINDOW].mean() for t in t0s])
            fails.append(np.mean(cw < A.COS_THR))
            coss.append(cw.mean())
            lr.append(
                np.log(runs[b].tr["loss"][i, -1000:].mean() / fulls[b].tr["loss"][i, -1000:].mean())
            )
        out["fail"].append(float(np.mean(fails)))
        out["cos"].append(float(np.mean(coss)))
        out["loss_ratio"].append(float(np.exp(np.mean(lr))))
        c = ctrls[i]
        out["n_changes"].append(c.n_changes)
        out["n_rejected"].append(c.n_rejected)
        out["n_requests"].append(c.n_requests)
    out["rank_trace_seed0"] = [
        runs[b].tr["rank"][0, :: A.STEP].tolist() for b in range(len(OMEGAS))
    ]
    return out
