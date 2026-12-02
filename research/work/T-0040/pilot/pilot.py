"""T-0040 dev pilot (trial, not evidence): R4-equivalent prefix with dev evaluations, then base forks.

Purpose (research/work/T-0040/plan.md, stage S0): B-domain repetition/overfitting under v1, the size of the
fast-vs-slow switching gap, a V_target for the time-to-target metric (H06 doc section 5: fixed by an
independent pilot), and L4 throughput. Uses only train and dev splits. No method arm.

  prefix:  python pilot.py prefix --out DIR            (r4.yaml, 6103 steps, evals every 610 steps)
  fork:    python pilot.py fork --out DIR --parent CKPT --width 0.1|0.6 [--lr 3e-4] [--perturb-at STEP]

The fork re-warms: 5% token warmup to the peak, cosine to 10% over the fork's 50M tokens. lambda follows
the doc formula lambda_w(u) = 0.2 + 0.6 clip((u - (1 - w)/2)/w, 0, 1), u_t = (t - 0.5)/T; the Runner's
domain weights are set to (1 - lambda_t, lambda_t) before each step (A = text id 0, B = code id 1).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from physopt.data.dataset import SequenceDataset, iter_eval_batches
from physopt.experiments import assemble
from physopt.experiments.driver import SOURCE_FACTORIES, runner_config, seed_rank
from physopt.experiments import models as model_registry
from physopt.experiments.runspec import RunSpec, load_runspec
from physopt.models.spec import ModelMode, model_mode
from physopt.runtime.checkpoint import load_checkpoint, read_manifest, save_checkpoint
from physopt.runtime.clock import CosineSchedule
from physopt.runtime.dist import DistEnv, apply_determinism
from physopt.runtime.runner import masked_sum, token_nll

R4 = "src/physopt/configs/p1_prefix/r4.yaml"
MANIFEST = "src/physopt/configs/data/v1.json"
FORK_TOKENS = 50_000_000
TOKENS_PER_STEP = 16_384


class ShiftedSchedule:
    def __init__(self, inner: CosineSchedule, t0: int):
        self.inner, self.t0 = inner, t0

    def lr(self, committed: int) -> float:
        return self.inner.lr(committed - self.t0)

    def to_tensors(self):  # pragma: no cover - forks are not checkpointed in the pilot
        return self.inner.to_tensors()


def lam(t: int, T: int, w: float) -> float:
    u = (t - 0.5) / T
    x = (u - (1.0 - w) / 2.0) / w
    return 0.2 + 0.6 * min(max(x, 0.0), 1.0)


def build(spec: RunSpec, env: DistEnv):
    seed_rank(spec.experiment.seed, env.rank)
    info = model_registry.model_info(spec.model.name)
    adapter = assemble.build_adapter(spec, seed=spec.experiment.seed, device=env.device)
    source = SOURCE_FACTORIES[spec.data.kind](spec, info.vocab)
    opt = assemble.build_optimizer_for(spec, adapter, env)
    return assemble.build_runner(spec, env, adapter, source, opt, runner_config(spec)).runner


class Evaluator:
    def __init__(self, device, manifest=MANIFEST):
        self.device = device
        MANIFEST = manifest  # noqa: N806 - local override of the default
        self.sets = {
            "dev_A": (SequenceDataset.open(domain="text", split="dev", seq_len=1024, manifest=MANIFEST), None),
            "dev_B": (SequenceDataset.open(domain="code", split="dev", seq_len=1024, manifest=MANIFEST), None),
            "trainsub_A": (SequenceDataset.open(domain="text", split="train", seq_len=1024, manifest=MANIFEST), 256),
            "trainsub_B": (SequenceDataset.open(domain="code", split="train", seq_len=1024, manifest=MANIFEST), 256),
        }

    @torch.no_grad()
    def __call__(self, runner) -> dict[str, float]:
        model = runner.adapter.logits_module()
        was = runner.adapter.model.training
        runner.adapter.model.eval()
        out = {}
        t0 = time.perf_counter()
        try:
            with model_mode(ModelMode.EVAL):
                for name, (ds, k) in self.sets.items():
                    k = ds.n_sequences if k is None else k
                    s, n = 0.0, 0
                    for b in iter_eval_batches(ds, k, 16):
                        x = torch.from_numpy(b["input_ids"].astype("int64")).to(self.device)
                        y = torch.from_numpy(b["targets"].astype("int64")).to(self.device)
                        m = torch.from_numpy(b["loss_mask"]).to(self.device)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            logits = model(x)
                        s += float(masked_sum(token_nll(logits, y), m))
                        n += int(m.sum())
                    out[name] = s / n
        finally:
            runner.adapter.model.train(was)
        out["V_end"] = 0.2 * out["dev_A"] + 0.8 * out["dev_B"]
        out["eval_s"] = time.perf_counter() - t0
        return out


def log_line(f, rec):
    f.write(json.dumps(rec) + "\n")
    f.flush()


def prefix(args):
    env = DistEnv(device=torch.device("cuda"))
    spec = load_runspec(args.config)
    apply_determinism(spec.runtime.deterministic)
    runner = build(spec, env)
    ev = Evaluator(env.device, spec.data.manifest)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    steps = args.max_steps or spec.protocol.steps
    every = args.eval_every
    t_start = time.perf_counter()
    train_s = 0.0
    with open(out / "log.jsonl", "w") as f:
        log_line(f, {"kind": "eval", "step": 0, "tokens": 0, **ev(runner)})
        for step in range(1, steps + 1):
            t0 = time.perf_counter()
            r = runner.train_step()
            train_s += time.perf_counter() - t0
            if not r.accepted:
                raise RuntimeError(f"step {step} rejected: {r.reason}")
            if step % 10 == 0:
                log_line(f, {"kind": "train", "step": step, "loss": r.loss, "dom": list(r.domain_mean_nll),
                             "lr": r.lr, "gn": r.grad_norm, "train_s": train_s})
            if step % every == 0 or step == steps:
                log_line(f, {"kind": "eval", "step": step, "tokens": runner.clock.committed_main_tokens,
                             "train_s": train_s, "wall_s": time.perf_counter() - t_start, **ev(runner)})
    save_checkpoint(runner, out / "ckpt", runspec=spec.to_dict(), runspec_digest=spec.digest())


def fork(args):
    env = DistEnv(device=torch.device("cuda"))
    parent = Path(args.parent)
    spec = RunSpec.from_dict(read_manifest(parent)["runspec"])
    apply_determinism(spec.runtime.deterministic)
    runner = build(spec, env)
    load_checkpoint(runner, parent, expected_runspec_digest=spec.digest())
    t0_tokens = runner.clock.committed_main_tokens
    runner.schedule = ShiftedSchedule(CosineSchedule(args.lr, FORK_TOKENS, 0.05, 0.1), t0_tokens)
    T = FORK_TOKENS // TOKENS_PER_STEP
    T_run = args.max_steps or T
    ev = Evaluator(env.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    every = args.eval_every
    t_start = time.perf_counter()
    train_s = 0.0
    meta = {"width": args.width, "lr": args.lr, "T": T, "parent": str(parent), "t0_tokens": t0_tokens,
            "perturb_at": args.perturb_at, "perturb_rel": args.perturb_rel}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    with open(out / "log.jsonl", "w") as f:
        log_line(f, {"kind": "eval", "step": 0, "tokens": 0, "lam": lam(1, T, args.width), **ev(runner)})
        for t in range(1, T_run + 1):
            if args.perturb_at is not None and t == args.perturb_at:
                p = runner.adapter.parameter(args.perturb_param)
                g = torch.Generator(device=p.device).manual_seed(12345)
                noise = torch.randn(p.shape, generator=g, device=p.device, dtype=p.dtype)
                with torch.no_grad():
                    p.add_(noise * (args.perturb_rel * p.norm() / noise.norm()))
            lt = lam(t, T, args.width)
            runner.config.domain_loss_weights = (1.0 - lt, lt)
            t0 = time.perf_counter()
            r = runner.train_step()
            train_s += time.perf_counter() - t0
            if not r.accepted:
                raise RuntimeError(f"step {t} rejected: {r.reason}")
            if t % 10 == 0:
                log_line(f, {"kind": "train", "step": t, "lam": lt, "loss": r.loss, "dom": list(r.domain_mean_nll),
                             "lr": r.lr, "gn": r.grad_norm, "train_s": train_s})
            if t % every == 0 or t == T_run:
                log_line(f, {"kind": "eval", "step": t, "tokens": runner.clock.committed_main_tokens - t0_tokens,
                             "lam": lt, "train_s": train_s, "wall_s": time.perf_counter() - t_start, **ev(runner)})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prefix")
    a.add_argument("--out", required=True)
    a.add_argument("--eval-every", type=int, default=610)
    a.add_argument("--max-steps", type=int, default=None)
    a.add_argument("--config", default=R4)
    b = sub.add_parser("fork")
    b.add_argument("--out", required=True)
    b.add_argument("--parent", required=True)
    b.add_argument("--width", type=float, required=True)
    b.add_argument("--lr", type=float, default=3e-4)
    b.add_argument("--eval-every", type=int, default=305)
    b.add_argument("--max-steps", type=int, default=None)
    b.add_argument("--perturb-at", type=int, default=None)
    b.add_argument("--perturb-rel", type=float, default=1e-3)
    b.add_argument("--perturb-param", default="")
    args = ap.parse_args()
    {"prefix": prefix, "fork": fork}[args.cmd](args)


if __name__ == "__main__":
    main()
