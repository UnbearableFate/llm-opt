"""Trial wrapper (T-0040 pilot, not evidence): run an H06-P1 arm with a one-off relative Gaussian
perturbation of one parameter just before fork step AT. Used once, for the paired noise floor n̂.

  python pert.py AT REL SEED -- <h06_p1 CLI arguments, e.g. run --config ... --parent ... --out ...>
"""

import sys

import torch

from physopt.experiments import h06_p1

BLOCK = "model.layers.3.mlp.up_proj.weight"


def main() -> None:
    sep = sys.argv.index("--")
    at, rel, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
    sys.argv = [sys.argv[0], *sys.argv[sep + 1 :]]
    original = h06_p1.make_runner

    def patched(spec, env):
        runner = original(spec, env)
        step = runner.train_step
        done = {"flag": False}

        def train_step():
            if not done["flag"] and runner.fork_step + 1 == at:
                p = runner.adapter.parameter(BLOCK)
                g = torch.Generator(device=p.device).manual_seed(seed)
                noise = torch.randn(p.shape, generator=g, device=p.device, dtype=p.dtype)
                with torch.no_grad():
                    p.add_(noise * (rel * p.norm() / noise.norm()))
                done["flag"] = True
                print(f"perturbed {BLOCK} before fork step {at} (rel {rel})", flush=True)
            return step()

        runner.train_step = train_step
        return runner

    h06_p1.make_runner = patched
    h06_p1.main()


if __name__ == "__main__":
    main()
