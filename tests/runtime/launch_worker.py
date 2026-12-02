"""Worker script started by ``torchrun`` / ``mpirun`` in test_launchers.py: a 2-rank tiny training.

Usage: launch_worker.py OUT.json. Rank 0 writes the loss history and the digests of the final state.
"""

import json
import sys

import rt_helpers

from physopt.runtime.dist import init_dist


def main() -> None:
    out = sys.argv[1]
    env = init_dist("cpu")  # topology, rendezvous and backend come from the launcher's environment
    runner = rt_helpers.make_runner(env, mb=2)
    losses = [runner.train_step().loss for _ in range(10)]
    digests = rt_helpers.state_digests(runner)
    gathered = env.all_gather_object(digests["clock"])
    if env.is_main:
        with open(out, "w") as f:
            json.dump(
                {
                    "describe": env.describe(),
                    "losses": losses,
                    "digests": {k: v for k, v in digests.items() if k != "describe"},
                    "ranks_agree": all(g == gathered[0] for g in gathered),
                    "ddp": runner.ddp is not None,
                    "mesh": list(env.mesh.mesh_dim_names),
                },
                f,
            )
    env.barrier()
    env.close()


if __name__ == "__main__":
    main()
