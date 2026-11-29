"""Two CPU processes, gloo backend, all_reduce sum."""

import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD = 2


def _worker(rank: int, init_file: str, out):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    try:
        t = torch.full((4,), float(rank + 1))
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        out.put((rank, t.tolist()))
    finally:
        dist.destroy_process_group()


def test_gloo_all_reduce():
    assert dist.is_available() and dist.is_gloo_available()
    ctx = mp.get_context("spawn")
    out = ctx.SimpleQueue()
    with tempfile.TemporaryDirectory() as d:
        procs = [ctx.Process(target=_worker, args=(r, f"{d}/rdzv", out)) for r in range(WORLD)]
        for p in procs:
            p.start()
        results = dict(out.get() for _ in range(WORLD))
        for p in procs:
            p.join(timeout=60)
            assert p.exitcode == 0
    expected = [float(sum(range(1, WORLD + 1)))] * 4  # 1 + 2 = 3
    assert results == {0: expected, 1: expected}
