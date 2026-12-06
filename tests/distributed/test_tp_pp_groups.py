"""TP2 x PP2 must initialize the same subgroups in the same global order."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def _worker():
    import faulthandler
    import torch
    import torch.distributed as dist

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.distributed import parallel_state as state

    rank = int(os.environ["RANK"])
    faulthandler.dump_traceback_later(35, exit=True)
    state.init_distributed_environment(4, rank, rank, init_method="env://", timeout=20)
    state.initialize_model_parallel(2, 2, rank % 2, rank // 2)
    tp, pp = state.get_tp_group(), state.get_pp_group()
    assert tp.ranks == ([0, 1] if rank < 2 else [2, 3])
    assert pp.ranks == ([0, 2] if rank % 2 == 0 else [1, 3])
    value = torch.tensor([float(rank + 1)], device=f"cuda:{rank}")
    dist.all_reduce(value, group=tp.device_group)
    assert value.item() == (3 if rank < 2 else 7)
    if rank < 2:
        dist.send(value, group=pp.device_group, group_dst=1)
    else:
        received = torch.zeros_like(value)
        dist.recv(received, group=pp.device_group, group_src=0)
        assert received.item() == 3
    tp.barrier()
    pp.barrier()
    dist.barrier()
    print(f"TP2_PP2_PASS rank={rank}", flush=True)
    faulthandler.cancel_dump_traceback_later()
    state.destroy_model_parallel()
    state.destroy_distributed_environment()


def test_tp2_pp2_group_initialization_and_communication():
    import pytest
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        pytest.skip("requires four visible GPUs")
    env = os.environ.copy()
    env.setdefault("GLOO_SOCKET_IFNAME", "lo")
    result = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone",
         "--nproc-per-node=4", str(Path(__file__).resolve()), "--worker"],
        env=env, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("TP2_PP2_PASS rank=") == 4, result.stdout


if __name__ == "__main__" and "--worker" in sys.argv:
    _worker()
