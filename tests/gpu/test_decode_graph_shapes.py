"""Decode graph replay must preserve the eager model's batch shape and values."""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.compute.batch import Batch
from src.compute.cuda_graph import CUDAGraphRunner
from src.compute.model_runner import ModelRunner
from src.data.batch import SeqSchedule

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


@pytest.fixture(autouse=True)
def distributed_context(tmp_path):
    from src.distributed import (init_distributed_environment, initialize_model_parallel,
                                 destroy_model_parallel, destroy_distributed_environment)
    init_distributed_environment(world_size=1, rank=0, local_rank=0,
                                 init_method=f"file://{tmp_path / 'rendezvous'}")
    initialize_model_parallel(1, 1, 0, 0)
    yield
    destroy_model_parallel()
    destroy_distributed_environment()


class RouterModel:
    """Real BF16 GEMM with Qwen3 MoE router dimensions; no large model needed."""

    def __init__(self):
        torch.manual_seed(73)
        self.inputs = torch.randn(64, 2048, device="cuda", dtype=torch.bfloat16)
        self.weight = torch.randn(128, 2048, device="cuda", dtype=torch.bfloat16) * .02
        self.shapes = []

    def __call__(self, ids, positions, attn, intermediate):
        self.shapes.append(ids.numel())
        return F.linear(self.inputs[ids], self.weight)


def runner_for(model, max_bs, *, allow_padding=False):
    runner = ModelRunner.__new__(ModelRunner)
    runner.max_bs = max_bs
    runner.device = torch.device("cuda:0")
    runner.is_first_pp = runner.is_last_pp = True
    runner._meta = None  # This test model does not access KV/attention metadata.
    runner.model = model
    runner.batch = Batch(max_bs=max_bs, max_tokens=64, max_blocks=1,
                         vocab_size=64, device=runner.device, block_size=256)
    runner._decode_out = torch.empty(max_bs, 128, device="cuda", dtype=torch.bfloat16)
    runner._sample_logits = lambda hidden, bs: hidden.clone()
    runner.cuda_graph_runner = CUDAGraphRunner(CUDAGraphRunner.make_bs_list(max_bs, allow_padding=allow_padding), runner.device, allow_padding=allow_padding)
    runner.cuda_graph_runner.capture(runner._decode_body)
    model.shapes.clear()
    return runner


@torch.inference_mode()
@pytest.mark.parametrize("max_bs", [16, 33])
def test_decode_graph_matches_eager_across_batch_transitions(max_bs):
    model = RouterModel()
    runner = runner_for(model, max_bs)
    sizes = [1, 3, 4, 5, 6, 7, 8, 9, 15, 16, 7, 3]
    if max_bs > 16:
        sizes += [17, 31, 32, 33, 17, 5]
    try:
        for repeat in range(2):
            for bs in sizes:
                ids = (torch.arange(bs, device="cuda") + repeat).to(torch.int64)
                expected = F.linear(model.inputs[ids], model.weight)
                seqs = [SeqSchedule(seq_id=i, block_table=[i], num_cached_tokens=10 + repeat,
                                    token_ids=[i + repeat]) for i in range(bs)]
                actual = runner._run_decode(seqs)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0,
                                           msg=lambda msg: f"batch={bs}, repeat={repeat}: {msg}")
        # Common small sizes should still use graphs, not disable acceleration.
        assert not any(size <= 16 for size in model.shapes)
        if max_bs > 16:
            assert 17 in model.shapes and 31 in model.shapes
    finally:
        runner.cuda_graph_runner.destroy()


@torch.inference_mode()
def test_debug_trace_reports_exact_graph_and_eager_fallback():
    from debug_pp2_compile_cg import trace_compute

    logs = []
    model = RouterModel()
    runner = runner_for(model, 33)
    try:
        with trace_compute(log=lambda message, **kwargs: logs.append(message)):
            for bs in [5, 17]:
                seqs = [SeqSchedule(seq_id=i, block_table=[i], num_cached_tokens=10,
                                    token_ids=[i]) for i in range(bs)]
                actual = runner._run_decode(seqs)
                expected = F.linear(model.inputs[:bs], model.weight)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert any("requests=5, captured batch=5" in line for line in logs)
        assert any("requests=17, path=eager" in line for line in logs)
        assert not any("replay: requests=17" in line for line in logs)
    finally:
        runner.cuda_graph_runner.destroy()


@torch.inference_mode()
def test_fixed_router_replays_padded_graphs():
    from src.moe.block import RouterLinear

    class FixedRouterModel(RouterModel):
        def __init__(self):
            super().__init__()
            self.gate = RouterLinear(2048, 128).to(device="cuda", dtype=torch.bfloat16)
            self.gate.weight_loader(self.gate.weight, self.weight)

        def __call__(self, ids, positions, attn, intermediate):
            self.shapes.append(ids.numel())
            return self.gate(self.inputs[ids])

    model = FixedRouterModel()
    runner = runner_for(model, 33, allow_padding=True)
    try:
        for bs in [3, 5, 7, 9, 15, 16, 17, 31, 32, 33, 5]:
            seqs = [SeqSchedule(seq_id=i, block_table=[i], num_cached_tokens=10,
                                token_ids=[i]) for i in range(bs)]
            actual = runner._run_decode(seqs)
            expected = model.gate(model.inputs[:bs])
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert not model.shapes  # Every decode used graph replay, including padding.
        assert runner.cuda_graph_runner._pad_bs(5) == 8
        assert runner.cuda_graph_runner._pad_bs(17) == 32
    finally:
        runner.cuda_graph_runner.destroy()
