"""Compiler policy should retain mode settings while preserving ATen GEMM."""
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.compute.model_runner import ModelRunner


def test_prefill_compile_uses_local_aten_options():
    # Stop at the compile call: no device or model weights are needed to verify
    # the exact per-call options used by the real builder.
    runner = ModelRunner.__new__(ModelRunner)
    runner.config = SimpleNamespace(compile_dynamic=False)
    runner._resolve_compile_mode = lambda: "max-autotune-no-cudagraphs"
    class Captured(Exception):
        pass
    calls = []
    def capture(fn, **kwargs):
        calls.append(kwargs)
        raise Captured
    before = torch._inductor.config.max_autotune_gemm_backends
    with patch.object(torch, 'compile', capture):
        try:
            runner._build_compiled_prefill()
        except Captured:
            pass
    assert len(calls) == 1
    opts = calls[0].get('options', {})
    assert opts.get('max_autotune_gemm_backends') == 'ATEN'
    assert opts['max_autotune'] is True
    assert opts['coordinate_descent_tuning'] is True
    assert not opts.get('triton.cudagraphs', False)
    assert calls[0]['dynamic'] is False
    assert 'mode' not in calls[0]  # torch.compile rejects simultaneous mode/options.
    assert torch._inductor.config.max_autotune_gemm_backends == before
