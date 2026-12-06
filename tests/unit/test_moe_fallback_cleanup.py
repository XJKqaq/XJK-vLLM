"""CPU regressions for MoE fallback and cleanup after a worker failure."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.control.executor import MultiprocExecutor
from src.moe.kernels import cuda


class MoeFallbackTests(unittest.TestCase):
    def tearDown(self):
        cuda.clear_state()

    def test_sum_fallback_matches_weighted_expert_outputs_and_reuses_buffer(self):
        # Input is the already weighted output of each selected expert.
        mid = torch.arange(48, dtype=torch.float32).reshape(6, 8)
        expected = torch.stack((mid[:3].sum(0), mid[3:].sum(0)))
        result = cuda.moe_sum(mid, M=2, top_k=3)
        torch.testing.assert_close(result, expected)
        output_address = result.data_ptr()
        second = cuda.moe_sum(mid + 1, M=2, top_k=3)
        self.assertEqual(second.data_ptr(), output_address)
        torch.testing.assert_close(second, expected + 3)


class ExecutorCleanupTests(unittest.TestCase):
    def make_executor(self):
        executor = MultiprocExecutor.__new__(MultiprocExecutor)
        executor._owns_workers = True
        executor._procs = []
        executor.worker = Mock()
        executor.kv = object()
        executor.shutdown = Mock()
        return executor

    def test_failed_forward_does_not_broadcast_to_workers_that_have_left_loop(self):
        executor = self.make_executor()
        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            try:
                raise RuntimeError("forward failed")
            finally:
                executor.destroy()
        executor.shutdown.assert_not_called()
        executor.worker.destroy_environment.assert_called_once()
        self.assertIsNone(executor.kv)

    def test_normal_exit_still_notifies_workers(self):
        executor = self.make_executor()
        executor.destroy()
        executor.shutdown.assert_called_once()
        executor.worker.destroy_environment.assert_called_once()


if __name__ == "__main__":
    unittest.main()
