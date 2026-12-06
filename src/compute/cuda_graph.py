from __future__ import annotations

from bisect import bisect_left
from typing import Any, Callable

import torch

from ..distributed import graph_capture


class CUDAGraphRunner:
    def __init__(self, bs_list: list[int], device: torch.device, *, allow_padding: bool = False):
        self.device = device
        self.allow_padding = allow_padding
        self.bs_list = sorted(bs_list)
        # 默认保持实际形状；仅对算子已约束归约顺序的模型允许向上补齐。
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.outputs: dict[int, Any] = {}
        self._graph_pool = None

    def capture(self, body: Callable[[int], Any]) -> None:
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        for bs in sorted(self.bs_list, reverse=True):
            # 大档先捕获以共享后续图池；各 rank warmup/捕获顺序必须一致。
            body(bs)  # warmup：初始化算子与 NCCL 集合通信顺序
            graph = torch.cuda.CUDAGraph()
            with graph_capture(self.device):
                with torch.cuda.graph(graph, pool=self._graph_pool):
                    self.outputs[bs] = body(bs)
                    # 捕获的是本地模型前向；PP 发送/接收安排在 replay 两侧，不录进图。
            if self._graph_pool is None:
                self._graph_pool = graph.pool()
            self.graphs[bs] = graph
        torch.cuda.synchronize(self.device)

    def can_replay(self, bs: int) -> bool:
        if bs <= 0:
            return False
        if self.allow_padding:
            return bool(self.bs_list) and bs <= self.bs_list[-1]
        return bs in self.graphs

    def _pad_bs(self, bs: int) -> int:
        if not self.allow_padding:
            return bs
        index = bisect_left(self.bs_list, bs)
        if bs <= 0 or index == len(self.bs_list):
            raise ValueError(f"batch {bs} is outside captured sizes {self.bs_list}")
        return self.bs_list[index]

    def replay(self, bs: int) -> tuple[Any, int]:
        pbs = self._pad_bs(bs)
        self.graphs[pbs].replay()
        return self.outputs[pbs], pbs

    def destroy(self) -> None:
        self.graphs.clear()
        self.outputs.clear()
        self._graph_pool = None

    @staticmethod
    def make_bs_list(max_bs: int, *, allow_padding: bool = False) -> list[int]:
        # Exact mode captures common small batches and falls back for missing
        # sizes. Validated padding mode uses fewer, coarser graph sizes.
        bs = ([1, 2, 4, 8] + list(range(16, max_bs + 1, 16)) if allow_padding else
              list(range(1, min(max_bs, 16) + 1)) + list(range(32, max_bs + 1, 16)))
        bs = [b for b in bs if b <= max_bs]
        if max_bs not in bs:
            bs.append(max_bs)
        return bs
