from __future__ import annotations
import torch
from torch import nn


class SiluAndMul(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 融合 gate/up 的局部输入 [T,2I_local]，输出 silu(gate)*up [T,I_local]。
        return torch.ops.vllm.silu_and_mul(x)
