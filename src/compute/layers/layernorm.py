from __future__ import annotations

import torch
from torch import nn

from .ops import fused_add_rmsnorm as _fused_add_rmsnorm
from .ops import rmsnorm as _rmsnorm


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        # x/residual 同形 [...,H]；首次无 residual 时保留原 x 供下一层融合残差。
        if residual is None:
            return _rmsnorm(x, self.weight, self.eps), x
        _fused_add_rmsnorm(x, residual, self.weight, self.eps)
        # flashinfer 原地更新 x 为 norm 输出、residual 为累加结果；PP 必须同时传两者。
        return x, residual
