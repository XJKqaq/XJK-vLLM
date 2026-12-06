"""Sparse MoE block: gate → route → fused experts → optional shared + AR."""

from __future__ import annotations


# N=展平 token 数，H=隐藏维度，E=专家数，K=每 token 专家数。
# S=共享专家完整中间维度；本地 S_l 在 TP 下为 S/TP大小，EP 下为 S。
import torch
import torch.nn.functional as F
from torch import nn

from ..compute.layers import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    SiluAndMul,
)
from ..distributed import get_tp_group, tensor_model_parallel_all_reduce
from .experts import Experts
from .kernels.routing import fused_route
from .kernels.router_projection import router_projection
from .parallel import MoEParallelConfig


# 对路由分数做 softmax 并选出 Top-K 专家，按配置重新归一化选中权重。
def route_experts(
    router_logits: torch.Tensor,
    top_k: int,
    *,
    norm_topk_prob: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Qwen3 的 E=128、Top-8 CUDA 路由默认融合；其它配置沿用通用路径。
    if (
        router_logits.is_cuda
        and router_logits.ndim == 2
        and router_logits.shape[1] == 128
        and top_k == 8
        and router_logits.dtype in (torch.bfloat16, torch.float32)
        and router_logits.stride(1) == 1
    ):
        return fused_route(router_logits, top_k, norm_topk_prob=norm_topk_prob)
    # logits/scores [N,E]；FP32 softmax 后取 Top-K，权重/全局专家号均为 [N,K]。
    scores = F.softmax(router_logits, dim=-1, dtype=torch.float32)
    topk_weights, topk_ids = torch.topk(scores, top_k, dim=-1)
    if norm_topk_prob:
        # 分母 [N,1] 沿 K 广播，仅将选中的 K 个概率重新归一化。
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
    return topk_weights.to(router_logits.dtype), topk_ids


class RouterLinear(ReplicatedLinear):
    """Preserve the gate.weight loader while fixing Qwen3 BF16 dot order."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (x.is_cuda and x.dtype == self.weight.dtype == torch.bfloat16
                and x.ndim == 2 and x.shape[1] == 2048
                and self.weight.shape == (128, 2048) and self.bias is None
                and x.stride(1) == self.weight.stride(1) == 1):
            return router_projection(x, self.weight)
        return super().forward(x)


class SparseMoeBlock(nn.Module):
    # 创建路由器、本地专家和可选共享专家，保存并行与路由配置。
    def __init__(self, config, parallel: MoEParallelConfig) -> None:
        super().__init__()
        self.parallel = parallel
        hidden = config.hidden_size
        self.num_experts = int(config.num_experts)
        self.top_k = int(config.num_experts_per_tok)
        self.norm_topk_prob = bool(getattr(config, "norm_topk_prob", False))
        self.use_ep = parallel.use_ep

        # Router 权重 [E,H] 在各 rank 完整复制，相同输入可独立得到相同路由。
        self.gate = RouterLinear(hidden, self.num_experts, bias=False)
        self.experts = Experts(
            self.num_experts,
            hidden,
            int(config.moe_intermediate_size),
            parallel,
        )
        self._init_shared_expert(config, hidden)

    # 按配置创建共享专家及其门控；EP 下完整复制，TP 下切分中间维。
    def _init_shared_expert(self, config, hidden: int) -> None:
        shared_inter = int(getattr(config, "shared_expert_intermediate_size", 0) or 0)
        if shared_inter <= 0:
            self.shared_expert_gate = None
            self.shared_expert_gate_up = None
            self.shared_expert_down = None
            self.shared_activation = None
            return
        # EP 完整复制共享专家；普通 TP 则切分其中间维度。
        shard_tp = 1 if self.use_ep else None
        self.shared_expert_gate = ReplicatedLinear(hidden, 1, bias=False) #控制共享专家输出强度
        # 共享分支权重：标量门控 [1,H]，gate_up [2*S_l,H]，down [H,S_l]。
        self.shared_expert_gate_up = MergedColumnParallelLinear(
            hidden, [shared_inter] * 2, bias=False, tp_size=shard_tp
        )
        self.shared_expert_down = RowParallelLinear(
            shared_inter,
            hidden,
            bias=False,
            # 共享分支先保留局部结果，在 forward 中统一安排归约。
            reduce_results=False,
            tp_size=shard_tp,
            input_is_parallel=not self.use_ep,
        )
        self.shared_activation = SiluAndMul()

    # 计算共享专家的 SwiGLU 输出，再乘以 sigmoid 标量门控。
    def _shared_expert(self, hidden: torch.Tensor) -> torch.Tensor:
        assert self.shared_expert_gate_up is not None
        assert self.shared_expert_down is not None
        assert self.shared_activation is not None
        assert self.shared_expert_gate is not None
        # hidden [N,H] → gate_up [N,2*S_l] → SwiGLU [N,S_l] → shared [N,H]。
        shared = self.shared_expert_down(
            self.shared_activation(self.shared_expert_gate_up(hidden))
        )
        # sigmoid 门值 [N,1] 沿 H 广播，控制共享输出强度。
        return F.sigmoid(self.shared_expert_gate(hidden)) * shared

    # 完成路由、专家计算、共享分支合并及跨 rank 归约，恢复输入形状。
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        # 输入 [...,H] 展平为 [N,H]，N 为所有前导维的乘积。
        hidden = hidden_states.view(-1, orig_shape[-1])
        topk_weights, topk_ids = route_experts(
            self.gate(hidden), self.top_k, norm_topk_prob=self.norm_topk_prob
        )
        # 加权专家和 out [N,H]：TP 为中间维分片的贡献，EP 为本地专家的贡献。
        out = self.experts(hidden, topk_ids, topk_weights)
        # EP 仍复用原 TP 通信组求和；此实现按专家屏蔽路由，不做 token All-to-All。
        need_ar = get_tp_group().size > 1
        if self.use_ep:
            if need_ar:
                out = tensor_model_parallel_all_reduce(out)
            if self.shared_expert_gate_up is not None:
                # EP 共享输出已完整复制，须在归约后加，避免重复累加。
                out = out + self._shared_expert(hidden)
        else:
            if self.shared_expert_gate_up is not None:
                # TP 共享输出也是局部分片，与路由输出合并后只归约一次。
                out = out + self._shared_expert(hidden)
            if need_ar:
                out = tensor_model_parallel_all_reduce(out)
        return out.view(orig_shape)
