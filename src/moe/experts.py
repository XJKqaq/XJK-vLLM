"""Experts weights, EP map, and fused forward."""

from __future__ import annotations

# M=token 数，K=每 token 专家数，H=隐藏维度，E/I=全局专家数/中间维度。
# e=E/ep_size，i=I/tp_size；EP 切专家，TP 切每个专家的中间维度。
import torch
from torch import nn

from ..distributed import divide, ensure_divisibility
from .fused import fused_moe_forward
from .parallel import MoEParallelConfig


# 计算当前 EP rank 持有的连续全局专家编号区间 [start,end)。
def local_expert_range(num_experts: int, ep_size: int, ep_rank: int) -> tuple[int, int]:
    n_local = divide(num_experts, ep_size)
    start = ep_rank * n_local
    return start, start + n_local


# 建立全局到本地专家号的映射，远端专家标为 -1。
def make_expert_map(
    num_experts: int,
    ep_size: int,
    ep_rank: int,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.int32,
) -> torch.Tensor:
    """``map[global_id] = local_id``; remote experts are ``-1``."""
    # mapping 为整数 [E]。
    mapping = torch.full((num_experts,), -1, dtype=dtype, device=device)
    start, end = local_expert_range(num_experts, ep_size, ep_rank)
    mapping[start:end] = torch.arange(end - start, dtype=dtype, device=device)
    return mapping


# 将 HF 融合权重的 [gate,up] 顺序调整为内部使用的 [up,gate]。
def _hf_gate_up_to_cutlass(w13_hf: torch.Tensor) -> torch.Tensor:
    # w13_hf 和返回权重均为 [E,2I,H]。
    gate, up = w13_hf.chunk(2, dim=1)
    return torch.cat([up, gate], dim=1)


# 根据投影名返回 w13 中 up 或 gate 对应的半区切片。
def _w13_slice(weight_name: str, intermediate_size: int) -> slice:
    if weight_name.endswith(("up_proj.weight", "w3")):
        return slice(0, intermediate_size)
    if weight_name.endswith(("gate_proj.weight", "w1")):
        return slice(intermediate_size, 2 * intermediate_size)
    raise ValueError(f"unknown gate/up weight: {weight_name}")


# 校验三维融合权重形状，必要时交换最后两维以统一布局。
def _normalize_fused_weight(
    loaded: torch.Tensor,
    expected_shape: tuple[int, int, int],
    name: str,
) -> torch.Tensor:
    # 融合源权重只兼容标准布局及最后两维互换，不做任意 reshape。
    assert loaded.ndim == 3, f"{name} must be 3D, got {tuple(loaded.shape)}"
    if loaded.shape == expected_shape:
        return loaded
    transposed = (expected_shape[0], expected_shape[2], expected_shape[1])
    if loaded.shape == transposed:
        loaded = loaded.transpose(1, 2).contiguous()
    assert loaded.shape == expected_shape, (
        f"{name} shape {tuple(loaded.shape)} != {expected_shape}"
    )
    return loaded


class Experts(nn.Module):
    # 分配本地专家的 TP 权重分片，绑定加载器并建立 EP 专家映射。
    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        parallel: MoEParallelConfig,
    ) -> None:
        super().__init__()
        ensure_divisibility(intermediate_size, parallel.tp_size)
        ensure_divisibility(num_experts, parallel.ep_size)
        self.global_num_experts = num_experts
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.tp_size = parallel.tp_size
        self.tp_rank = parallel.tp_rank
        self.ep_size = parallel.ep_size
        self.ep_rank = parallel.ep_rank
        self.fused_backend = parallel.fused_backend
        self.expert_start, self.expert_end = local_expert_range(
            num_experts, parallel.ep_size, parallel.ep_rank
        )
        self.num_experts = self.expert_end - self.expert_start
        self.intermediate_size_per_partition = divide(intermediate_size, parallel.tp_size)
        i = self.intermediate_size_per_partition
        # 本地权重：w13 [e,2i,H]（[up,gate]），w2 [e,H,i]；必须完整加载后再前向。
        self.w13_weight = nn.Parameter(
            torch.empty(self.num_experts, 2 * i, hidden_size)
        )
        self.w2_weight = nn.Parameter(torch.empty(self.num_experts, hidden_size, i))
        setattr(self.w13_weight, "weight_loader", self.weight_loader_w13)
        setattr(self.w2_weight, "weight_loader", self.weight_loader_w2)
        # expert_map 为整数 [E]，可随模型搬到 GPU；由配置生成，不存入 checkpoint。
        self.register_buffer(
            "expert_map",
            make_expert_map(
                num_experts,
                parallel.ep_size,
                parallel.ep_rank,
                device=torch.device("cpu"),
            ),
            persistent=False,
        )

    # 将全局专家号转换为本地编号，非本 rank 专家返回 None。
    def _local_id(self, expert_id: int) -> int | None:
        if expert_id < self.expert_start or expert_id >= self.expert_end:
            return None
        return expert_id - self.expert_start

    # 加载单个本地专家的 gate/up 权重，截取 TP 分片并写入对应半区。
    def weight_loader_w13(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        expert_id: int,
    ) -> None:
        local = self._local_id(expert_id)
        if local is None:
            return
        shard = self.intermediate_size_per_partition
        # gate/up 源 [I,H] 沿输出维切成 [i,H]，写入本地专家的对应半区。
        piece = loaded_weight.narrow(0, self.tp_rank * shard, shard)
        dest = param.data[local, _w13_slice(weight_name, shard)]
        assert dest.shape == piece.shape, f"{dest.shape} != {piece.shape}"
        dest.copy_(piece)

    # 加载单个本地专家的 down 权重，沿输入维截取 TP 分片。
    def weight_loader_w2(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        expert_id: int,
    ) -> None:
        local = self._local_id(expert_id)
        if local is None:
            return
        shard = self.intermediate_size_per_partition
        # down 源 [H,I] 沿输入维切成 [H,i]，与 gate/up 的中间维分片对应。
        piece = loaded_weight.narrow(1, self.tp_rank * shard, shard)
        dest = param.data[local]
        assert dest.shape == piece.shape, f"{dest.shape} != {piece.shape}"
        dest.copy_(piece)

    # 加载整层融合 gate/up 权重，统一顺序后截取 EP/TP 分片。
    def load_fused_w13(self, loaded: torch.Tensor) -> None:
        loaded = _normalize_fused_weight(
            loaded,
            (self.global_num_experts, 2 * self.intermediate_size, self.hidden_size),
            "gate_up",
        )
        # 先调整 gate/up 顺序并选择本地专家，得到 loaded [e,2I,H]。 [gate,up] → [up,gate]。
        loaded = _hf_gate_up_to_cutlass(loaded)[self.expert_start : self.expert_end]
        shard = self.intermediate_size_per_partition
        start = self.tp_rank * shard
        # up/gate 分别切同一 TP 区间，各为 [e,i,H]，再拼为 [e,2i,H]。
        u = loaded[:, start : start + shard, :]
        g = loaded[
            :,
            self.intermediate_size + start : self.intermediate_size + start + shard,
            :,
        ]
        self.w13_weight.data.copy_(torch.cat([u, g], dim=1))

    # 加载整层融合 down 权重，统一布局后截取 EP/TP 分片。
    # 源 [E,H,I]（也接受最后两维转置）→ EP/TP 分片后的 [e,H,i]。
    def load_fused_w2(self, loaded: torch.Tensor) -> None:
        loaded = _normalize_fused_weight(
            loaded,
            (self.global_num_experts, self.hidden_size, self.intermediate_size),
            "down",
        )[self.expert_start : self.expert_end]
        shard = self.intermediate_size_per_partition
        start = self.tp_rank * shard
        self.w2_weight.data.copy_(loaded[:, :, start : start + shard])

    # 将路由编号映射到本地专家，调用融合后端返回本 rank 的加权专家和。
    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        if not hidden_states.is_cuda:
            raise RuntimeError("MoE fused kernels require CUDA tensors")
        # 输入 hidden [M,H]、全局编号/权重 [M,K]；映射后编号仍为 [M,K]，远端为 -1。
        mapping = self.expert_map.to(device=topk_ids.device, non_blocking=True)
        # 后端返回本 rank 的加权专家和 [M,H]；跨 rank 汇总由 block.py 完成。
        return fused_moe_forward(
            backend=self.fused_backend,
            hidden_states=hidden_states,
            topk_ids=mapping[topk_ids.long()],
            topk_weights=topk_weights,
            w13_weight=self.w13_weight,
            w2_weight=self.w2_weight,
        )
