from __future__ import annotations

import torch
from transformers import PretrainedConfig

from ..distributed import all_gather, get_pp_group, get_pp_indices, get_tp_group


def get_kv_dims(hf: PretrainedConfig) -> tuple[int, int, int]:
    tp = get_tp_group()
    pp = get_pp_group()
    num_kv_heads = max(1, hf.num_key_value_heads // tp.size)
    # 本 TP rank 的 KV 头数；头数少于 TP 数时，部分 rank 按 QKVParallelLinear 的映射共享同一头。
    start, end = get_pp_indices(hf.num_hidden_layers, pp.group_rank, pp.size)
    # PP 每 stage 只为 [start,end) 层分配 KV；返回的层数是本地层数，不是模型总层数。
    head_dim = getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads)
    return end - start, num_kv_heads, head_dim


class KVPool:
    def __init__(
        self,
        hf_config: PretrainedConfig,
        *,
        num_blocks: int,
        block_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be > 0, got {num_blocks}")
        self.hf_config = hf_config
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.device = device
        self.dtype = dtype
        self.kv_cache = self._alloc_pool(
            hf_config, num_blocks, block_size, device, dtype
        )

    @staticmethod
    def _alloc_pool(
        hf: PretrainedConfig,
        num_blocks: int,
        block_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        layers, nkv, hd = get_kv_dims(hf)
        # KV 张量 [2,L_local,N_blocks,B_block,H_kv_local,D_head]；首维 0=K、1=V。
        block_bytes = 2 * layers * block_size * nkv * hd * dtype.itemsize
        kv = torch.empty(
            2, layers, num_blocks, block_size, nkv, hd, dtype=dtype, device=device
        )
        print(
            f"KV pool: {num_blocks} blocks × {block_size} tok "
            f"({num_blocks * block_bytes / (1024**3):.2f} GiB)"
        )
        return kv

    @property
    def num_blocks_total(self) -> int:
        return self.num_blocks

    @classmethod
    def auto_num_blocks(
        cls,
        hf: PretrainedConfig,
        *,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device,
        gpu_memory_utilization: float,
        reserve_bytes: int = 0,
    ) -> int:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        layers, nkv, hd = get_kv_dims(hf)
        block_bytes = 2 * layers * block_size * nkv * hd * dtype.itemsize
        free, total = torch.cuda.mem_get_info(device)
        available = int(total * gpu_memory_utilization) - (total - free)
        # 按总显存目标扣掉已占显存及 CUDA Graph 预留，而非简单按当前 free 的比例。
        available -= reserve_bytes
        num_blocks = max(4, available // block_bytes)
        # 每个 rank 先独立估算，然后沿 WORLD all_gather 取最小值，保证块号跨 TP/PP 一致。
        return int(
            all_gather(torch.tensor([num_blocks], device=device), dim=0).min().item()
        )
