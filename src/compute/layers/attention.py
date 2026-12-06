from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import NamedTuple, Optional

import torch
import torch.nn as nn
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

from ..kv_ops import store_kvcache

class AttnInputs(NamedTuple):
    # B=请求数，T=本轮 token 数；prefill 的 slot [T]、cu_q/cu_k [B+1]，decode 的 slot/长度 [B]。
    slot_mapping: torch.Tensor
    is_prefill: bool
    cu_seqlens_q: Optional[torch.Tensor] = None
    cu_seqlens_k: Optional[torch.Tensor] = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    block_tables: Optional[torch.Tensor] = None
    cache_seqlens: Optional[torch.Tensor] = None


@dataclass
class AttnMetadata:
    # GPU KV [2,L_local,N_blocks,B_block,H_kv_local,D]，由 Worker 的 KVPool 持有。
    kv_cache: torch.Tensor


_ATTN_META: Optional[AttnMetadata] = None


@contextmanager
def attention_context(meta: AttnMetadata):
    # custom_op 通过当前上下文拿 KVPool；每次 forward 结束都恢复旧值。
    global _ATTN_META
    prev = _ATTN_META
    _ATTN_META = meta
    try:
        yield
    finally:
        _ATTN_META = prev


@torch.library.custom_op("vllm::attention", mutates_args=())
def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    slot_mapping: torch.Tensor,
    is_prefill: bool,
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    max_seqlen_q: int,
    max_seqlen_k: int,
    block_tables: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    layer_id: int,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    meta = _ATTN_META
    assert meta is not None, "attention_context() not active"
    pool = meta.kv_cache
    k_cache = pool[0, layer_id]
    v_cache = pool[1, layer_id]
    # 本地层的 K/V 各 [N_blocks,B_block,H_kv_local,D]，不含其他 PP stage 的层。
    store_kvcache(
        k,
        v,
        k_cache.reshape(-1, num_kv_heads, head_dim),
        v_cache.reshape(-1, num_kv_heads, head_dim),
        slot_mapping,
    )
    q = q.contiguous().view(-1, num_qo_heads, head_dim)
    # q [T,Hq_local,D]，k/v [T,Hkv_local,D]；T=本轮 token 数，D=head_dim，decode 时 T=B。
    if is_prefill:
        if block_tables is not None:
            # chunk 有历史时 K/V 改为 paged 池形状，FA2 用 [B,K] 块表读取旧 KV。
            k, v = k_cache, v_cache
        else:
            k = k.contiguous().view(-1, num_kv_heads, head_dim)
            v = v.contiguous().view(-1, num_kv_heads, head_dim)
        o = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            causal=True,
            block_table=block_tables,
        )
        # 变长 Q/K 边界由 cu_seqlens 指定；o [T,Hq_local,D]。
    else:
        # decode 输入 q.unsqueeze(1) 为 [B,1,Hq_local,D]，cache_seqlens [B]。
        o = flash_attn_with_kvcache(
            q.unsqueeze(1),
            k_cache,
            v_cache,
            cache_seqlens=cache_seqlens,
            block_table=block_tables,
            causal=True,
            # Auto split-K depends on batch size; graph padding can then change
            # valid rows' reduction order. One split fixes the decode arithmetic.
            num_splits=1,
        )
    # 返回扁平 [T,Hq_local*D]，供 row-parallel 输出投影做 TP 求和。
    return o.view(-1, num_qo_heads * head_dim)


@attention.register_fake
def _attention_fake(
    q, k, v, slot_mapping, is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
    max_seqlen_k, block_tables, cache_seqlens, layer_id, num_qo_heads,
    num_kv_heads, head_dim,
):
    return torch.empty(
        (q.shape[0], num_qo_heads * head_dim), dtype=q.dtype, device=q.device
    )


class Attention(nn.Module):
    def __init__(
        self, num_heads: int, head_dim: int, num_kv_heads: int, layer_id: int = 0
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads
        self.layer_id = layer_id

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn: AttnInputs
    ) -> torch.Tensor:
        return torch.ops.vllm.attention( #[N, H_attn / TP]
            q,
            k,
            v,
            attn.slot_mapping,
            attn.is_prefill,
            attn.cu_seqlens_q,
            attn.cu_seqlens_k,
            attn.max_seqlen_q,
            attn.max_seqlen_k,
            attn.block_tables,
            attn.cache_seqlens,
            self.layer_id,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
        )
