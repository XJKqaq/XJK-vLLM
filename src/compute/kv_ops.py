from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    # 每个 program 处理一个本轮 token；slot 是 block_id*block_size+offset 的绝对位置。
    if slot == -1:
        # CUDA Graph 填充行无效：直接跳过，不污染旧的物理 KV 页。
        return
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < D
    key_offsets = idx * key_stride + offsets
    value_offsets = idx * value_stride + offsets
    key = tl.load(key_ptr + key_offsets, mask=mask, other=0.0)
    value = tl.load(value_ptr + value_offsets, mask=mask, other=0.0)
    cache_offsets = slot * D + offsets
    # D=本 rank 的 KV 头数 × head_dim；同一 token 的所有本地 KV 头写入同一 slot。
    tl.store(k_cache_ptr + cache_offsets, key, mask=mask)
    tl.store(v_cache_ptr + cache_offsets, value, mask=mask)


def store_kvcache(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    if not key.is_contiguous():
        key = key.contiguous()
    if not value.is_contiguous():
        value = value.contiguous()

    n, num_heads, head_dim = key.shape
    # key/value [n,H_kv_local,D_head]，cache [N_slots,H_kv_local,D_head]，slot_mapping [n]。
    d = num_heads * head_dim
    assert slot_mapping.numel() == n

    block = triton.next_power_of_2(d)
    _store_kvcache_kernel[(n,)](
        # 一 token 一个 Triton program，不会自动广播到其他 TP/PP rank 的 KV 池。
        key,
        key.stride(0),
        value,
        value.stride(0),
        k_cache,
        v_cache,
        slot_mapping,
        d,
        block,
    )
