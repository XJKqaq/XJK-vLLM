"""JIT CUDA aux kernels for MoE: align / silu / moe_sum.

Source lives next to this file (``moe_kernels.cu``). Main GEMMs stay Triton/cutlass.

Buffers are pooled by shape so decode CUDA Graph capture sees a fixed
allocation count (same approach as vLLM: no fresh ``cudaMalloc`` per step).
"""

from __future__ import annotations

import os
import shutil
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

_CSRC = Path(__file__).resolve().parent / "moe_kernels.cu"

# 输出缓存会复用并覆盖；CUDA Graph 使用期间需由调用方协调其生命周期。
_ALIGN: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {} #sorted_ids, expert_ids, num_post 缓存区
_SILU: dict[tuple, torch.Tensor] = {} # [up,gate] [E,2i,H] 
_SUM: dict[tuple, torch.Tensor] = {} #  out [M,H] 输出缓存


# 清空对齐、激活和专家求和的张量缓存，保留已加载的扩展。
def clear_state() -> None:
    _ALIGN.clear()
    _SILU.clear()
    _SUM.clear()


# 计算路由按专家补齐到块大小后所需的固定存储容量上界。
def align_capacity(n: int, num_experts: int, block_size: int) -> int:
    """Upper bound on ``sorted_ids`` length for fixed ``n = M * top_k``."""
    if n <= 0:
        return 0
    # 每个专家最多补 block_size-1 行；容量上界与真实填充长度不同。
    cap = n + num_experts * (block_size - 1)
    if n < num_experts:
        cap = min(n * block_size, cap)
    return int(cap)


# 按 key 复用张量缓冲区，不满足请求的形状、类型或设备时重新分配。
def _pool(cache: dict, key: tuple, *, shape, dtype, device) -> torch.Tensor:
    # Compiled temporaries are managed/reused by Inductor. Mutating a Python
    # cache here would invalidate the graph immediately after its first call.
    if torch.compiler.is_compiling():
        return torch.empty(shape, dtype=dtype, device=device)
    buf = cache.get(key)
    if buf is None or buf.shape != shape or buf.dtype != dtype or buf.device != device:
        buf = torch.empty(shape, dtype=dtype, device=device)
        cache[key] = buf
    return buf


# 按环境开关尝试编译/加载 CUDA 扩展，并缓存是否成功的判定。
# Extension availability is process configuration, fixed for a compiled engine.
# Do not trace through lru_cache into the filesystem/JIT loader.
@torch.compiler.assume_constant_result
def cuda_available() -> bool:
    return _cuda_available_cached()


@lru_cache(maxsize=1)
def _cuda_available_cached() -> bool:
    if os.environ.get("VLLM_MOE_CUDA", "1") in ("0", "false", "False"):
        return False
    try:
        _ext()
        return True
    except Exception:
        return False


# 准备 CUDA 编译环境并 JIT 编译/加载辅助算子扩展，缓存模块供后续复用。
@lru_cache(maxsize=1)
def _ext():
    from torch.utils.cpp_extension import load

    if not (os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")):
        for cand in ("/usr/local/cuda-12.8", "/usr/local/cuda"):
            if Path(cand).exists():
                os.environ["CUDA_HOME"] = cand
                break
    for cand in ("/usr/local/cuda-12.8/bin", "/usr/local/cuda/bin"):
        if Path(cand, "nvcc").exists():
            path = os.environ.get("PATH", "")
            if cand not in path.split(os.pathsep):
                os.environ["PATH"] = cand + os.pathsep + path
            break

    _which = shutil.which

    # 临时屏蔽 ccache 查找，其余命令仍交给原 shutil.which 处理。
    def _no_ccache(cmd, *args, **kwargs):
        if cmd == "ccache":
            return None
        return _which(cmd, *args, **kwargs)

    # 编译期间临时绕过 ccache，finally 中恢复全局查找函数。
    shutil.which = _no_ccache  # type: ignore[assignment]
    try:
        return load(
            name="vllm_moe_cuda",
            sources=[str(_CSRC)],
            extra_cuda_cflags=[
                "-O3",
                "--use_fast_math",
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
            ],
            # 编译架构由 PyTorch 按可见 GPU/TORCH_CUDA_ARCH_LIST 决定，不固定 SM。
            verbose=bool(os.environ.get("VLLM_MOE_CUDA_VERBOSE")),
            with_cuda=True,
        )
    finally:
        shutil.which = _which  # type: ignore[assignment]


# Explicit output mutations keep pooled workspaces visible to functionalization.
# Eager/CUDA Graph calls retain the direct extension path; compiled calls use
# these opaque boundaries so Dynamo never traces the pybind implementation.
@torch.library.custom_op("vllm::moe_silu_out", mutates_args=("out",))
def _silu_out(x: torch.Tensor, out: torch.Tensor) -> None:
    _ext().mul_and_silu(out, x)


@_silu_out.register_fake
def _silu_out_fake(x: torch.Tensor, out: torch.Tensor) -> None:
    pass


@torch.library.custom_op("vllm::moe_sum_out", mutates_args=("out",))
def _sum_out(x: torch.Tensor, out: torch.Tensor) -> None:
    _ext().moe_sum(x, out)


@_sum_out.register_fake
def _sum_out_fake(x: torch.Tensor, out: torch.Tensor) -> None:
    pass


@torch.library.custom_op(
    "vllm::moe_align_out", mutates_args=("sorted_ids", "expert_ids", "num_post")
)
def _align_out(
    ids: torch.Tensor, num_experts: int, block_size: int,
    sorted_ids: torch.Tensor, expert_ids: torch.Tensor, num_post: torch.Tensor,
) -> None:
    _ext().moe_align_block_size(
        ids, num_experts, block_size, sorted_ids, expert_ids, num_post
    )


@_align_out.register_fake
def _align_out_fake(
    ids: torch.Tensor, num_experts: int, block_size: int,
    sorted_ids: torch.Tensor, expert_ids: torch.Tensor, num_post: torch.Tensor,
) -> None:
    pass


# 计算 up*silu(gate)，优先使用 CUDA 扩展，否则使用 PyTorch。
def silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    """``[up|gate]`` → ``up * silu(gate)``."""
    # x [...,2i] 按 [up,gate] 排列，输出 up*silu(gate) [...,i]。
    out_shape = (*x.shape[:-1], x.shape[-1] // 2)
    if x.is_cuda and cuda_available():
        key = (x.device.index or 0, *out_shape, x.dtype)
        out = _pool(_SILU, key, shape=out_shape, dtype=x.dtype, device=x.device)
        if torch.compiler.is_compiling():
            _silu_out(x.contiguous(), out)
        else:
            _ext().mul_and_silu(out, x.contiguous())
        return out
    up, gate = x.chunk(2, dim=-1)
    return up * F.silu(gate)


# 将每个 token 的 Top-K 路由输出求和，优先使用 CUDA 扩展。
def moe_sum(mid: torch.Tensor, M: int, top_k: int) -> torch.Tensor:
    """Reduce ``[M*top_k, H]`` → ``[M, H]``."""
    # mid [M*top_k,H] 已乘路由权重；这里只沿 top_k 求和，输出 [M,H]。
    H = mid.shape[-1]
    if M == 0:
        return mid.new_empty(0, H)
    key = (mid.device.index or 0, M, H, mid.dtype)
    out = _pool(_SUM, key, shape=(M, H), dtype=mid.dtype, device=mid.device) #复用输出缓冲区
    if mid.is_cuda and cuda_available():
        if torch.compiler.is_compiling():
            _sum_out(mid.view(M, top_k, H), out)
        else:
            _ext().moe_sum(mid.view(M, top_k, H), out)
        return out
    return torch.sum(mid.view(M, top_k, H), dim=1, out=out)


# 按专家分组并补齐路由项，返回排序索引、块专家号和补齐后的有效长度。
def moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack tokens per expert. Returns ``(sorted_ids, expert_ids, num_post)``.

    ``sorted_ids`` / ``expert_ids`` lengths are the *capacity* for this
    ``(n, E, block_size)``, not the live ``num_post``. Capacity is fixed when
    decode pads to a captured batch size, which is what CUDA Graph needs.
    """
    # M=token数，K=每token专家数，E=本地专家数，B=block_size，n=M*K。
    # flat [n] 存专家号；其下标 r 才是路由项号，原 token 为 r//K。
    # 输出 int32：sorted_ids [容量C]（padding=n）、expert_ids [ceil(C/B)]、num_post [1]（有效长度L）。
    flat = topk_ids.reshape(-1) # [r]
    n = flat.numel()
    device = topk_ids.device
    if n == 0:
        z = torch.zeros(0, dtype=torch.int32, device=device)
        return z, z, torch.zeros(1, dtype=torch.int32, device=device)

    if device.type == "cuda" and cuda_available():
        cap = align_capacity(n, num_experts, block_size) # n填充后的容量上界 按这个来分配缓冲区
        n_blocks = (cap + block_size - 1) // block_size
        key = (device.index or 0, n, num_experts, block_size)
        bufs = None if torch.compiler.is_compiling() else _ALIGN.get(key)
        if (
            bufs is None
            or bufs[0].numel() != cap
            or bufs[1].numel() != n_blocks
            or bufs[0].device != device
        ):
            sorted_ids = torch.empty(cap, dtype=torch.int32, device=device) # 排序后的路由项号，按专家分组并补齐到块大小
            expert_ids = torch.empty(n_blocks, dtype=torch.int32, device=device) # 每块所属专家号
            num_post = torch.empty(1, dtype=torch.int32, device=device) #保存本轮路由按专家分组、补齐后，实际使用的总行数。
            if not torch.compiler.is_compiling():
                _ALIGN[key] = (sorted_ids, expert_ids, num_post)
        else:
            sorted_ids, expert_ids, num_post = bufs
        ids = flat if flat.dtype in (torch.int32, torch.int64) else flat.to(torch.int32)
        align = _align_out if torch.compiler.is_compiling() else _ext().moe_align_block_size
        align(
            ids.contiguous(),
            int(num_experts),
            int(block_size),
            sorted_ids,
            expert_ids,
            num_post,
        )
        return sorted_ids, expert_ids, num_post

    return _align_torch(flat, block_size, num_experts)


# 用纯 PyTorch 实现路由分组和块对齐，作为 CUDA 扩展不可用时的回退。
def _align_torch(
    flat: torch.Tensor, block_size: int, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-torch fallback when the CUDA extension is unavailable."""
    device = flat.device
    flat = flat.to(torch.int32).contiguous()
    n = flat.numel()
    # flat/valid [n]；counts/padded [E]；starts [E+1] 是补齐后的专家区间前缀和。
    valid = (flat >= 0) & (flat < num_experts)
    counts = torch.zeros(num_experts, dtype=torch.int32, device=device)
    # PyTorch 回退含动态筛选和设备到主机的布尔判定，CUDA 上可能同步。
    if bool(valid.any()):
        counts = torch.bincount(flat[valid], minlength=num_experts).to(torch.int32)
    padded = ((counts + block_size - 1) // block_size) * block_size #counts中元素全部补齐到块大小的倍数，得到每个专家的补齐后行数
    starts = torch.empty(num_experts + 1, dtype=torch.int32, device=device)
    starts[0] = 0
    torch.cumsum(padded, dim=0, out=starts[1:]) #统计前缀和
    num_post = starts[-1:].contiguous()
    cap = align_capacity(n, num_experts, block_size)
    sorted_ids = torch.full((cap,), n, dtype=torch.int32, device=device)
    n_blocks = (cap + block_size - 1) // block_size
    if bool(valid.any()):
        """
        flat    = [1, 0, 1, 2, 0, 1]
        order   = [1, 4, 0, 2, 5, 3]  # 原路由项编号
        experts = [0, 0, 1, 1, 1, 2]  # 对应专家编号
        """
        order = torch.argsort(flat, stable=True) #排序后的原下标
        keep = (flat[order] >= 0) & (flat[order] < num_experts) #去掉无效专家对应的位置
        order = order[keep]
        experts = flat[order]
        compact = torch.empty(num_experts + 1, dtype=torch.int32, device=device)
        compact[0] = 0
        torch.cumsum(counts, dim=0, out=compact[1:])
        arange = torch.arange(order.numel(), device=device, dtype=torch.int32)
        # 有效路由数为 V：order/experts/dest [V]；目标位置=对齐起点+专家内序号。
        dest = starts[experts] + (arange - compact[experts]) #应写入的位置
        sorted_ids[dest.long()] = order.to(torch.int32)
        """
            starts = [0, 4, 8, 12, 12] #补齐后的专家区间边界
            starts[experts] = [0, 0, 4, 4, 4, 8]
            compact = [0, 2, 5, 6, 6]  #未补齐的专家区间边界
            compact[experts] = [0, 0, 2, 2, 2, 5]
            order   = [2, 5, 0, 3, 6, 4]  # 重排后原路由项编号
            experts = [0, 0, 1, 1, 1, 2]  # 重排后每个路由项对应专家编号
            dest    = [0, 1, 4, 5, 6, 8]  # 重排后每个路由项应写入的位置
            """
    token_pos = torch.arange(n_blocks, device=device, dtype=torch.int32) * block_size #各个行块的起点
    # 在专家区间边界中查找每块所属专家；right=True 跳过计数为零的重复边界。
    expert_ids = torch.searchsorted(starts[1:].contiguous(), token_pos, right=True).to(
        torch.int32
    )
    """
    starts = [0, 4, 8, 12, 12]
    token_pos = [0, 4, 8, 12, 16]
    expert_ids = [0, 1, 2, 4, 4]
    expert_ids = [0, 1, 2, -1, -1]
    """
    expert_ids = torch.where(token_pos < num_post, expert_ids, expert_ids.new_full((), -1))
    return sorted_ids, expert_ids, num_post
