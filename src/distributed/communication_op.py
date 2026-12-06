from __future__ import annotations

import torch
import torch.distributed as dist

from .parallel_state import Group, get_tp_group, get_world_group

# ==============================================================================
# NCCL 集合通信与 PP 点对点。
#
# Linear / vocab 走 tensor_model_parallel_*（TP 组）。
# ModelRunner 图外 PP 走 send_tensors / recv_tensors。
# size==1 直接返回。
# ==============================================================================


def _resolve(group: Group | None) -> Group:
    """解析通信组；未显式传入时使用整个 WORLD 进程组。"""
    return get_world_group() if group is None else group


def all_gather(
    input: torch.Tensor, dim: int = -1, group: Group | None = None
) -> torch.Tensor:
    """收集并拼接每个 rank 的局部张量。

    ``input`` 的形状为 ``[..., d_dim, ...]``，各 rank 形状必须相同；返回值
    的 ``dim`` 维长度扩大为 ``d_dim * P``，其中 ``P`` 是通信组大小，且
    所有 rank 都会收到同一份完整结果，分片按组内 rank 顺序排列。
    本实现先沿首维收集，再重排 rank 维以沿目标 ``dim`` 拼接。
    """
    group = _resolve(group)
    if group.size == 1:
        # 单成员组直接返回输入，跳过这次集合通信与输出缓冲分配。
        return input
    if dim < 0:
        dim += input.dim()
    src = input.contiguous()
    # P=组大小；先沿首维收集为 [d0*P,...]，再重排成目标 dim 上拼接的结果。
    out = torch.empty(
        (src.shape[0] * group.size, *src.shape[1:]),
        dtype=src.dtype,
        device=src.device,
    )
    # PyTorch 2.13 renamed all_gather_into_tensor to all_gather_single.
    gather_op = getattr(dist, "all_gather_single", None)
    if gather_op is None:
        gather_op = dist.all_gather_into_tensor
    gather_op(out, src, group=group.device_group)
    if dim == 0:
        return out
    # 将临时 [P,*local_shape] 的 P 维移到目标 dim，再展平成该维扩 P 倍的全局形状。
    return (
        out.view(group.size, *src.shape)
        .movedim(0, dim)
        .reshape(src.shape[:dim] + (src.shape[dim] * group.size,) + src.shape[dim + 1 :])
    )


def all_reduce(
    input: torch.Tensor, op=dist.ReduceOp.SUM, group: Group | None = None
) -> torch.Tensor:
    """在通信组内对同形张量做归约，并将完整结果复制给每个 rank。

    归约直接原地写回 ``input``，所以返回张量形状不变；默认操作是求和，
    也可通过 ``op`` 指定其它 ``torch.distributed.ReduceOp``。
    """
    group = _resolve(group)
    if group.size == 1:
        return input
    dist.all_reduce(input, op, group=group.device_group)
    return input


def reduce_scatter(
    input: torch.Tensor,
    dim: int = -1,
    op=dist.ReduceOp.SUM,
    group: Group | None = None,
) -> torch.Tensor:
    """先归约再切分，只返回当前 rank 对应的结果分片。

    ``input`` 的 ``dim`` 维长度必须是通信组大小 ``P`` 的整数倍；归约后该
    维被均分为 ``P`` 份，每个 rank 获得一份，因此返回长度为原长度 ``/ P``。
    与 ``all_reduce`` 不同，结果不会在每个 rank 上保留完整张量。
    """
    group = _resolve(group)
    if group.size == 1:
        return input
    if dim < 0:
        dim += input.dim()
    src = input.movedim(dim, 0).contiguous()
    # 把待切维移到最前并保证连续，reduce_scatter 后该维长度除以 P。
    assert src.shape[0] % group.size == 0
    out = torch.empty(
        (src.shape[0] // group.size,) + src.shape[1:],
        dtype=src.dtype,
        device=src.device,
    )
    # Keep the older API available on CUDA images with PyTorch < 2.13.
    scatter_op = getattr(dist, "reduce_scatter_single", None)
    if scatter_op is None:
        scatter_op = dist.reduce_scatter_tensor
    scatter_op(out, src, op=op, group=group.device_group)
    return out if dim == 0 else out.movedim(0, dim).contiguous()


def tensor_model_parallel_all_reduce(
    input: torch.Tensor, op=dist.ReduceOp.SUM
) -> torch.Tensor:
    """在 TP 组内调用 ``all_reduce``，用于合并各张量并行 rank 的贡献。"""
    return all_reduce(input, op, group=get_tp_group())


def tensor_model_parallel_all_gather(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """在 TP 组内调用 ``all_gather``，拼接各 rank 的模型分片。"""
    return all_gather(input, dim=dim, group=get_tp_group())


def tensor_model_parallel_reduce_scatter(
    input: torch.Tensor, dim: int = -1, op=dist.ReduceOp.SUM
) -> torch.Tensor:
    """在 TP 组内调用 ``reduce_scatter``，返回当前 rank 的归约分片。"""
    return reduce_scatter(input, dim=dim, op=op, group=get_tp_group())


def send_tensors(
    tensors: tuple[torch.Tensor, ...] | list[torch.Tensor],
    dst: int,
    group: Group | None = None,
) -> None:
    """向 PP 对端发送一组张量，并等待全部发送完成。

    ``tensors`` 中每个张量可以有不同形状（生产路径通常是 GPU 激活），但接收端
    必须预先分配相同形状；
    ``dst`` 是通信组内 rank（PP 使用 ``next_group_rank``），不是 WORLD rank。
    """
    for work in _p2p(dist.isend, tensors, dst, group):
        # 等待所有异步发送完成后才允许上游覆盖激活 buffer。
        work.wait()


def recv_tensors(
    tensors: tuple[torch.Tensor, ...] | list[torch.Tensor],
    src: int,
    group: Group | None = None,
) -> None:
    """从 PP 对端接收一组张量，并等待全部接收完成。

    ``tensors`` 必须由调用者预先分配为形状、dtype 与发送端匹配的 buffer；``src`` 是
    通信组内 rank（PP 使用 ``prev_group_rank``），不是 WORLD rank。
    """
    for work in _p2p(dist.irecv, tensors, src, group):  # 这里只等待本次提交的 recv 任务，不会等待通信组内所有传输。
        # recv 张量需由调用者预分配同形 GPU buffer；完成后方可启动本 stage 前向。
        work.wait()


def _p2p(
    op,
    tensors: tuple[torch.Tensor, ...] | list[torch.Tensor],
    peer: int,
    group: Group | None,
) -> list:
    """为一组张量创建批量异步点对点操作，返回对应的 ``Work`` 列表。

    空张量会被跳过；函数本身不等待操作完成，由 ``send_tensors`` 和
    ``recv_tensors`` 负责调用 ``wait``，从而对外提供阻塞语义。
    """
    group = _resolve(group)
    if group.size == 1:
        return []
    if not 0 <= peer < group.size:
        raise ValueError(f"peer={peer} not in [0, {group.size})")
    ops = [
        # group_peer 是 PP 组内编号；跳过空张量，返回的 Work 由 send/recv_tensors 等待。
        dist.P2POp(op, t, group=group.device_group, group_peer=peer)
        for t in tensors
        if t.numel() > 0
    ]
    return list(dist.batch_isend_irecv(ops)) if ops else []  # batch_isend_irecv 才真正提交 P2P 任务；这里只返回任务句柄，不在此等待完成。
