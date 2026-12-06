from __future__ import annotations

import datetime
import logging
import os
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

logger = logging.getLogger(__name__)

# ==============================================================================
# 单 Engine 内的 TP × PP 进程组。
#
# Worker.init_environment 调 init_distributed_environment + initialize_model_parallel。
# global_rank = pp_rank * tp_size + tp_rank。
# DP 不在这里建组（MPClient 每个副本各自一套 WORLD）。
# ==============================================================================


class Group:
    """当前进程对通信组的本地封装；各 Worker 的 Group/ProcessGroup 对象独立持有。

    ranks 是 WORLD rank 列表，rank 是当前进程编号，group_rank 是它在本组的位置。
    例如 ranks=[1,3]、rank=3，则 size=2、group_rank=1；创建组不会创建 Worker。
    device_group 走 NCCL（GPU 张量），cpu_group 走 Gloo（控制消息及 barrier）。
    传入已有句柄则借用；未传入且 size>1 时自行建组，并记录销毁责任。
    单成员组在未传入句柄时使用 None；调用方按 size 跳过通信。
    不同 Group 可引用同一 ProcessGroup；只销毁自己创建的组，避免重复释放。
    """

    def __init__(
        self,
        ranks: list[int],
        rank: int,
        device_group: ProcessGroup | None = None,
        cpu_group: ProcessGroup | None = None,
    ):
        self.ranks = ranks
        self.rank = rank
        self.size = len(ranks)
        self.group_rank = ranks.index(rank)
        self._owns_device_group = False
        self._owns_cpu_group = False
        if device_group is not None:
            self.device_group = device_group
        elif self.size > 1:
            self.device_group = dist.new_group(ranks=ranks)
            self._owns_device_group = True
        else:
            self.device_group = None
        if cpu_group is not None:
            self.cpu_group = cpu_group
        elif self.size > 1:
            self.cpu_group = dist.new_group(ranks=ranks, backend="gloo") #若group中为多进程 则为 CPU 通信创建新的进程组
            # Gloo 子组用于控制字节和 barrier；不会传输模型激活或 KV Cache。
            self._owns_cpu_group = True
        else:
            self.cpu_group = None

    @property
    def is_first_rank(self) -> bool:
        """是否位于本组首位。用于 PP 时表示第一段模型，不要求 WORLD rank=0。"""
        return self.group_rank == 0

    @property
    def is_last_rank(self) -> bool:
        """是否位于本组末位。用于 PP 时表示最后一段；单成员组既是首位也是末位。"""
        return self.group_rank == self.size - 1

    @property
    def prev_group_rank(self) -> int:
        """PP 上游，给 NCCL group_peer=。线性流水线，第一段没有前驱。"""
        if self.group_rank <= 0:
            raise RuntimeError("first PP stage has no previous peer")
        return self.group_rank - 1

    @property
    def next_group_rank(self) -> int:
        """PP 下游，给 NCCL group_peer=。"""
        if self.group_rank >= self.size - 1:
            raise RuntimeError("last PP stage has no next peer")
        return self.group_rank + 1

    @property
    def prev_rank(self) -> int:
        """上游的 WORLD rank，给 Gloo send/recv。NCCL 不要用这个。 例如 ranks=[1,3]、当前 rank=3 时返回 1。"""
        return self.ranks[self.prev_group_rank]

    @property
    def next_rank(self) -> int:
        """下游的 WORLD rank；例如 ranks=[1,3]、当前 rank=1 时返回 3。"""
        return self.ranks[self.next_group_rank]

    def barrier(self) -> None:
        """本组成员的同步点：先到者等待，直到所有成员都调用对应的 barrier。

        这里只同步本组，不一定同步整个 WORLD；不收集模型输出，也不传输 KV。
        使用 Gloo/CPU 组；与 executor.py 中未指定 group 的 dist.barrier()
        使用默认 WORLD 组不同。单成员组直接返回。
        """
        if self.size > 1 and self.cpu_group is not None:
            dist.barrier(self.cpu_group)

    def destroy(self) -> None:
        """释放自己创建的通信组，并断开本地引用；借用的组留给资源所有者处理。

        纯 TP 复用 WORLD 时，TP.destroy() 只清空 TP 的句柄引用，不会销毁
        WORLD 还在使用的通信组，也不会把 WORLD 对象的属性改成 None。
        WORLD 自建的 Gloo 组由 WORLD.destroy() 释放；默认 NCCL 组在
        destroy_distributed_environment() 最后由 dist.destroy_process_group() 释放。
        此方法不终止 Worker 进程，也不负责释放模型权重或 GPU KV cache。
        """
        if self._owns_device_group and self.device_group is not None:
            dist.destroy_process_group(self.device_group)
        if self._owns_cpu_group and self.cpu_group is not None:
            dist.destroy_process_group(self.cpu_group)
        self.device_group = None
        self.cpu_group = None


WORLD: Group | None = None
TP: Group | None = None
PP: Group | None = None
_ENABLE_EP = False


def set_expert_parallel(enabled: bool) -> None:
    """``--ep``：MoE 在现有 TP ranks 上切 expert，不新建 NCCL 组。"""
    global _ENABLE_EP
    _ENABLE_EP = bool(enabled)


def expert_parallel_enabled() -> bool:
    return _ENABLE_EP


def get_world_group() -> Group:
    assert WORLD is not None, "Distributed process group is not initialized."
    return WORLD


def get_tp_group() -> Group:
    assert TP is not None, "Tensor parallel process group is not initialized."
    return TP


def get_pp_group() -> Group:
    assert PP is not None, "Pipeline parallel process group is not initialized."
    return PP


def get_ep_group() -> Group:
    """EP 复用 TP；未开 ``--ep`` 时返回 size=1 的占位组。"""
    tp = get_tp_group()
    if _ENABLE_EP:
        return tp
    return Group(ranks=[tp.rank], rank=tp.rank)


def _create_parallel_group(rank_groups: list[list[int]], rank: int) -> Group:
    """所有 WORLD rank 按相同顺序建组，只保存当前 rank 的组。

    dist.new_group 默认要求非成员也参与调用；仅创建本 rank 的子组会使
    TP×PP 场景的组编号及 NCCL split 顺序不一致，造成初始化死锁。
    """
    selected: Group | None = None
    for ranks in rank_groups:
        device_group = dist.new_group(ranks=ranks) if len(ranks) > 1 else None
        cpu_group = (
            dist.new_group(ranks=ranks, backend="gloo") if len(ranks) > 1 else None
        )
        if rank in ranks:
            selected = Group(ranks, rank, device_group, cpu_group)
            selected._owns_device_group = len(ranks) > 1
            selected._owns_cpu_group = len(ranks) > 1
    assert selected is not None, f"rank {rank} is missing from parallel groups"
    return selected


def initialize_model_parallel(
    tp_size: int,
    pp_size: int,
    tp_rank: int,
    pp_rank: int,
) -> None:
    """
        TP：同一 pp_rank 上连续 tp_size 个 global rank。
        PP：同一 tp_rank 上每隔 tp_size 取一个。
        pp==1 时 TP 复用 WORLD 的 NCCL 组，少建一次 clique。
    """
    global TP, PP
    if not (0 <= tp_rank < tp_size and 0 <= pp_rank < pp_size):
        raise ValueError(
            f"invalid ranks: tp_rank={tp_rank}/{tp_size}, pp_rank={pp_rank}/{pp_size}"
        )
    my_rank = pp_rank * tp_size + tp_rank
    tp_ranks = [pp_rank * tp_size + k for k in range(tp_size)]
    # TP=2/PP=2 时 TP 组为 [0,1]/[2,3]，PP 组为 [0,2]/[1,3]；DP 副本各自建 WORLD。
    if WORLD is not None and tp_ranks == WORLD.ranks:
        # 纯 TP 时借用 WORLD 的两套 ProcessGroup；TP 仅持本地引用，不负责销毁借用句柄。
        TP = Group(
            ranks=tp_ranks,
            rank=my_rank,
            device_group=WORLD.device_group,
            cpu_group=WORLD.cpu_group,
        )
    else:
        TP = _create_parallel_group(
            [[stage * tp_size + k for k in range(tp_size)] for stage in range(pp_size)],
            my_rank,
        )
    # 非成员也按同一顺序创建 PP 组，避免不同 TP rank 的组创建顺序分叉。
    PP = _create_parallel_group(
        [[stage * tp_size + shard for stage in range(pp_size)] for shard in range(tp_size)],
        my_rank,
    )


def destroy_model_parallel() -> None:
    global TP, PP
    set_expert_parallel(False)
    if TP is not None:
        TP.destroy()
    if PP is not None:
        PP.destroy()
    TP = None
    PP = None


def init_distributed_environment(
    world_size: int = -1,
    rank: int = -1,
    local_rank: int = -1,
    backend: str = "nccl",
    init_method: str = "env://",
    timeout: int = 600,
) -> None:
    global WORLD
    if dist.is_initialized():
        logger.info("Distributed process group is already initialized.")
        return
    device_id = local_rank if local_rank >= 0 else rank
    if backend == "nccl":
        torch.cuda.set_device(device_id)
    dist.init_process_group(
        # 多 rank 在同一个 init_method 会合，NCCL 设备为本进程绑定的 cuda:device_id。
        backend=backend,
        init_method=init_method,
        world_size=world_size,
        rank=rank,
        timeout=datetime.timedelta(seconds=timeout),
        device_id=torch.device("cuda", device_id) if backend == "nccl" else None,
    )
    default_device_group: ProcessGroup | None = None
    if backend == "nccl":
        from torch.distributed.distributed_c10d import _get_default_group

        default_device_group = _get_default_group() #获取的是当前的executor下包含所有 Worker 进程的默认 NCCL 通信组
    WORLD = Group(
        # WORLD 的 GPU 组可复用默认 NCCL 组；同时单独建 CPU/Gloo 控制组。
        ranks=list(range(world_size)), rank=rank, device_group=default_device_group
    )


def destroy_distributed_environment() -> None:
    global WORLD
    if WORLD is not None:
        WORLD.destroy()
    WORLD = None
    if dist.is_initialized():
        dist.destroy_process_group()


def is_initialized() -> bool:
    return dist.is_initialized()


@contextmanager
def graph_capture(device: torch.device):
    """录 CUDA Graph 前后对齐 TP/PP，避免图内 all-reduce 各 rank 步调不一致。PP send/recv 仍在图外。"""
    torch.cuda.synchronize(device)
    get_tp_group().barrier()
    get_pp_group().barrier()
    # 屏障在 CPU/Gloo 组上执行；图内只允许本 stage 的 CUDA compute/TP collective。
    try:
        yield
    finally:
        torch.cuda.synchronize(device)
        get_tp_group().barrier()
        get_pp_group().barrier()


def set_nccl_env(ifname: str = "", *, disable_ib: bool = False) -> None:
    def _set(name: str, value: str) -> None:
        os.environ.setdefault(name, value)

    if ifname:
        _set("NCCL_SOCKET_IFNAME", ifname)
    if disable_ib:
        _set("NCCL_IB_DISABLE", "1")
    else:
        _set("NCCL_IB_GID_INDEX", "3")
        _set("NCCL_NET_GDR_LEVEL", "5")
    _set("NCCL_DEBUG", "WARN")
    _set("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "1800")
