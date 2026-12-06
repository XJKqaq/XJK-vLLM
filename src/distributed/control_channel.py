from __future__ import annotations

import torch
import torch.distributed as dist

# ==============================================================================
# 同 Engine 内 driver ↔ worker 的 Gloo 字节通道。
#
# MultiprocExecutor / worker_loop 用来广播 SchedulerOutput、回传 token id。
# src/dst 是 WORLD rank。DP 的 ZMQ 不走这里。
# ==============================================================================


def _cpu_u8(data: bytes) -> torch.Tensor:
    # 序列化字节 -> CPU uint8 [N]；clone 保证 tensor 独占可写内存。
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).clone()


def _to_bytes(buf: torch.Tensor) -> bytes:
    return buf.contiguous().numpy().tobytes()


class ControlChannel:
    def __init__(self, group) -> None:
        self.group = group

    def broadcast(self, data: bytes | None, src: int = 0) -> bytes | None:
        rank = dist.get_rank(self.group)
        size = torch.tensor([len(data) if data is not None else 0], dtype=torch.long)
        # 两次 Gloo broadcast：先 [1] 的字节数，再 [N] 的内容；从端依大小分配缓冲。
        dist.broadcast(size, src=src, group=self.group)
        n = int(size.item())
        if n == 0:
            return None
        if rank == src:
            # driver 是广播源，不需要解码回环消息；worker 端返回收到的 bytes。
            dist.broadcast(_cpu_u8(data), src=src, group=self.group)
            return None
        buf = torch.empty(n, dtype=torch.uint8)
        dist.broadcast(buf, src=src, group=self.group)
        return _to_bytes(buf)

    def send(self, data: bytes, dst: int) -> None:
        # 单对单回传采用同样的长度前缀；dst/src 是 WORLD rank（对应 Gloo 组）。
        dist.send(
            torch.tensor([len(data)], dtype=torch.long), dst=dst, group=self.group
        )
        if data:
            # 零长度只发大小，不发第二条消息；recv 按相同协议分支。
            dist.send(_cpu_u8(data), dst=dst, group=self.group)

    def recv(self, src: int) -> bytes:
        # 从 WORLD rank=src 阻塞接收一条消息；与 send 配对，按“长度 → 内容”走 CPU/Gloo。
        # size 是 CPU int64 [1]，先接收字节数，才能为变长消息分配缓冲区。
        size = torch.tensor([0], dtype=torch.long)
        dist.recv(size, src=src, group=self.group)
        n = int(size.item())
        if n == 0:
            # 空消息只发送长度；此处直接返回，避免等待不存在的第二次发送。
            return b""
        # buf 是 CPU uint8 [n]；此 recv 等待消息正文，返回 bytes 后由调用方解码。
        buf = torch.empty(n, dtype=torch.uint8)
        dist.recv(buf, src=src, group=self.group)
        return _to_bytes(buf)
