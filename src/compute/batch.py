from __future__ import annotations

import numpy as np
import torch

from ..data.batch import SeqSchedule
from ..data.sequence import slots_for_range


# 本模块只准备一次前向所需的输入/采样参数，不持有模型权重或 KV 张量。
# 数据路径：SeqSchedule 的 Python 列表 -> NumPy 视图写入页锁定 CPU Tensor
#           -> non_blocking copy_ -> 常驻 GPU Tensor -> ModelRunner / attention / sampler。
# 下文 B=max_bs（最大序列数），T=max_tokens（单步 token 上限），K=max_blocks
# （每条序列最多占用的 KV 块数）；bs、n_tokens 分别是本次实际序列数和 token 数。
def _pinned(  #cpu tensor
    shape: int | tuple[int, ...],
    dtype: torch.dtype,
    fill: int | float | None = None,
) -> torch.Tensor:
    # 页锁定 CPU 缓冲配合 non_blocking=True 异步 H2D；常驻复用，避免逐步分配。
    """分配常驻 CPU Tensor；pin_memory 锁定主机内存页，不会把数据放到 GPU。"""
    if isinstance(shape, int):
        shape = (shape,)
    if fill is None:
        return torch.empty(shape, dtype=dtype, pin_memory=True)
    # slot/块表等的安全默认值是 -1，避免无效位置指向物理 KV slot 0。
    return torch.full(shape, fill, dtype=dtype, pin_memory=True)


def _h2d(dst: torch.Tensor, src: torch.Tensor, n: int) -> None:
    # copy_ 改内容、不换 dst 的存储地址；CUDA Graph replay 仍可读取同一 GPU 地址。
    # non_blocking 只允许异步排队；传输完成前不能改写源缓冲，同 stream 算子按序读取。
    """把页锁定 CPU src 的前 n 个元素拷到已存在的 GPU dst。"""
    dst[:n].copy_(src[:n], non_blocking=True)


def _gpu(  # gpu tensor
    shape: int | tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
    fill: int | float = 0,
) -> torch.Tensor:
    """在指定 GPU 上分配常驻、带初始值的 Tensor；与 _pinned 的 CPU 内存相对。"""
    if isinstance(shape, int):
        shape = (shape,)
    # GPU 缓冲常驻复用；每轮只覆写有效切片，decode CUDA Graph 使用固定地址。
    return torch.full(shape, fill, dtype=dtype, device=device)


class Batch:
    """复用 CPU/GPU 输入缓冲，分别把 decode 或 prefill 调度批组装成模型输入。

    GPU 公有属性保存模型/attention/sampler 将读取的张量；带 _ 的 CPU 张量用于
    组装与 H2D，NumPy 后缀属性与同一 CPU 张量共享内存，并非又一份拷贝。
    """
    def __init__(
        self,
        *,
        max_bs: int,
        max_tokens: int,
        max_blocks: int,
        vocab_size: int,
        device: torch.device,
        block_size: int,
    ) -> None:
        self.max_bs = max_bs
        self.max_tokens = max_tokens
        self.max_blocks = max_blocks
        self.vocab_size = vocab_size
        self.device = device
        self.block_size = block_size

        # GPU 模型输入，容量均 [T]：decode 有效 [bs]，prefill 有效 [n_tokens]。
        self.input_ids = _gpu(max_tokens, torch.int64, device)
        self.positions = _gpu(max_tokens, torch.int64, device)
        self.slot_mapping = _gpu(max_tokens, torch.int32, device, fill=-1) #本轮每个输入 token 的 K/V，应该写入 KV Cache 的哪个物理槽位。
        # GPU decode 长度 [B]：本轮新 token 写入后的各请求总 KV 长度，供分页注意力寻址。
        self.cache_seqlens = _gpu(max_bs, torch.int32, device)
        # GPU prefill 边界 [B+1]：按本轮新 Q token 数求前缀和；最后一项是 n_tokens。
        self.cu_seqlens_q = _gpu(max_bs + 1, torch.int32, device)
        # GPU prefill 边界 [B+1]：按每请求已有 KV + 本轮 token 数求前缀和。
        self.cu_seqlens_k = _gpu(max_bs + 1, torch.int32, device)
        # GPU 块表 [B,K]：行=请求，列=逻辑块下标，值=KV 池物理块号。
        self.block_tables = _gpu((max_bs, max_blocks), torch.int32, device, fill=-1)

        # GPU 采样参数，各 [B]：序列顺序必须和模型输出 logits 的请求顺序一致。
        self.temperatures = _gpu(max_bs, torch.float32, device)
        self.top_ps = _gpu(max_bs, torch.float32, device)
        self.top_ks = _gpu(max_bs, torch.int32, device)
        self.min_ps = _gpu(max_bs, torch.float32, device)

        self.all_greedy = True
        self.any_greedy = False
        self.use_top_k = False
        self.use_top_p = False
        self.use_min_p = False
        self.max_top_k = 0

        # CPU 页锁定 decode 暂存区，均 [B]，每条序列本步恰有一个新 token。
        self._dec_ids = _pinned(max_bs, torch.int64)
        self._dec_pos = _pinned(max_bs, torch.int64)
        self._dec_slot = _pinned(max_bs, torch.int32, fill=-1)
        self._dec_csl = _pinned(max_bs, torch.int32)

        # CPU 页锁定 prefill 暂存：前 3 项 [T]，Q/K 累积边界 [B+1]。
        self._pre_ids = _pinned(max_tokens, torch.int64)
        self._pre_pos = _pinned(max_tokens, torch.int64)
        self._pre_slot = _pinned(max_tokens, torch.int32, fill=-1)
        self._pre_cuq = _pinned(max_bs + 1, torch.int32)
        self._pre_cuk = _pinned(max_bs + 1, torch.int32)

        self._h_temp = _pinned(max_bs, torch.float32)
        self._h_top_p = _pinned(max_bs, torch.float32)
        self._h_top_k = _pinned(max_bs, torch.int32)
        self._h_min_p = _pinned(max_bs, torch.float32)

        # CPU 页锁定块表 [B,K]；NumPy 视图共享内存，未用列为 -1。
        self._bt_pin = _pinned((max_bs, max_blocks), torch.int32, fill=-1)
        self._bt_cpu = self._bt_pin.numpy()
        # 每行缓存 (首块号,末块号,块数)；请求顺序相同时，用于检测块表变化。
        self._row_fp: list[tuple[int, int, int]] = [(-1, -1, -1)] * max_bs
        # 上次上传块表的 seq_id 顺序；请求换行时必须刷新，不能仅比较物理块号。
        self._gpu_bt_ids: tuple[int, ...] = ()
        self._samp_key: tuple | None = None

        # 以下 _np 是同名 CPU Tensor 的共享内存视图；先填 NumPy，再从 Tensor 发起 H2D。
        self._dec_ids_np = self._dec_ids.numpy()
        self._dec_pos_np = self._dec_pos.numpy()
        self._dec_slot_np = self._dec_slot.numpy()
        self._dec_csl_np = self._dec_csl.numpy()
        self._pre_ids_np = self._pre_ids.numpy()
        self._pre_pos_np = self._pre_pos.numpy()
        self._pre_slot_np = self._pre_slot.numpy()
        self._pre_cuq_np = self._pre_cuq.numpy()
        self._pre_cuk_np = self._pre_cuk.numpy()
        self._h_temp_np = self._h_temp.numpy()
        self._h_top_p_np = self._h_top_p.numpy()
        self._h_top_k_np = self._h_top_k.numpy()
        self._h_min_p_np = self._h_min_p.numpy()

    def build_decode(
        self, seqs: list[SeqSchedule], *, pad_to: int | None = None
    ) -> None:
        """CPU 组装 bs 条 decode 请求，异步上传输入，必要时清理 CUDA Graph 填充行。"""
        bs = len(seqs)
        # 有效区域是 [bs]；图档位可能更大，pad_to 的尾行要恢复无效 slot/长度。
        ids_np, pos_np = self._dec_ids_np, self._dec_pos_np
        slot_np, csl_np = self._dec_slot_np, self._dec_csl_np
        bsz = self.block_size
        for i, s in enumerate(seqs):
            # SeqSchedule 的 token_ids 仅含这轮要算的 token；num_cached_tokens 是旧 KV 长度。
            pos = s.num_cached_tokens
            bt = s.block_table
            ids_np[i] = s.token_ids[-1]
            pos_np[i] = pos
            slot_np[i] = bt[pos // bsz] * bsz + pos % bsz
            csl_np[i] = pos + 1
            # FA2 读取本轮已写入的新 KV；因此长度填 pos+1，而不是旧缓存长度 pos。
        # [bs] 前缀在页锁定 CPU -> GPU 上拷贝；大容量 [B]/[T] 的 GPU 地址不变。
        _h2d(self.input_ids, self._dec_ids, bs)
        _h2d(self.positions, self._dec_pos, bs)
        _h2d(self.slot_mapping, self._dec_slot, bs)
        _h2d(self.cache_seqlens, self._dec_csl, bs)

        sid = tuple(s.seq_id for s in seqs)
        # 块表与采样参数分别缓存变化，仅上传本轮需要更新的部分。
        self._sync_block_tables(seqs, sid)
        self._sync_sampling(seqs)
        if pad_to is not None and pad_to > bs:
            # 图按 pad_to 而非 bs 行执行；尾行 slot=-1 可让 KV 写入核跳过旧请求。
            # length=0、block=-1 同时避免分页 attention 读取上一批的块表。
            self.slot_mapping[bs:pad_to].fill_(-1)
            self.cache_seqlens[bs:pad_to].zero_()
            self.block_tables[bs:pad_to].fill_(-1)

    def build_prefill(self, seqs: list[SeqSchedule]) -> tuple[int, int, int, bool]:
        # 本步处理 bs 条序列、合计 n_tokens=Σ len(s.token_ids) 个 token。
        """将变长 prefill chunk 拼成扁平 GPU 输入，返回长度及是否需读取历史 KV。"""
        ids = self._pre_ids_np
        positions = self._pre_pos_np
        slots = self._pre_slot_np
        cu_q = self._pre_cuq_np
        cu_k = self._pre_cuk_np
        cu_q[0] = 0
        cu_k[0] = 0
        # 前缀和首项必须为 0，FA2 才能用相邻边界定位每个请求的 Q/K 区间。
        max_q = 0
        max_k = 0
        n_tokens = 0
        for i, s in enumerate(seqs):
            start = s.num_cached_tokens
            n = len(s.token_ids)
            end = start + n
            # 对第 i 条请求：本轮 Q 长 n，需关注的 K 长 end；n_tokens 是扁平写入起点。
            ids[n_tokens : n_tokens + n] = s.token_ids
            # CPU [T] 的当前有效切片 [n]；positions 是该序列中绝对 token 位置。
            positions[n_tokens : n_tokens + n] = np.arange(start, end)
            slots[n_tokens : n_tokens + n] = slots_for_range(
                s.block_table, start, end, self.block_size
            )
            cu_q[i + 1] = cu_q[i] + n
            cu_k[i + 1] = cu_k[i] + end
            # Q 前缀和累加新 token；K 前缀和累加历史+新 token，二者均 [bs+1]。
            max_q = max(max_q, n)
            max_k = max(max_k, end)
            n_tokens += n

        bs = len(seqs)
        # 只上传填好的 [n_tokens] token 前缀和 [bs+1] 个边界；尾部旧数据保持不动。
        _h2d(self.input_ids, self._pre_ids, n_tokens)
        _h2d(self.positions, self._pre_pos, n_tokens)
        _h2d(self.slot_mapping, self._pre_slot, n_tokens)
        n_cu = bs + 1
        _h2d(self.cu_seqlens_q, self._pre_cuq, n_cu)
        _h2d(self.cu_seqlens_k, self._pre_cuk, n_cu)

        has_cache = int(cu_k[bs]) > int(cu_q[bs])
        sid = tuple(s.seq_id for s in seqs)
        if has_cache:
            # 有旧 KV 时 FA2 需要 [bs,K] 分页块表；纯首轮 prefill 用连续 K/V 即可。
            self._sync_block_tables(seqs, sid) #把本批请求的 KV 块表同步到 GPU，并尽量跳过未变化的数据。
        else:
            # 本轮没上传块表；清除身份缓存，下一次有历史 KV 时必须刷新。
            self._gpu_bt_ids = ()
        self._sync_sampling(seqs)
        return n_tokens, max_q, max_k, has_cache

    def _sync_block_tables(
        self, seqs: list[SeqSchedule], sid: tuple[int, ...]
    ) -> None: #把本批请求的 KV 块表同步到 GPU，并尽量跳过未变化的数据。
        """根据请求顺序和块表行指纹，减少 CPU 写入量及 GPU 块表 H2D 次数。"""
        bs = len(seqs)
        same = sid == self._gpu_bt_ids
        # seq_id 的排列变了就不能复用旧行，哪怕首尾块号巧合相同。
        dirty: list[int] = []
        fp = self._row_fp
        cpu = self._bt_cpu
        for i, s in enumerate(seqs):
            bt = s.block_table
            k = len(bt)
            # bt 长 k，表示该请求的物理块号列表；对应 GPU block_tables[i, :k]。
            first, last, prev_k = fp[i]
            if not same:
                # 本行对应的请求变了，即使长度相同也不能沿用上次的块表。
                prev_k = -1
            elif prev_k == k and (k == 0 or (bt[0] == first and bt[-1] == last)):
                # 块数和边界未变则跳过更新；依赖块表只追加或整体重建的调用约定。
                continue
            if (
                prev_k == k - 1
                and k > 0
                and (k == 1 or (first == bt[0] and last == bt[k - 2]))
            ):
                # 同一请求原有前缀不变、恰好新添一个块：只改 CPU 缓冲最后一项。
                cpu[i, k - 1] = bt[-1]
            else:
                # 首次上传或无法判定增量时，写完整 [k] 并把剩余 [K-k] 清为 -1。
                cpu[i, :k] = bt
                cpu[i, k:] = -1
            fp[i] = (bt[0] if k else -1, bt[-1] if k else -1, k)
            dirty.append(i)
        self._gpu_bt_ids = sid
        if not dirty:
            return
        if len(dirty) > 8 or not same:
            # 脏行多时一次连续 [bs,K] H2D，比逐行发多个小 copy 更合适。
            self.block_tables[:bs].copy_(self._bt_pin[:bs], non_blocking=True) #self._bt_pin 是页锁定 CPU Tensor 其实就是上面改的cpu
            return
        for i in dirty:
            # 脏行少时逐行上传 [K]；copy_ 仍写入固定的 GPU block_tables 行地址。
            self.block_tables[i].copy_(self._bt_pin[i], non_blocking=True)

    def _sync_sampling(self, seqs: list[SeqSchedule]) -> None:
        """把 CPU 采样参数写入页锁定缓冲，并缓存批级采样路径开关。"""
        key = tuple(
            (s.seq_id, s.temperature, s.top_p, s.top_k, s.min_p) for s in seqs
        )
        if key == self._samp_key:
            # 参数与请求顺序均未变时跳过四组 H2D 及批级开关重算。
            return
        self._samp_key = key
        bs = len(seqs)
        vocab = self.vocab_size
        temps = self._h_temp_np
        top_ps = self._h_top_p_np
        top_ks = self._h_top_k_np
        min_ps = self._h_min_p_np
        for i, s in enumerate(seqs):
            # None 表示该过滤器禁用；写成恒等值，方便 GPU sampler 无额外逐请求分支。
            temps[i] = s.temperature
            top_ps[i] = 1.0 if s.top_p is None else s.top_p
            top_ks[i] = (
                vocab if (s.top_k is None or s.top_k <= 0) else min(s.top_k, vocab)
            )
            min_ps[i] = 0.0 if s.min_p is None else s.min_p
        _h2d(self.temperatures, self._h_temp, bs)
        _h2d(self.top_ps, self._h_top_p, bs)
        _h2d(self.top_ks, self._h_top_k, bs)
        _h2d(self.min_ps, self._h_min_p, bs)

        # 以下判断只读取 CPU NumPy [bs]，避免 GPU .item() 造成主机等待同步。
        # 标量开关用于选择整批 kernel 路径；每请求阈值仍由上面的 GPU [bs] 张量控制。
        t = temps[:bs]
        k = top_ks[:bs]
        p = top_ps[:bs]
        m = min_ps[:bs]
        self.all_greedy = bool(np.all(t <= 1e-5))
        self.any_greedy = bool(np.any(t <= 1e-5))
        self.use_top_k = bool(np.any(k < vocab))
        self.use_top_p = bool(np.any(p < 1.0))
        self.use_min_p = bool(np.any(m > 0.0))
        self.max_top_k = int(k.max()) if self.use_top_k else 0
