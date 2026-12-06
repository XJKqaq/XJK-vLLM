from __future__ import annotations

import torch

from ..config import EngineConfig
from ..data import SchedulerOutput, SeqSchedule
from ..distributed import (
    IntermediateTensors,
    get_pp_group,
    get_tp_group,
    get_world_group,
    recv_tensors,
    send_tensors,
)
from .batch import Batch
from .cuda_graph import CUDAGraphRunner
from .kv_pool import KVPool
from .layers.attention import AttnInputs, AttnMetadata, attention_context
from .sampler import Sampler


class ModelRunner:
    def __init__(
        self,
        model,
        kv: KVPool,
        sampler: Sampler,
        *,
        config: EngineConfig,
        device: torch.device,
    ) -> None:
        self.model = model
        self.kv = kv
        self.sampler = sampler.to(device=device)
        self.config = config
        self.device = device
        self.block_size = kv.block_size
        self.kv_cache = kv.kv_cache
        self.dtype = kv.dtype
        self.hidden_size = config.hf_config.hidden_size
        self._meta = AttnMetadata(kv_cache=self.kv_cache)

        pp = get_pp_group()
        tp = get_tp_group()
        # pp.group_rank 是 stage 编号，tp.group_rank 是 stage 内的分片编号；DP 不在该 WORLD 内。
        self._pp_group = pp
        self.is_first_pp = pp.is_first_rank
        self.is_last_pp = pp.is_last_rank
        # 仅末 PP stage 的 TP rank0 负责读回采样结果。
        self.is_driver = self.is_last_pp and tp.group_rank == 0

        max_bs = min(config.max_num_seqs, 256)
        max_blocks = (config.context_len + self.block_size - 1) // self.block_size
        self.max_bs = max_bs
        self.batch = Batch(
            max_bs=max_bs,
            max_tokens=max(config.max_num_batched_tokens, max_bs),
            max_blocks=max_blocks,
            vocab_size=config.hf_config.vocab_size,
            device=device,
            block_size=self.block_size,
        )

        # piecewise CUDA Graph（对齐 vLLM #35162）：
        #   图外 recv → 图内 forward（读写静态 buffer）→ 图外 send
        # 与「整段 recv+层+send 录进一张图」相比：P2P 更稳，调度可与图解耦。
        # decode 的 PP 静态缓冲两项各 [max_bs,H]，H=hidden_size。
        self._pp_recv = self._make_pp_buffer(max_bs) if not self.is_first_pp else None
        self._pp_send = self._make_pp_buffer(max_bs) if not self.is_last_pp else None
        # 末 stage 的 decode 输出 [max_bs,H]，地址固定供 CUDA Graph replay 后采样。
        self._decode_out = (
            torch.zeros(max_bs, self.hidden_size, dtype=self.dtype, device=device)
            if self.is_last_pp
            else None
        )

        self._copy_stream = torch.cuda.Stream(device=device)
        self._copy_event = torch.cuda.Event()
        # CPU 采样暂存 [2*max_bs]：前 n_d 项为 decode，其后 n_p 项为 prefill。
        self._sample_cpu = torch.empty(max_bs * 2, dtype=torch.int64, pin_memory=True)

        self.cuda_graph_runner: CUDAGraphRunner | None = None
        if not config.enforce_eager:
            # capture 路径含 TP all-reduce / PP 边界，各 rank 先对齐再录，
            # 避免先到的 rank 卡在 warmup 的 NCCL 集合通信。
            world = get_world_group()
            if world.size > 1:
                # TP collective 必须各 rank 同时捕获；WORLD 屏障约束捕获的前后顺序。
                world.barrier()
            # The Qwen3 BF16 router uses fixed-order projection and decode
            # attention uses fixed split-K. Other models retain exact shapes.
            hf = config.hf_config
            allow_padding = (
                getattr(hf, "model_type", "") == "qwen3_moe"
                and self.dtype == torch.bfloat16
                and self.hidden_size == 2048
                and getattr(hf, "num_experts", 0) == 128
            )
            self.cuda_graph_runner = CUDAGraphRunner(
                CUDAGraphRunner.make_bs_list(max_bs, allow_padding=allow_padding),
                device, allow_padding=allow_padding,
            )
            self.cuda_graph_runner.capture(self._decode_body)
            if world.size > 1:
                world.barrier()

        self.prefill_fn = None
        if config.torch_compile:
            self.prefill_fn = self._build_compiled_prefill()

    def _make_pp_buffer(self, n: int) -> IntermediateTensors:
        # 每个张量 [n,H]，分别传本 stage 的 hidden_states 与 residual 给下一 stage。
        return IntermediateTensors(
            hidden_states=torch.empty(
                n, self.hidden_size, dtype=self.dtype, device=self.device
            ),
            residual=torch.empty(
                n, self.hidden_size, dtype=self.dtype, device=self.device
            ),
        )

    def _pp_dst(self) -> int:
        return self._pp_group.next_group_rank

    def _pp_src(self) -> int:
        return self._pp_group.prev_group_rank

    def _send_intermediate(self, out: IntermediateTensors) -> None:
        # PP 点对点发送两个 GPU 张量；同一 tp_rank 只与相邻 stage 的对应 rank 通信。
        send_tensors(
            (out["hidden_states"], out["residual"]),
            self._pp_dst(),
            self._pp_group,
        )

    def _recv_intermediate(self, n: int, *, static: bool = False) -> IntermediateTensors:
        buf = self._pp_recv if static else self._make_pp_buffer(n)
        # static=True 复用 CUDA Graph 的固定地址；eager/prefill 可按本轮 n 分配。
        h = buf["hidden_states"][:n]
        r = buf["residual"][:n]
        # 视图各 [n,H]，P2P 不负责扩容或重新排序 token。
        recv_tensors((h, r), self._pp_src(), self._pp_group)
        return IntermediateTensors(hidden_states=h, residual=r)

    @torch.inference_mode()
    def run_forward(self, sched: SchedulerOutput):
        """一步 sync 前向：decode 再 prefill；PP 为 lockstep 切层，非 1F1B。

        非末 PP stage 只做本段计算 + P2P，返回 None；末 stage 异步 D2H 采样 id。
        """
        d = self._run_decode(sched.decodes) if sched.decodes else None
        # 各 PP stage 均先 decode 后 prefill，保证阻塞 send/recv 的调用顺序完全一致。
        p = self._run_prefill(sched.prefills) if sched.prefills else None
        if not self.is_last_pp:
            return None
        return self._stage_samples(p, d)

    def _decode_attn(self, bs: int) -> AttnInputs:
        # slot/cache_seqlens [bs]；block_tables [bs,K]，K 为每序列最大物理块数。
        return AttnInputs(
            slot_mapping=self.batch.slot_mapping[:bs],
            is_prefill=False,
            cache_seqlens=self.batch.cache_seqlens[:bs],
            block_tables=self.batch.block_tables[:bs],
        )

    def _decode_body(self, bs: int):
        """仅本地 compute；PP recv/send 在 replay 前后执行。"""
        it = None
        if not self.is_first_pp:
            assert self._pp_recv is not None
            it = IntermediateTensors(
                hidden_states=self._pp_recv["hidden_states"][:bs],
                residual=self._pp_recv["residual"][:bs],
            )
            # 图内只读取事先收到的 [bs,H] 静态地址，不把跨卡 P2P 捕获进图。
        with attention_context(self._meta):
            out = self.model(
                self.batch.input_ids[:bs],
                self.batch.positions[:bs],
                self._decode_attn(bs),
                it,
            )
        if self.is_last_pp:
            self._decode_out[:bs] = out
            # 末 stage out [bs,H]；复制到稳定地址后 CUDA Graph 的输出指针保持不变。
            return self._decode_out[:bs]
        assert self._pp_send is not None
        self._pp_send["hidden_states"][:bs].copy_(out["hidden_states"])
        # 中间 stage 输出两项 [bs,H]，先写静态 buffer，replay 完毕后图外发送。
        self._pp_send["residual"][:bs].copy_(out["residual"])
        return out

    def _run_decode(self, seqs: list[SeqSchedule]):
        if not seqs:
            return None
        bs = len(seqs)
        use_graph = (
            self.cuda_graph_runner is not None
            and self.cuda_graph_runner.can_replay(bs)
        )
        pad_to = self.cuda_graph_runner._pad_bs(bs) if use_graph else None
        self.batch.build_decode(seqs, pad_to=pad_to)

        if use_graph:
            if not self.is_first_pp:
                self._recv_intermediate(bs, static=True)
                # 阻塞接收先于图重放；上游当前步写好的激活进入图的固定输入地址。
            hidden, _ = self.cuda_graph_runner.replay(bs)
            if not self.is_last_pp:
                self._send_intermediate(
                    IntermediateTensors(
                        hidden_states=self._pp_send["hidden_states"][:bs],
                        residual=self._pp_send["residual"][:bs],
                    )
                )
                return None
            hidden = hidden[:bs]
        else:
            it = self._recv_intermediate(bs) if not self.is_first_pp else None
            # eager 路径也遵循同一 PP 次序，但无需图静态地址。
            with attention_context(self._meta):
                hidden = self.model(
                    self.batch.input_ids[:bs],
                    self.batch.positions[:bs],
                    self._decode_attn(bs),
                    it,
                )
            if not self.is_last_pp:
                self._send_intermediate(hidden)
                return None

        return self._sample_logits(hidden, bs)

    def _prefill_attn(
        self,
        bs: int,
        n_tokens: int,
        max_q: int,
        max_k: int,
        has_cache: bool,
    ) -> AttnInputs:
        # n_tokens=Σchunk 长度；slot [n_tokens]，cu_q/cu_k [bs+1]，可选块表 [bs,K]。
        return AttnInputs(
            slot_mapping=self.batch.slot_mapping[:n_tokens],
            is_prefill=True,
            cu_seqlens_q=self.batch.cu_seqlens_q[: bs + 1],
            cu_seqlens_k=self.batch.cu_seqlens_k[: bs + 1],
            max_seqlen_q=max_q,
            max_seqlen_k=max_k,
            block_tables=self.batch.block_tables[:bs] if has_cache else None,
        )

    def _run_prefill(self, seqs: list[SeqSchedule]):
        if not seqs:
            return None
        n_tokens, max_q, max_k, has_cache = self.batch.build_prefill(seqs)
        # Batch 将不同长度的 chunk 打平；max_q/max_k 是 kernel 所需的本批最大长度。
        bs = len(seqs)
        it = self._recv_intermediate(n_tokens) if not self.is_first_pp else None

        if self.prefill_fn is not None and all(
            s.num_cached_tokens == 0 for s in seqs
        ):
            # 编译路径仅适用无历史 KV 的 prefill；含缓存前缀则走显式 paged attention。
            with attention_context(self._meta):
                hidden = self.prefill_fn(
                    self.batch.input_ids[:n_tokens],
                    self.batch.positions[:n_tokens],
                    self.batch.slot_mapping[:n_tokens],
                    self.batch.cu_seqlens_q[: bs + 1],
                    max_q,
                    it,
                )
        else:
            with attention_context(self._meta):
                hidden = self.model(
                    self.batch.input_ids[:n_tokens],
                    self.batch.positions[:n_tokens],
                    self._prefill_attn(bs, n_tokens, max_q, max_k, has_cache),
                    it,
                )

        if not self.is_last_pp:
            self._send_intermediate(hidden)
            return None
        if not any(s.need_sample for s in seqs):
            # chunked prefill 的中间段只写 KV；driver 返回占位 ID 保持结果槽与 bs 对齐。
            if not self.is_driver:
                return None
            return torch.zeros(bs, dtype=torch.int64, device=self.device)
        last = self.batch.cu_seqlens_q[1 : bs + 1] - 1
        # last [bs] 是每条 chunk 在扁平 hidden [n_tokens,H] 中最后一个 token 的索引。
        return self._sample_logits(hidden[last], bs)

    def _sample_logits(self, hidden: torch.Tensor, bs: int) -> torch.Tensor | None:
        # hidden [bs,H]；TP 各分片仍需参加 argmax/logits 的 collective，只有 tp0 消费结果。
        if self.batch.all_greedy:
            ids = self.model.argmax(hidden)
            if not self.is_driver:
                return None
            return ids
        logits = self.model.compute_logits(hidden)
        # ParallelLMHead 在 TP all-gather 后裁剪填充列，返回完整 [bs,V] 给 Sampler。
        if not self.is_driver:
            return None
        return self._sample(bs, logits)

    def _sample(self, bs: int, logits: torch.Tensor) -> torch.Tensor:
        return self.sampler(
            logits,
            self.batch.temperatures[:bs],
            top_ps=self.batch.top_ps[:bs],
            top_ks=self.batch.top_ks[:bs],
            min_ps=self.batch.min_ps[:bs],
            all_greedy=self.batch.all_greedy,
            any_greedy=self.batch.any_greedy,
            use_top_k=self.batch.use_top_k,
            use_top_p=self.batch.use_top_p,
            use_min_p=self.batch.use_min_p,
            max_top_k=self.batch.max_top_k,
        )

    def _stage_samples(
        self, p: torch.Tensor | None, d: torch.Tensor | None
    ) -> tuple[int, int]:
        # 将 GPU 上已产出的采样 ID 异步暂存到 CPU，返回计数供后续 read_samples 读取。
        # p / d 为 prefill / decode 的 int64 张量，形状分别为 [n_p] / [n_d]；
        # None 表示该类没有输出，prefill 结果还可能包含中间 chunk 的占位 ID。
        n_p = 0 if p is None else p.numel()#prefill 输出的 token 数量
        n_d = 0 if d is None else d.numel()#decode 输出的 token 数量
        need = n_p + n_d
        if need > self._sample_cpu.numel():
            # 复用 CPU 页锁定缓冲区，容量不足时扩容；pin_memory 支持异步 GPU→CPU 拷贝。
            self._sample_cpu = torch.empty(need, dtype=torch.int64, pin_memory=True)
        cur = torch.cuda.current_stream()
        # 给拷贝流加入依赖：等当前计算流此前的工作完成后再拷贝，确保 GPU ID 已写好。
        # wait_stream 在 GPU 流之间建立顺序，此处不阻塞 CPU 等待计算完成。
        self._copy_stream.wait_stream(cur)
        # 在专用拷贝流排入 D2H 操作；CPU 缓冲区有效布局为 [decode IDs | prefill IDs]。
        with torch.cuda.stream(self._copy_stream):
            if d is not None:
                self._sample_cpu[:n_d].copy_(d, non_blocking=True) #这里的 non_blocking=True 表示：发起 GPU→CPU 拷贝后，CPU 尽量立即继续执行，不等待拷贝完成。
            if p is not None:
                self._sample_cpu[n_d : n_d + n_p].copy_(p, non_blocking=True)
        # 在拷贝之后记录事件；record 本身不等待，read_samples 用 synchronize 等待完成，
        # 再调用 tolist()，保证 CPU 读到本轮完整结果。
        self._copy_event.record(self._copy_stream)
        # 返回顺序是 (prefill 数, decode 数)，与 CPU 缓冲区的存储顺序不同；此时拷贝可能未完成。
        return n_p, n_d

    def read_samples(self, n_p: int, n_d: int) -> tuple[list[int], list[int]]:
        self._copy_event.synchronize()
        p_ids = self._sample_cpu[n_d : n_d + n_p].tolist() if n_p else []
        d_ids = self._sample_cpu[:n_d].tolist() if n_d else []
        return p_ids, d_ids

    def _resolve_compile_mode(self) -> str:
        """单卡 / 仅 PP 用用户 mode；含 TP 时用 max-autotune-no-cudagraphs。"""
        if get_tp_group().size == 1:
            return self.config.compile_mode
        return "max-autotune-no-cudagraphs"

    def _prefill_forward(
        self,
        input_ids,
        positions,
        slot_mapping,
        cu_seqlens,
        max_seqlen,
        intermediate_tensors,
    ):
        # 编译热身用无缓存前缀输入：input_ids/positions/slot_mapping [T]、cu_seqlens [B+1]。
        attn = AttnInputs(
            slot_mapping=slot_mapping,
            is_prefill=True,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
        )
        return self.model(input_ids, positions, attn, intermediate_tensors)

    def _build_compiled_prefill(self):
        # Keep the requested mode's optimizations, but do not substitute tuned
        # Triton GEMMs for eager ATen projections: BF16 rounding differences
        # can propagate through attention and change greedy output tokens.
        # Per-call options avoid mutating process-global Inductor configuration.
        options = dict(torch._inductor.list_mode_options(self._resolve_compile_mode()))
        options["max_autotune_gemm_backends"] = "ATEN"
        fn = torch.compile(
            self._prefill_forward,
            options=options,
            dynamic=self.config.compile_dynamic,
        )
        n = min(256, self.config.context_len)
        ids = torch.arange(1, n + 1, dtype=torch.int64, device=self.device)
        # 热身构造 [n] token/position/slot 与 [2] 的单序列 varlen 边界。
        pos = torch.arange(n, dtype=torch.int64, device=self.device)
        cu = torch.tensor([0, n], dtype=torch.int32, device=self.device)
        sm = torch.arange(n, dtype=torch.int32, device=self.device)
        it = self._make_pp_buffer(n) if not self.is_first_pp else None
        with attention_context(self._meta), torch.inference_mode():
            fn(ids, pos, sm, cu, n, it)
        torch.cuda.synchronize()
        self.kv_cache.zero_()
        # 热身完成后清除探测时写入的 KV。
        return fn

    def destroy(self) -> None:
        if self.cuda_graph_runner is not None:
            self.cuda_graph_runner.destroy()
            self.cuda_graph_runner = None
        self.prefill_fn = None
