"""xjk TP=1 / PP=2：批量 prompt + radix + prefill compile + decode CUDA Graph。

项目根目录下运行（先激活安装了 xjk 依赖的 Python 环境）：
    python debug_pp2_compile_cg.py
    python debug_pp2_compile_cg.py --prompts "介绍一下长城|介绍一下故宫"
    python debug_pp2_compile_cg.py --no-compile
    python debug_pp2_compile_cg.py --no-cg --rounds 1

默认模型为 Qwen3-MoE-2L-Random，默认使用物理 GPU 0,2。
默认给三条 prompt 加上同一块 256-token 测试前缀，连续跑两轮且不清 KV：
第一轮无缓存 prefill 走 compile，第二轮命中 radix 后走 eager paged prefill；
两轮 decode 都走 CUDA Graph。显式 --prompt / --prompts 按原文编码，不加前缀，
不足 256 tokens 的 prompt 不会命中整块 radix 缓存。

断点：trace_compute 内的边界、ModelRunner._build_compiled_prefill / _run_prefill /
_run_decode、CUDAGraphRunner.capture / replay、_send_intermediate / _recv_intermediate。
边界日志只安装在 driver（PP stage 0）；VS Code 启用 subProcess 可调试 stage 1。
CUDA Graph replay 不会逐层执行 Python；初始化包含正式 capture 和 compile 预热。
本入口使用静态形状编译，避开当前 MoE Triton launch 元参数的动态符号追踪异常；
不同 prefill 形状会分别编译，首次运行可能耗时较长。
默认 TORCHINDUCTOR_COMPILE_THREADS=1，避免 debugpy 为 Inductor 编译进程池启动大量调试会话；
PP worker 仍可通过 subProcess 调试，某个 stage 暂停时其他 rank 可能等待它继续。
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import wraps
import os

# 本入口仍使用 TP=1 / PP=2，独立保留双卡默认值；显式环境变量优先。
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,2")

from debug_tp2 import DEFAULT_MODEL, DEFAULT_PROMPTS

# 必须早于 Torch / Inductor 导入；MAX_JOBS 只限制扩展构建，不能限制 Inductor 编译进程池。
# 单线程让编译在当前进程执行，保留 PP worker 调试，同时避免 debugpy 附加几十个编译子进程。
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--moe-backend", choices=("triton", "auto", "cutlass"), default="triton")
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("--prompt", help="单条 prompt，不添加测试前缀")
    prompts.add_argument("--prompts", help="批量 prompt，用 | 分隔，不添加测试前缀")
    parser.add_argument("--max-new-tokens", type=int, default=8, help="忽略 EOS，默认生成 8 tokens")
    parser.add_argument("--rounds", type=int, default=2, help="同一批 prompt 重复轮数，共享 radix 缓存")
    parser.add_argument("--no-compile", action="store_true", help="关闭 prefill torch.compile")
    parser.add_argument("--no-cg", action="store_true", help="关闭 decode CUDA Graph")
    parser.add_argument("--compile-mode", default="max-autotune-no-cudagraphs",
                        choices=("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
                        help="默认只编译 prefill，由引擎显式管理 decode CUDA Graph")
    parser.add_argument("--port", type=int, default=29633)
    args = parser.parse_args(argv)
    if args.max_new_tokens < 1 or args.rounds < 1:
        parser.error("--max-new-tokens and --rounds must be positive")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    args.prompts = (
        [args.prompt] if args.prompt is not None
        else [p.strip() for p in args.prompts.split("|")] if args.prompts is not None
        else None
    )
    if args.prompts is not None and not all(p.strip() for p in args.prompts):
        parser.error("prompts cannot contain empty prompts")
    return args


@contextmanager
def trace_compute(log=print):
    """临时记录 driver 的真实调用边界及每个请求分配时的 radix 命中数。"""
    from src.compute.cuda_graph import CUDAGraphRunner
    from src.compute.model_runner import ModelRunner
    from src.data import KVManager

    originals = []
    prefix_hits = {}

    def wrap(cls, name, callback):
        original = getattr(cls, name)

        @wraps(original)
        def traced(self, *args, **kwargs):
            return callback(original, self, *args, **kwargs)

        originals.append((cls, name, original))
        setattr(cls, name, traced)

    def capture(original, self, body):
        log(f"[stage 0/init] CUDA Graph capture: batch sizes={self.bs_list}", flush=True)
        result = original(self, body)
        log(f"[stage 0/init] captured graphs={len(self.graphs)}", flush=True)
        return result

    def compile_prefill(original, self):
        log(f"[stage 0/init] prefill compile/warmup: mode={self._resolve_compile_mode()}, "
            f"dynamic={self.config.compile_dynamic}", flush=True)
        result = original(self)
        log("[stage 0/init] prefill compile/warmup complete", flush=True)
        return result

    def prefill(original, self, seqs):
        compiled = self.prefill_fn is not None and all(s.num_cached_tokens == 0 for s in seqs)
        log(f"[stage 0/prefill] requests={len(seqs)}, path={'compiled' if compiled else 'eager'}, "
            f"cached={[s.num_cached_tokens for s in seqs]}", flush=True)
        return original(self, seqs)

    def decode(original, self, seqs):
        use_graph = self.cuda_graph_runner is not None and self.cuda_graph_runner.can_replay(len(seqs))
        log(f"[stage 0/decode] requests={len(seqs)}, path={'CUDA Graph' if use_graph else 'eager'}", flush=True)
        return original(self, seqs)

    def replay(original, self, bs):
        log(f"[stage 0/decode] replay: requests={bs}, captured batch={self._pad_bs(bs)}", flush=True)
        return original(self, bs)

    def allocate(original, self, seq):
        result = original(self, seq)
        # 分配时的命中数才是 radix 复用量；后续 num_cached_tokens 还包含新计算的 KV。
        prefix_hits[seq.seq_id] = seq.num_cached_tokens
        log(f"[radix] seq={seq.seq_id}, hit_tokens={seq.num_cached_tokens}", flush=True)
        return result

    try:
        wrap(CUDAGraphRunner, "capture", capture)
        wrap(CUDAGraphRunner, "replay", replay)
        wrap(ModelRunner, "_build_compiled_prefill", compile_prefill)
        wrap(ModelRunner, "_run_prefill", prefill)
        wrap(ModelRunner, "_run_decode", decode)
        wrap(KVManager, "allocate", allocate)
        yield prefix_hits
    finally:
        for cls, name, original in reversed(originals):
            setattr(cls, name, original)


def prepare_prompts(engine, args):
    labels = args.prompts if args.prompts is not None else DEFAULT_PROMPTS
    prompts = [engine.tokenizer.encode(p) for p in labels]
    if args.prompts is None:
        # 按 token 拼接，保证公共前缀恰好一整块，不依赖中文字符数或 BPE 边界。
        seed = engine.tokenizer.encode("这是用于流水线并行和前缀缓存测试的共同上下文。\n")
        if not seed:
            raise ValueError("tokenizer returned an empty test prefix")
        prefix = (seed * ((engine.block_size + len(seed) - 1) // len(seed)))[:engine.block_size]
        prompts = [prefix + ids for ids in prompts]
        print(f"[prompts] prepended shared test prefix: {len(prefix)} tokens", flush=True)
    lengths = [len(ids) for ids in prompts]
    if any(n == 0 or n + args.max_new_tokens > engine.context_len for n in lengths):
        raise ValueError(f"prompt lengths={lengths} + max_new_tokens={args.max_new_tokens} "
                         f"must fit context_len={engine.context_len}; empty prompts are invalid")
    print(f"[prompts] batch={len(prompts)}, token lengths={lengths}", flush=True)
    if all(n < engine.block_size for n in lengths):
        print(f"[radix] prompts shorter than block_size={engine.block_size}; no full-block hits expected", flush=True)
    return labels, prompts


def main() -> None:
    args = parse_args()
    # --help / 参数检查不需要加载 Torch、模型或初始化 CUDA。
    from model_hub import resolve_model_path
    from src import Engine, EngineConfig, SamplingParams

    config = EngineConfig(
        model=str(resolve_model_path(args.model)),
        tp_size=1, pp_size=2, dp_size=1,
        device_ids=[0, 1],
        moe_backend=args.moe_backend,
        enforce_eager=args.no_cg,
        torch_compile=not args.no_compile,
        compile_mode=args.compile_mode,
        # dynamic=True 会将 MoE 的 num_warps 等 launch 元参数变成 SymInt，
        # 当前 Dynamo 无法处理；固定形状调试使用静态编译，不关闭 compile。
        compile_dynamic=False,
        context_len=1024,
        max_num_seqs=max(4, len(args.prompts or DEFAULT_PROMPTS)),
        max_num_batched_tokens=1024,
        kvcache_block_size=256,
        num_kvcache_blocks=32,
        gpu_memory_utilization=0.75,
        prefix_backend="radix",
        master_addr="127.0.0.2",
        nccl_port=args.port,
        master_port=args.port,
    )
    if config.enforce_eager and not args.no_cg:
        raise RuntimeError("CUDA Graph was disabled by VLLM_MOE_FORCE_EAGER; unset it or use --no-cg")
    print(f"[config] TP=1, PP=2, physical GPUs={os.environ['CUDA_VISIBLE_DEVICES']}, "
          f"logical GPUs=[0, 1], compile={config.torch_compile}, "
          f"CUDA Graph={not config.enforce_eager}, prefix=radix, moe={config.moe_backend}, "
          f"compiler_threads={os.environ['TORCHINDUCTOR_COMPILE_THREADS']}", flush=True)
    with trace_compute() as prefix_hits:
        engine = Engine(config)
        try:
            labels, prompts = prepare_prompts(engine, args)
            sampling = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, ignore_eos=True)
            for round_index in range(1, args.rounds + 1):
                print(f"\n[round {round_index}/{args.rounds}] submit batch (KV cache retained)", flush=True)
                # 整批入队再 step；不要逐条 generate，否则测不到批量前向。
                seqs = [engine.add_request(ids, sampling) for ids in prompts]
                while not all(seq.is_finished for seq in seqs):
                    engine.step()  # 调度 → stage 0 → P2P → stage 1 → 采样。
                hits = [prefix_hits.get(seq.seq_id, 0) for seq in seqs]
                print(f"[round {round_index}] radix hit tokens per request={hits}, total={sum(hits)}", flush=True)
                for index, (label, seq) in enumerate(zip(labels, seqs), start=1):
                    tokens = seq.token_ids[seq.num_prompt_tokens:]
                    print(f"[{index}/{len(seqs)}] Prompt: {label}\n"
                          f"Completion: {engine.tokenizer.decode(tokens)}\nGenerated tokens: {len(tokens)}", flush=True)
        finally:
            engine.destroy()


if __name__ == "__main__":
    main()
