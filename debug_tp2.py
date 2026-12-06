"""双卡 MoE TP=2、PP=1 的纯 eager 批量调试入口，不做预热。

服务器项目根目录下运行：
    source activate.sh
    python debug_tp2.py
    python debug_tp2.py --prompts "介绍一下长城|介绍一下故宫|介绍一下黄河"
    python debug_tp2.py --prompt "The capital of France is"

未显式设置 CUDA_VISIBLE_DEVICES 时，默认使用物理 GPU 0、2。

默认模型为 Qwen3-MoE-2L-Random，随机权重的两层模型。
默认同时提交三条 prompt；--prompt 可切回单条请求。
MoE 默认用 Triton，避免调试首次启动时编译整套 CUTLASS；可用 --moe-backend 切换。
建议断点：本文件 engine.step、Scheduler.schedule、Worker.execute_model、
ModelRunner._run_prefill / _run_decode、tensor_model_parallel_all_reduce。
VS Code 需启用 subProcess，才能调试另一张卡的 Worker。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# 逻辑设备 [0, 1] 映射到服务器物理 GPU [0, 2]；显式环境变量优先。
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,2")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]

# 在导入 Torch / FlashInfer 前准备 JIT 工具；尊重已有 CUDA_HOME。
if "CUDA_HOME" not in os.environ and Path("/usr/local/cuda-12.8").is_dir():
    os.environ["CUDA_HOME"] = "/usr/local/cuda-12.8"
if os.environ.get("CUDA_HOME"):
    os.environ["PATH"] = os.pathsep.join(
        [str(Path(os.environ["CUDA_HOME"]) / "bin"), os.environ.get("PATH", "")]
    )
os.environ.setdefault("MAX_JOBS", "2")
os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")

DEFAULT_MODEL = str(Path.home() / "huggingface" / "Qwen3-MoE-2L-Random")
DEFAULT_PROMPTS = ["介绍一下长城", "介绍一下故宫", "介绍一下黄河"]


def main() -> None:
    parser = argparse.ArgumentParser(description="xjk TP=2 / PP=1，纯 eager")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--moe-backend", choices=("triton", "auto", "cutlass"), default="triton")
    prompt_args = parser.add_mutually_exclusive_group()
    prompt_args.add_argument("--prompt", help="显式指定单条 prompt")
    prompt_args.add_argument("--prompts", help="批量 prompt，用 | 分隔")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--port", type=int, default=29631)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    prompts = (
        [args.prompt] if args.prompt is not None
        else [p.strip() for p in args.prompts.split("|")] if args.prompts is not None
        else list(DEFAULT_PROMPTS)
    )
    if not all(prompt.strip() for prompt in prompts):
        parser.error("prompts cannot contain empty prompts")

    from model_hub import resolve_model_path
    from src import Engine, EngineConfig, SamplingParams

    config = EngineConfig(
        model=str(resolve_model_path(args.model)),
        tp_size=2,
        pp_size=1,
        dp_size=1,
        moe_backend=args.moe_backend,
        device_ids=[0, 1],
        enforce_eager=True,       # 关闭 CUDA Graph。
        torch_compile=False,     # prefill / decode 都不走 torch.compile。
        context_len=1024,
        max_num_seqs=max(4, len(prompts)),
        max_num_batched_tokens=1024,
        kvcache_block_size=256,
        num_kvcache_blocks=32,
        gpu_memory_utilization=0.75,
        prefix_backend="none",
        master_addr="127.0.0.2",  # 本机 TCP，避免调试中断后的 FileStore 残留。
        nccl_port=args.port,
        master_port=args.port,
    )
    print(f"TP=2, PP=1, physical GPUs={os.environ['CUDA_VISIBLE_DEVICES']}, logical GPUs=[0, 1], eager=True, compile=False, moe={args.moe_backend}", flush=True)
    print(f"Batch requests: {len(prompts)}", flush=True)
    engine = Engine(config)
    try:
        sampling = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
        # 先将整批请求全部入队，第一次 step 才开始批调度和前向。
        seqs = [engine.add_request(prompt, sampling) for prompt in prompts]
        while not all(seq.is_finished for seq in seqs):
            engine.step()  # 从这里进入调度、前向、TP 通信及采样。
        for index, (prompt, seq) in enumerate(zip(prompts, seqs), start=1):
            tokens = seq.token_ids[seq.num_prompt_tokens:]
            print(f"\n[{index}/{len(prompts)}] Prompt: {prompt}")
            print(f"Completion: {engine.tokenizer.decode(tokens)}")
            print(f"Generated tokens: {len(tokens)}", flush=True)
    finally:
        engine.destroy()


if __name__ == "__main__":
    main()
