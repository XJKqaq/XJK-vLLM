"""两层 MoE：TP=1 / PP=2，纯 eager，无需命令行参数。

服务器项目根目录运行：
    source activate.sh
    python debug_pp2.py

调试配置集中在下方常量和 main 中的 EngineConfig。
物理 GPU 1、2 分别运行 stage 0、1，每个 stage 一层。
建议从 engine.step 下断点，跟进 Worker.execute_model、
ModelRunner._run_prefill / _run_decode、PP 发送/接收及采样。
VS Code 启用 subProcess，可调试第二个 stage。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

MODEL = Path.home() / "huggingface" / "Qwen3-MoE-2L-Random"
PHYSICAL_GPUS = "1,2"
PROMPTS = ["介绍一下长城", "介绍一下故宫", "介绍一下黄河"]
MAX_NEW_TOKENS = 8
PORT = 29634

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

# 必须在导入 Torch 前固定双卡，覆盖 activate.sh 中的四卡默认值。
os.environ["CUDA_VISIBLE_DEVICES"] = PHYSICAL_GPUS
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
if "CUDA_HOME" not in os.environ:
    cuda_home = Path.home() / ".local" / "cuda-12.6"
    if cuda_home.is_dir():
        os.environ["CUDA_HOME"] = str(cuda_home)
if os.environ.get("CUDA_HOME"):
    os.environ["PATH"] = os.pathsep.join(
        [str(Path(os.environ["CUDA_HOME"]) / "bin"), os.environ.get("PATH", "")]
    )
os.environ.setdefault("MAX_JOBS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")


def main() -> None:
    from src import Engine, EngineConfig, SamplingParams

    config = EngineConfig(
        model=str(MODEL),
        dtype="bfloat16",
        tp_size=1,
        pp_size=2,
        dp_size=1,
        device_ids=[0, 1],
        pp_layer_counts=[1, 1],
        enforce_eager=True,  # 关闭 CUDA Graph。
        torch_compile=False,
        moe_backend="triton",
        context_len=1024,
        max_num_seqs=max(4, len(PROMPTS)),
        max_num_batched_tokens=1024,
        kvcache_block_size=256,
        num_kvcache_blocks=32,
        gpu_memory_utilization=0.75,
        prefix_backend="radix",
        master_addr="127.0.0.2",
        master_port=PORT,
        nccl_port=PORT,
    )
    print(f"Model: {MODEL}", flush=True)
    print(f"TP=1, PP=2, physical GPUs={PHYSICAL_GPUS}, "
          "layers=[1, 1], compile=False, CUDA Graph=False", flush=True)
    engine = Engine(config)
    try:
        sampling = SamplingParams(
            temperature=0.0, max_tokens=MAX_NEW_TOKENS, ignore_eos=True,
        )
        # 整批入队后直接 step，不做预热，便于从第一次前向开始调试。
        seqs = [engine.add_request(prompt, sampling) for prompt in PROMPTS]
        while not all(seq.is_finished for seq in seqs):
            engine.step()  # 调度 → stage 0 → PP 传输 → stage 1 → 采样。
        for prompt, seq in zip(PROMPTS, seqs):
            tokens = seq.token_ids[seq.num_prompt_tokens:]
            print(f"\nPrompt: {prompt}")
            print(f"Completion: {engine.tokenizer.decode(tokens)}")
            print(f"Generated tokens: {len(tokens)}", flush=True)
    finally:
        engine.destroy()


if __name__ == "__main__":
    main()
