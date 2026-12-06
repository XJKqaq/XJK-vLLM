# XJK-vLLM

面向稠密模型和 Mixture of Experts（MoE）模型的推理引擎，包含连续批处理、KV Cache、前缀缓存、张量并行（TP）、流水线并行（PP）和专家并行（EP）。

## 运行

在项目根目录中执行命令。运行前需准备与设备匹配的 PyTorch/CUDA、FlashAttention、FlashInfer、Triton 及 `requirements.txt` 中的依赖。

默认模型为 `Qwen1.5-MoE-A2.7B`，默认本地权重目录为 `~/huggingface/Qwen1.5-MoE-A2.7B`。可通过 `--model` 指定模型目录。

```bash
python run.py --model /path/to/model
python run.py --model /path/to/model --tp 2 --ep
python run.py --model /path/to/model --cg --compile
```

`config.yaml` 提供默认配置，命令行参数覆盖配置文件。默认使用 eager 执行；`--cg` 启用 decode CUDA Graph，`--compile` 启用 prefill 编译。首次编译和 Graph 捕获需要额外时间与显存。

## 调试入口

- `debug_tp2.py`：TP=2 / PP=1 的 eager 调试。
- `debug_pp2.py`：两层 MoE 模型的 PP=2 调试。
- `debug_pp2_tp2.py`：Qwen3-30B-A3B 的 TP=2 / PP=2 混合并行调试。
- `debug_pp2_compile_cg.py`：PP、radix 前缀缓存、compile 和 CUDA Graph 联合调试。
- `run_torchrun.py`：通过 torchrun 启动分布式推理。

调试脚本包含各自的模型、GPU 和请求默认配置，运行前应按本机环境调整。调试多个进程时，暂停一个 rank 可能使其他 rank 等待。

## 代码结构

```text
XJK-vLLM/
├── run.py                 # 推理入口
├── run_torchrun.py        # torchrun 入口
├── config.yaml            # 默认运行配置
├── src/
│   ├── control/           # 引擎、调度和执行控制
│   ├── compute/           # Worker、模型、层与 KV 运算
│   ├── data/              # 请求、块管理和前缀缓存
│   ├── distributed/       # 通信和并行组
│   ├── moe/               # 稀疏专家、路由和融合算子
│   └── utils/             # CUDA 环境和性能分析工具
├── utils/                 # 模型路径、权重加载和入口工具
├── tests/                 # 单元、GPU 和分布式测试
├── bench/                 # 吞吐和跨引擎对比脚本
└── tools/                 # 小模型生成和数值验证工具
```

## 测试与基准

```bash
PYTHONPATH=. python -m pytest tests/unit -q
PYTHONPATH=. python -m pytest tests/gpu -q -m 'not slow'
PYTHONPATH=. python -m pytest tests/distributed -q
python bench/compare_engines.py --engine xjk \
  --model /path/to/model --out results/xjk.jsonl
```

GPU 和分布式测试需要对应设备及模型权重。基准脚本中的本引擎标识为 `xjk`，`--xjk-root` 指向项目根目录。

测试说明见 [tests/README.md](tests/README.md)，基准说明见 [bench/README.md](bench/README.md)。与官方 vLLM 或 nano-vLLM 对比时，需自行准备对应环境和模型；性能数据应以实际运行结果为准。
