"""完整 Qwen3-30B-A3B：TP=2、PP=2、batch=4、radix，纯 eager 调试。

服务器项目根目录下运行：
    source activate.sh
    python debug_pp2_tp2.py
    python debug_pp2_tp2.py --loop  # 模型常驻，持续提交 batch=4。
    python debug_pp2_tp2.py --prompts "介绍一下长城|介绍一下故宫|介绍一下黄河|介绍一下长江"
    python debug_pp2_tp2.py --prompt "The capital of France is"

未显式设置 CUDA_VISIBLE_DEVICES 时，默认使用物理 GPU 0、1、2、3。
需要四张可见 GPU；每个 PP stage 使用两张卡进行 TP。

默认使用正式 BF16 权重 ~/huggingface/Qwen3-30B-A3B，48 层，每个 stage 24 层。
默认启用 radix，同时提交四条 prompt，各生成 128 tokens（忽略 EOS）。
沿用 2026-10-30 的上下文 / token 预算 / KV 配置，MoE 默认用 Triton。
--prompt 可切回单条请求；短于 256 tokens 的 prompt 不会命中整块 radix 缓存。
建议断点：本文件 engine.step、Worker.execute_model、ModelRunner 的 PP
发送/接收、send_tensors / recv_tensors。最后一个 stage 负责采样。
逻辑 GPU [0, 1] 属于 stage 0，[2, 3] 属于 stage 1；TP 组为 [0, 1] / [2, 3]，
PP 组为 [0, 2] / [1, 3]。VS Code 需启用 subProcess，才能调试其余 Worker。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from time import perf_counter

# 四个逻辑设备按 CUDA_VISIBLE_DEVICES 的顺序映射；显式环境变量优先。
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2,3")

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

DEFAULT_MODEL = str(Path.home() / "huggingface" / "Qwen3-30B-A3B")
DEFAULT_PROMPTS = ["介绍一下长城", "介绍一下故宫", "介绍一下黄河", "介绍一下长江"]
DEFAULT_PROMPT_BATCHES = [
    [
        "介绍一下长城",
        "介绍一下故宫",
        "介绍一下黄河",
        "介绍一下长江"
    ],
    [
        "一个水池有两个进水管，单独注满分别需要6小时和8小时，同时打开需要多久？请分步计算。",
        "比较张量并行和流水线并行的通信方式，并举一个四张GPU的例子。",
        "为什么矩阵乘法的分块计算能提高GPU性能？请从数据复用角度解释。",
        "某商品先涨价20%，再降价20%，最终价格相比原价变化多少？请解释。"
    ],
    [
        "用Python实现二分查找，并解释边界条件。",
        "用Python实现一个LRU缓存，要求get和put的平均时间复杂度为O(1)。",
        "解释下面代码的输出：a = [[0] * 3] * 2; a[0][0] = 1; print(a)。",
        "给出一个PyTorch矩阵乘法示例，说明输入、权重和输出的形状。"
    ],
    [
        "请阅读下面的项目记录，概括其目标、实验变量和下一步计划。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n\n请重点分析第1项：显存组成",
        "请阅读下面的项目记录，概括其目标、实验变量和下一步计划。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n\n请重点分析第2项：流水线阶段的等待",
        "请阅读下面的项目记录，概括其目标、实验变量和下一步计划。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n\n请重点分析第3项：前缀缓存的作用",
        "请阅读下面的项目记录，概括其目标、实验变量和下一步计划。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n项目使用四张RTX 4090运行Qwen3 MoE模型，设置TP=2、PP=2，每批四条请求。当前启用radix前缀缓存，采用eager执行。我们记录每张卡的显存占用、GPU利用率和每轮生成耗时，比较短问题、推理问题、代码问题与长文本输入的差异。后续将比较不同MoE算子实现的性能。\n\n请重点分析第4项：如何设计公平的算子对比实验"
    ],
    [
        "主题：GPU推理中的显存带宽瓶颈与计算瓶颈。任务：用初学者能理解的语言解释核心原理，并给出一个具体例子。",
        "主题：GPU推理中的显存带宽瓶颈与计算瓶颈。任务：列出三个常见误区，分别解释错误原因和正确做法。",
        "主题：GPU推理中的显存带宽瓶颈与计算瓶颈。任务：设计一个可重复的对比实验，明确自变量、控制变量和测量指标。",
        "主题：GPU推理中的显存带宽瓶颈与计算瓶颈。任务：给出一个带具体数字的例子，分步计算并检查单位。"
    ],
    [
        "主题：GPU推理中的显存带宽瓶颈与计算瓶颈。任务：比较两种常见方案的优缺点，说明各自适合的条件。",
        "主题：GPU推理中的显存带宽瓶颈与计算瓶颈。任务：描述一个实际故障场景，按证据给出排查步骤和验证方法。",
        "主题：GPU推理中的显存带宽瓶颈与计算瓶颈。任务：写一段Python示例或伪代码解释关键过程，并标注输入输出。",
        "主题：GPU推理中的显存带宽瓶颈与计算瓶颈。任务：假设资源预算减少一半，提出改进方案并说明可能的代价。"
    ],
    [
        "主题：张量并行与流水线并行的通信开销。任务：用初学者能理解的语言解释核心原理，并给出一个具体例子。",
        "主题：张量并行与流水线并行的通信开销。任务：列出三个常见误区，分别解释错误原因和正确做法。",
        "主题：张量并行与流水线并行的通信开销。任务：设计一个可重复的对比实验，明确自变量、控制变量和测量指标。",
        "主题：张量并行与流水线并行的通信开销。任务：给出一个带具体数字的例子，分步计算并检查单位。"
    ],
    [
        "主题：张量并行与流水线并行的通信开销。任务：比较两种常见方案的优缺点，说明各自适合的条件。",
        "主题：张量并行与流水线并行的通信开销。任务：描述一个实际故障场景，按证据给出排查步骤和验证方法。",
        "主题：张量并行与流水线并行的通信开销。任务：写一段Python示例或伪代码解释关键过程，并标注输入输出。",
        "主题：张量并行与流水线并行的通信开销。任务：假设资源预算减少一半，提出改进方案并说明可能的代价。"
    ],
    [
        "主题：MoE专家路由的负载均衡。任务：用初学者能理解的语言解释核心原理，并给出一个具体例子。",
        "主题：MoE专家路由的负载均衡。任务：列出三个常见误区，分别解释错误原因和正确做法。",
        "主题：MoE专家路由的负载均衡。任务：设计一个可重复的对比实验，明确自变量、控制变量和测量指标。",
        "主题：MoE专家路由的负载均衡。任务：给出一个带具体数字的例子，分步计算并检查单位。"
    ],
    [
        "主题：MoE专家路由的负载均衡。任务：比较两种常见方案的优缺点，说明各自适合的条件。",
        "主题：MoE专家路由的负载均衡。任务：描述一个实际故障场景，按证据给出排查步骤和验证方法。",
        "主题：MoE专家路由的负载均衡。任务：写一段Python示例或伪代码解释关键过程，并标注输入输出。",
        "主题：MoE专家路由的负载均衡。任务：假设资源预算减少一半，提出改进方案并说明可能的代价。"
    ],
    [
        "主题：KV Cache分页与前缀缓存复用。任务：用初学者能理解的语言解释核心原理，并给出一个具体例子。",
        "主题：KV Cache分页与前缀缓存复用。任务：列出三个常见误区，分别解释错误原因和正确做法。",
        "主题：KV Cache分页与前缀缓存复用。任务：设计一个可重复的对比实验，明确自变量、控制变量和测量指标。",
        "主题：KV Cache分页与前缀缓存复用。任务：给出一个带具体数字的例子，分步计算并检查单位。"
    ],
    [
        "主题：KV Cache分页与前缀缓存复用。任务：比较两种常见方案的优缺点，说明各自适合的条件。",
        "主题：KV Cache分页与前缀缓存复用。任务：描述一个实际故障场景，按证据给出排查步骤和验证方法。",
        "主题：KV Cache分页与前缀缓存复用。任务：写一段Python示例或伪代码解释关键过程，并标注输入输出。",
        "主题：KV Cache分页与前缀缓存复用。任务：假设资源预算减少一半，提出改进方案并说明可能的代价。"
    ],
    [
        "主题：FlashAttention的分块与在线softmax。任务：用初学者能理解的语言解释核心原理，并给出一个具体例子。",
        "主题：FlashAttention的分块与在线softmax。任务：列出三个常见误区，分别解释错误原因和正确做法。",
        "主题：FlashAttention的分块与在线softmax。任务：设计一个可重复的对比实验，明确自变量、控制变量和测量指标。",
        "主题：FlashAttention的分块与在线softmax。任务：给出一个带具体数字的例子，分步计算并检查单位。"
    ],
    [
        "主题：FlashAttention的分块与在线softmax。任务：比较两种常见方案的优缺点，说明各自适合的条件。",
        "主题：FlashAttention的分块与在线softmax。任务：描述一个实际故障场景，按证据给出排查步骤和验证方法。",
        "主题：FlashAttention的分块与在线softmax。任务：写一段Python示例或伪代码解释关键过程，并标注输入输出。",
        "主题：FlashAttention的分块与在线softmax。任务：假设资源预算减少一半，提出改进方案并说明可能的代价。"
    ],
    [
        "主题：数据库索引与查询优化。任务：用初学者能理解的语言解释核心原理，并给出一个具体例子。",
        "主题：数据库索引与查询优化。任务：列出三个常见误区，分别解释错误原因和正确做法。",
        "主题：数据库索引与查询优化。任务：设计一个可重复的对比实验，明确自变量、控制变量和测量指标。",
        "主题：数据库索引与查询优化。任务：给出一个带具体数字的例子，分步计算并检查单位。"
    ],
    [
        "主题：数据库索引与查询优化。任务：比较两种常见方案的优缺点，说明各自适合的条件。",
        "主题：数据库索引与查询优化。任务：描述一个实际故障场景，按证据给出排查步骤和验证方法。",
        "主题：数据库索引与查询优化。任务：写一段Python示例或伪代码解释关键过程，并标注输入输出。",
        "主题：数据库索引与查询优化。任务：假设资源预算减少一半，提出改进方案并说明可能的代价。"
    ],
    [
        "主题：分布式系统的一致性与容错。任务：用初学者能理解的语言解释核心原理，并给出一个具体例子。",
        "主题：分布式系统的一致性与容错。任务：列出三个常见误区，分别解释错误原因和正确做法。",
        "主题：分布式系统的一致性与容错。任务：设计一个可重复的对比实验，明确自变量、控制变量和测量指标。",
        "主题：分布式系统的一致性与容错。任务：给出一个带具体数字的例子，分步计算并检查单位。"
    ],
    [
        "主题：分布式系统的一致性与容错。任务：比较两种常见方案的优缺点，说明各自适合的条件。",
        "主题：分布式系统的一致性与容错。任务：描述一个实际故障场景，按证据给出排查步骤和验证方法。",
        "主题：分布式系统的一致性与容错。任务：写一段Python示例或伪代码解释关键过程，并标注输入输出。",
        "主题：分布式系统的一致性与容错。任务：假设资源预算减少一半，提出改进方案并说明可能的代价。"
    ],
    [
        "主题：Python异步编程与任务取消。任务：用初学者能理解的语言解释核心原理，并给出一个具体例子。",
        "主题：Python异步编程与任务取消。任务：列出三个常见误区，分别解释错误原因和正确做法。",
        "主题：Python异步编程与任务取消。任务：设计一个可重复的对比实验，明确自变量、控制变量和测量指标。",
        "主题：Python异步编程与任务取消。任务：给出一个带具体数字的例子，分步计算并检查单位。"
    ],
    [
        "主题：Python异步编程与任务取消。任务：比较两种常见方案的优缺点，说明各自适合的条件。",
        "主题：Python异步编程与任务取消。任务：描述一个实际故障场景，按证据给出排查步骤和验证方法。",
        "主题：Python异步编程与任务取消。任务：写一段Python示例或伪代码解释关键过程，并标注输入输出。",
        "主题：Python异步编程与任务取消。任务：假设资源预算减少一半，提出改进方案并说明可能的代价。"
    ],
    [
        "主题：TCP拥塞控制与网络延迟。任务：用初学者能理解的语言解释核心原理，并给出一个具体例子。",
        "主题：TCP拥塞控制与网络延迟。任务：列出三个常见误区，分别解释错误原因和正确做法。",
        "主题：TCP拥塞控制与网络延迟。任务：设计一个可重复的对比实验，明确自变量、控制变量和测量指标。",
        "主题：TCP拥塞控制与网络延迟。任务：给出一个带具体数字的例子，分步计算并检查单位。"
    ],
    [
        "主题：TCP拥塞控制与网络延迟。任务：比较两种常见方案的优缺点，说明各自适合的条件。",
        "主题：TCP拥塞控制与网络延迟。任务：描述一个实际故障场景，按证据给出排查步骤和验证方法。",
        "主题：TCP拥塞控制与网络延迟。任务：写一段Python示例或伪代码解释关键过程，并标注输入输出。",
        "主题：TCP拥塞控制与网络延迟。任务：假设资源预算减少一半，提出改进方案并说明可能的代价。"
    ],
    [
        "主题：CPU缓存局部性与数据布局。任务：用初学者能理解的语言解释核心原理，并给出一个具体例子。",
        "主题：CPU缓存局部性与数据布局。任务：列出三个常见误区，分别解释错误原因和正确做法。",
        "主题：CPU缓存局部性与数据布局。任务：设计一个可重复的对比实验，明确自变量、控制变量和测量指标。",
        "主题：CPU缓存局部性与数据布局。任务：给出一个带具体数字的例子，分步计算并检查单位。"
    ],
    [
        "主题：CPU缓存局部性与数据布局。任务：比较两种常见方案的优缺点，说明各自适合的条件。",
        "主题：CPU缓存局部性与数据布局。任务：描述一个实际故障场景，按证据给出排查步骤和验证方法。",
        "主题：CPU缓存局部性与数据布局。任务：写一段Python示例或伪代码解释关键过程，并标注输入输出。",
        "主题：CPU缓存局部性与数据布局。任务：假设资源预算减少一半，提出改进方案并说明可能的代价。"
    ],
    [
        "主题：概率统计中的条件概率与抽样偏差。任务：用初学者能理解的语言解释核心原理，并给出一个具体例子。",
        "主题：概率统计中的条件概率与抽样偏差。任务：列出三个常见误区，分别解释错误原因和正确做法。",
        "主题：概率统计中的条件概率与抽样偏差。任务：设计一个可重复的对比实验，明确自变量、控制变量和测量指标。",
        "主题：概率统计中的条件概率与抽样偏差。任务：给出一个带具体数字的例子，分步计算并检查单位。"
    ],
    [
        "主题：概率统计中的条件概率与抽样偏差。任务：比较两种常见方案的优缺点，说明各自适合的条件。",
        "主题：概率统计中的条件概率与抽样偏差。任务：描述一个实际故障场景，按证据给出排查步骤和验证方法。",
        "主题：概率统计中的条件概率与抽样偏差。任务：写一段Python示例或伪代码解释关键过程，并标注输入输出。",
        "主题：概率统计中的条件概率与抽样偏差。任务：假设资源预算减少一半，提出改进方案并说明可能的代价。"
    ],
    [
        "主题：太阳能发电与储能系统。任务：用初学者能理解的语言解释核心原理，并给出一个具体例子。",
        "主题：太阳能发电与储能系统。任务：列出三个常见误区，分别解释错误原因和正确做法。",
        "主题：太阳能发电与储能系统。任务：设计一个可重复的对比实验，明确自变量、控制变量和测量指标。",
        "主题：太阳能发电与储能系统。任务：给出一个带具体数字的例子，分步计算并检查单位。"
    ],
    [
        "主题：太阳能发电与储能系统。任务：比较两种常见方案的优缺点，说明各自适合的条件。",
        "主题：太阳能发电与储能系统。任务：描述一个实际故障场景，按证据给出排查步骤和验证方法。",
        "主题：太阳能发电与储能系统。任务：写一段Python示例或伪代码解释关键过程，并标注输入输出。",
        "主题：太阳能发电与储能系统。任务：假设资源预算减少一半，提出改进方案并说明可能的代价。"
    ],
    [
        "主题：城市公共交通调度。任务：用初学者能理解的语言解释核心原理，并给出一个具体例子。",
        "主题：城市公共交通调度。任务：列出三个常见误区，分别解释错误原因和正确做法。",
        "主题：城市公共交通调度。任务：设计一个可重复的对比实验，明确自变量、控制变量和测量指标。",
        "主题：城市公共交通调度。任务：给出一个带具体数字的例子，分步计算并检查单位。"
    ],
    [
        "主题：城市公共交通调度。任务：比较两种常见方案的优缺点，说明各自适合的条件。",
        "主题：城市公共交通调度。任务：描述一个实际故障场景，按证据给出排查步骤和验证方法。",
        "主题：城市公共交通调度。任务：写一段Python示例或伪代码解释关键过程，并标注输入输出。",
        "主题：城市公共交通调度。任务：假设资源预算减少一半，提出改进方案并说明可能的代价。"
    ],
    [
        "主题：软件测试中的边界条件与性能回归。任务：用初学者能理解的语言解释核心原理，并给出一个具体例子。",
        "主题：软件测试中的边界条件与性能回归。任务：列出三个常见误区，分别解释错误原因和正确做法。",
        "主题：软件测试中的边界条件与性能回归。任务：设计一个可重复的对比实验，明确自变量、控制变量和测量指标。",
        "主题：软件测试中的边界条件与性能回归。任务：给出一个带具体数字的例子，分步计算并检查单位。"
    ],
    [
        "主题：软件测试中的边界条件与性能回归。任务：比较两种常见方案的优缺点，说明各自适合的条件。",
        "主题：软件测试中的边界条件与性能回归。任务：描述一个实际故障场景，按证据给出排查步骤和验证方法。",
        "主题：软件测试中的边界条件与性能回归。任务：写一段Python示例或伪代码解释关键过程，并标注输入输出。",
        "主题：软件测试中的边界条件与性能回归。任务：假设资源预算减少一半，提出改进方案并说明可能的代价。"
    ]
]


def main() -> None:
    parser = argparse.ArgumentParser(description="xjk Qwen3-30B-A3B / TP=2 / PP=2 / batch=4 / radix，纯 eager")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--moe-backend", choices=("triton", "auto", "cutlass"), default="triton")
    prompt_args = parser.add_mutually_exclusive_group()
    prompt_args.add_argument("--prompt", help="显式指定单条 prompt")
    prompt_args.add_argument("--prompts", help="批量 prompt，用 | 分隔")
    parser.add_argument("--max-new-tokens", type=int, default=128, help="忽略 EOS，默认生成 128 tokens")
    parser.add_argument("--port", type=int, default=29632)
    parser.add_argument("--loop", action="store_true", help="每批完成后重新提交请求，持续运行直到中断")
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
    # 自定义输入仍反复使用用户指定的请求；默认循环轮换 32 组、128 条不同长度和主题的输入。
    prompt_batches = (
        DEFAULT_PROMPT_BATCHES
        if args.loop and args.prompt is None and args.prompts is None
        else [prompts]
    )

    from model_hub import resolve_model_path
    from src import Engine, EngineConfig, SamplingParams

    config = EngineConfig(
        model=str(resolve_model_path(args.model)),
        dtype="bfloat16",
        tp_size=2,
        pp_size=2,
        dp_size=1,
        moe_backend=args.moe_backend,
        device_ids=[0, 1, 2, 3],
        pp_layer_counts=None,    # 默认均分模型层，也可按模型配置显式指定各 stage 层数。
        enforce_eager=True,       # 关闭 CUDA Graph。
        torch_compile=False,     # prefill / decode 都不走 torch.compile。
        context_len=4096,
        max_num_seqs=4,
        max_num_batched_tokens=512,
        kvcache_block_size=256,
        num_kvcache_blocks=128,
        gpu_memory_utilization=0.85,
        enable_ep=False,
        prefix_backend="radix",
        master_addr="127.0.0.2",  # 本机 TCP，避免调试中断后的 FileStore 残留。
        nccl_port=args.port,
        master_port=args.port,
    )
    print(f"TP=2, PP=2, physical GPUs={os.environ['CUDA_VISIBLE_DEVICES']}, logical GPUs=[0, 1, 2, 3], eager=True, compile=False, moe={args.moe_backend}", flush=True)
    print(f"Batch requests: {len(prompts)}, prefix_backend={config.prefix_backend}", flush=True)
    print(f"Model: {config.model}, dtype={config.dtype}, max_new_tokens={args.max_new_tokens}", flush=True)
    engine = Engine(config)
    try:
        sampling = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, ignore_eos=True)
        round_id = 0
        while True:
            batch_index = round_id % len(prompt_batches)
            prompts = prompt_batches[batch_index]
            round_id += 1
            started = perf_counter()
            print(f"\nRound {round_id}: batch={batch_index + 1}/{len(prompt_batches)}, submitting {len(prompts)} requests", flush=True)
            # 整批请求先入队，第一次 step 才开始批调度和 PP 前向。
            seqs = [engine.add_request(prompt, sampling) for prompt in prompts]
            while not all(seq.is_finished for seq in seqs):
                engine.step()  # 从这里进入调度、各 stage 前向、PP 传输及采样。
            elapsed = perf_counter() - started
            total_tokens = sum(seq.num_completion_tokens for seq in seqs)
            print(f"Round {round_id}: generated={total_tokens} tokens, elapsed={elapsed:.2f}s, tokens/s={total_tokens / elapsed:.2f}", flush=True)
            for index, (prompt, seq) in enumerate(zip(prompts, seqs), start=1):
                tokens = seq.token_ids[seq.num_prompt_tokens:]
                print(f"\n[{index}/{len(prompts)}] Prompt: {prompt}")
                print(f"Completion: {engine.tokenizer.decode(tokens)}")
                print(f"Generated tokens: {len(tokens)}", flush=True)
            if not args.loop:
                break
            # 已完成请求仍在门面字典中；循环模式及时移除，避免 CPU 内存持续增长。
            for seq in seqs:
                engine._seqs.pop(seq.seq_id, None)
    except KeyboardInterrupt:
        print("\nInterrupted; shutting down engine.", flush=True)
    finally:
        engine.destroy()


if __name__ == "__main__":
    main()
