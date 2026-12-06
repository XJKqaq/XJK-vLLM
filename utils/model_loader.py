from __future__ import annotations

import concurrent.futures
import glob
import os
from collections.abc import Iterable
from contextlib import contextmanager

import torch
from safetensors.torch import load_file
from torch import nn
from tqdm import tqdm

__all__ = [
    "default_dtype_context",
    "default_weight_loader",
    "load_model",
    "safetensors_weights_iterator",
    "skip_param_init",
]


def default_weight_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    param.data.copy_(loaded_weight)


@contextmanager
def skip_param_init():
    """跳过模块构造期的随机初始化。

    nn.Linear / nn.Embedding 构造时会用 Kaiming/正态分布随机初始化全部权重
    （对 0.6B 模型是 GB 级的无用写显存 + 算力），而构造完成后马上就会被
    load_weights 覆盖。临时把 reset_parameters 替换为 no-op，加载完再还原。
    """
    orig_linear = nn.Linear.reset_parameters
    orig_embed = nn.Embedding.reset_parameters
    nn.Linear.reset_parameters = lambda self: None
    nn.Embedding.reset_parameters = lambda self: None
    try:
        yield
    finally:
        nn.Linear.reset_parameters = orig_linear
        nn.Embedding.reset_parameters = orig_embed


@contextmanager
def default_dtype_context(dtype: torch.dtype):
    """构造期的全局默认 dtype。

    nn.Linear 无显式 dtype 时默认按 fp32 创建参数；在 bf16 上下文里构造，
    参数直接以 bf16 落盘，load_weights 的 copy_ 无需 dtype 往返转换。
    """
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def _load_shard_cpu(path: str) -> list[tuple[str, torch.Tensor]]:
    return list(load_file(path, device="cpu").items())


def safetensors_weights_iterator(hf_folder: str) -> Iterable[tuple[str, torch.Tensor]]:
    """按文件名顺序流式产出 (参数名, 权重张量)。

    多分片时用单线程池做一步预取（double buffering）：CPU 解析第 i+1 个
    safetensors 文件与消费方处理第 i 个重叠，避免逐片串行等待。
    """
    files = sorted(glob.glob(os.path.join(hf_folder, "*.safetensors")))
    if not files:
        # 区分"路径写错"与"下载不完整"：后者目录里有 config.json 但没有权重文件
        hint = ""
        if glob.glob(os.path.join(hf_folder, "config.json")):
            hint = ("目录中有 config.json 但没有 *.safetensors，通常是下载不完整；"
                    "可用 run.py --download 补齐，或改用完整的本地模型目录")
        raise FileNotFoundError(
            f"No safetensors files found in {hf_folder}"
            + (f"（{hint}）" if hint else "")
        )

    if len(files) == 1:
        for st_file in tqdm(files, desc="Loading weights"):
            yield from _load_shard_cpu(st_file)
        return

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_load_shard_cpu, files[0])
        for i, _st_file in enumerate(tqdm(files, desc="Loading weights")):
            items = fut.result()
            if i + 1 < len(files):
                fut = pool.submit(_load_shard_cpu, files[i + 1])
            yield from items


def load_model(model: nn.Module, hf_folder: str) -> nn.Module:
    model.load_weights(safetensors_weights_iterator(hf_folder))
    return model
