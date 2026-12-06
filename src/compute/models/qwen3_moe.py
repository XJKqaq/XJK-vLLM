from __future__ import annotations


# 模型组装与 HF 权重适配；注意力复用 qwen3.py，路由/专家计算见 moe/。
# N=本轮展平后的 token 数（decode 可含图填充），H=hidden_size，E=总专家数。
# I=单专家完整中间维度，e=E/parallel.ep_size，i=I/parallel.tp_size；
# parallel.tp_size 是专家内部 TP 大小，启用 EP 时为 1，注意力仍用原 TP 大小 P。
# F=config.intermediate_size（普通 MLP），J=共享专家完整中间维度，
# j=J/P（普通 TP）或 J（EP）；V/Vp/v 等注意力、词表符号沿用 qwen3.py。
import re
from collections.abc import Iterable

import torch
from torch import nn
from transformers import PretrainedConfig

from ...distributed import PPMissingLayer, get_pp_group, get_pp_indices
from ...moe import SparseMoeBlock
from ...moe.parallel import MoEParallelConfig
from ..layers import RMSNorm, ParallelLMHead, VocabParallelEmbedding
from ..layers.attention import AttnInputs
from ..layers.linear import get_weight_loader
from .qwen3 import (
    Qwen3Attention,
    Qwen3ForCausalLM,
    Qwen3MLP,
    Qwen3Model,
    _parse_layer_idx,
)


# 按全局层号选择 MoE：mlp_only_layers 优先排除，其余按 decoder_sparse_step 周期启用。
def _is_moe_layer(config: PretrainedConfig, layer_idx: int) -> bool:
    mlp_only = list(getattr(config, "mlp_only_layers", None) or [])
    if layer_idx in mlp_only:
        return False
    num_experts = int(getattr(config, "num_experts", 0) or 0)
    if num_experts <= 0:
        return False
    step = int(getattr(config, "decoder_sparse_step", 1) or 1)
    return (layer_idx + 1) % step == 0


# 决定是否启用 Q/K 归一化，兼容不使用该操作的 Qwen2-MoE。
def _use_qk_norm(config: PretrainedConfig) -> bool:
    mt = getattr(config, "model_type", "") or ""
    return mt != "qwen2_moe"


# 读取 QKV 偏置开关；未显式配置时按模型类型确定默认值。
def _qkv_bias(config: PretrainedConfig) -> bool:
    if getattr(config, "attention_bias", None) is not None:
        return bool(config.attention_bias)
    return (getattr(config, "model_type", "") or "") == "qwen2_moe"


# 读取 RoPE 基数，兼容嵌套配置和旧版顶层配置。
def _rope_theta(config: PretrainedConfig) -> float:
    rp = getattr(config, "rope_parameters", None)
    if rp is not None:
        theta = rp["rope_theta"] if isinstance(rp, dict) else getattr(rp, "rope_theta", None)
        if theta is not None:
            return float(theta)
    return float(getattr(config, "rope_theta", 1000000.0))


class Qwen3MoeDecoderLayer(nn.Module):
    # 组装单层注意力、归一化以及按配置选择的 MoE/普通 MLP。
    def __init__(
        self,
        config: PretrainedConfig,
        *,
        layer_id: int,
        global_layer_id: int,
        parallel: MoEParallelConfig,
    ):
        super().__init__()
        # layer_id 是 PP 内的局部层号，用于索引本地 KV Cache。
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rope_theta=_rope_theta(config),
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=_qkv_bias(config),
            head_dim=getattr(config, "head_dim", None),
            layer_id=layer_id,
            use_qk_norm=_use_qk_norm(config),
        )
        # MoE 布局按全局层号判断，避免 PP 分层后重新计数。
        if _is_moe_layer(config, global_layer_id):
            # SparseMoeBlock 输入/输出均 [N,H]；内部 router logits [N,E]，
            # Top-K 权重/专家号均 [N,Ktop]，Ktop=config.num_experts_per_tok。
            # 本地参数：gate.weight [E,H]，experts.w13_weight [e,2*i,H]，
            # experts.w2_weight [e,H,i]；expert_map 是整数缓冲 [E]。
            # 可选共享专家：shared_expert_gate.weight [1,H]，
            # shared_expert_gate_up.weight [2*j,H]，shared_expert_down.weight [H,j]。
            self.mlp = SparseMoeBlock(config, parallel)
        else:
            # 普通 MLP 参数：gate_up_proj.weight [2*F/P,H]，down_proj.weight [H,F/P]。
            self.mlp = Qwen3MLP(config.hidden_size, config.intermediate_size)
        # 两个 RMSNorm 的 weight 均为 [H]；注意力参数形状见 Qwen3Attention。
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    # 执行单层归一化、注意力和前馈计算，并传递残差分支。
    # positions [N]；hidden_states [N,H]，residual 为 None 或 [N,H]。
    # attn 是元数据容器，各张量形状见 Qwen3Attention.forward。
    # RMSNorm 融合残差加法；MLP 输出留到下一层或最终 Norm 才加入主干。
    def forward(self, positions, hidden_states, residual, attn: AttnInputs):
        # Norm 输出 hidden_states/residual 均 [N,H]，后续操作均保持 token/隐藏维度。
        hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states, attn)  # [N,H]
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        # MoE/普通 MLP 返回 [N,H]；残差 [N,H] 与前馈输出一起传给后续层。
        return self.mlp(hidden_states), residual


# 复用父类 forward：首 stage 做 Embedding，中间传递 h/residual，末 stage 做最终 Norm。
# input_ids/positions [N]；PP 中间结果含 hidden_states/residual 两张 [N,H]；末 stage 输出 [N,H]。
class Qwen3MoeModel(Qwen3Model):
    # 构建当前 PP stage 的解码层，并在首尾 stage 配置 Embedding/最终 Norm。
    def __init__(self, config: PretrainedConfig, parallel: MoEParallelConfig):
        nn.Module.__init__(self)
        pp = get_pp_group()
        # 当前 PP stage 只构建全局层区间 [start_layer,end_layer)。
        self.start_layer, self.end_layer = get_pp_indices(
            config.num_hidden_layers, pp.group_rank, pp.size
        )
        # 首 stage 的 embed_tokens.weight [v+1,H]（含哑元行）；查表/TP 求和输出 [N,H]。
        self.embed_tokens = (
            VocabParallelEmbedding(config.vocab_size, config.hidden_size)
            if pp.is_first_rank
            else PPMissingLayer()
        )
        # 参数名用局部层号，load_weights 会将 HF 全局层号映射到这里。
        self.layers = nn.ModuleList(
            [
                Qwen3MoeDecoderLayer(
                    config,
                    layer_id=local_i,
                    global_layer_id=self.start_layer + local_i,
                    parallel=parallel,
                )
                for local_i in range(self.end_layer - self.start_layer)
            ]
        )
        # 末 stage 的 norm.weight [H]；归一化保持 [N,H]。
        self.norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if pp.is_last_rank
            else PPMissingLayer()
        )


# 复用父类前向接口：forward 返回隐藏状态，compute_logits 再投影到词表。
# compute_logits: [S,H] -> [S,V]；argmax: [S,H] -> 整数 [S]（Runner 采样时 S=B）。
class Qwen3MoeForCausalLM(Qwen3ForCausalLM):
    # 构建 MoE 主干，并在最后一个 PP stage 配置词表输出层。
    def __init__(self, config: PretrainedConfig, parallel: MoEParallelConfig):
        nn.Module.__init__(self)
        self.config = config
        self.parallel = parallel
        self.model = Qwen3MoeModel(config, parallel)
        # 末 stage 的 lm_head.weight [v,H]；词表分片大小 v=Vp/P，沿用原 TP 组。
        self.lm_head = (
            ParallelLMHead(config.hidden_size, config.vocab_size, bias=False)
            if get_pp_group().is_last_rank
            else PPMissingLayer()
        )

    # 根据权重名中的局部层号，查找对应的 Experts 模块。
    def _experts_module(self, weight_name: str):
        m = re.search(r"layers\.(\d+)\.mlp\.experts", weight_name)
        if not m:
            return None
        local_id = int(m.group(1))
        if local_id < 0 or local_id >= len(self.model.layers):
            return None
        return getattr(self.model.layers[local_id].mlp, "experts", None)

    # 识别并加载逐专家权重，跳过远端专家，同时记录源投影覆盖情况。
    def _load_expert_weight(
        self,
        name: str,
        loaded_weight: torch.Tensor,
        loaded: set[str],
        coverage: dict[str, set[tuple[int, str]]],
    ) -> bool:
        # loaded_weight 随名称变化：逐专家 gate/up [I,H]，down [H,I]；尚未做 TP 切片。
        m = re.search(
            r"(.*\.mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$",
            name,
        )
        if not m:
            return False
        prefix, expert_id_s, proj = m.group(1), m.group(2), m.group(3)
        expert_id = int(expert_id_s)
        experts = self._experts_module(name)
        if experts is None:
            return True
        # EP 只加载本 rank 所属的专家。
        if experts._local_id(expert_id) is None:
            return True
        coverage.setdefault(prefix, set()).add((expert_id, proj))
        if proj in ("gate_proj", "up_proj"):
            # 本地 w13_weight [e,2*i,H]；源切成 [i,H]，写入当前专家的 gate/up 半区。
            experts.weight_loader_w13(
                experts.w13_weight, loaded_weight, f"{proj}.weight", expert_id
            )
            loaded.add(f"{prefix}.w13_weight")
        else:
            # 本地 w2_weight [e,H,i]；源切成 [H,i]，写入当前专家。
            experts.weight_loader_w2(
                experts.w2_weight, loaded_weight, f"{proj}.weight", expert_id
            )
            loaded.add(f"{prefix}.w2_weight")
        return True

    # 识别 checkpoint 中整层融合存储的专家权重，并加载到当前 rank。这里处理的是一整层所有专家打包在一起的权重
    # name 已由调用方完成 PP 层过滤和全局层号 → 本地层号映射。
    # loaded_weight：gate/up 标准形状 [E,2I,H]，down 标准形状 [E,H,I]；
    # E=整层专家数，I=单专家完整中间维度，H=隐藏维度，也接受最后两维互换。
    # 返回 True 表示已识别并处理（含无需加载的跳过），调用方应 continue；
    # 返回 False 表示不属于该格式，交给逐专家或普通参数加载分支继续判断。
    def _load_fused_expert_weight(
        self,
        name: str,
        loaded_weight: torch.Tensor,
        loaded: set[str],
        fused_coverage: dict[str, set[str]],
    ) -> bool:
        # 这里只按名称和三维张量识别格式；具体尺寸校验在 Experts 的加载器中完成。
        is_w13 = ".mlp.experts.gate_up_proj" in name and loaded_weight.dim() == 3
        is_w2 = (
            ".mlp.experts.down_proj" in name
            and loaded_weight.dim() == 3
            # 排除 experts.5.down_proj.weight 这类带单个专家编号的权重。
            and not re.search(r"experts\.\d+\.", name)
        )
        if not (is_w13 or is_w2):
            return False
        # 例：model.layers.0.mlp.experts.gate_up_proj → model.layers.0.mlp.experts。
        # prefix 用于定位本地 Experts 模块，也是后续加载记录的键前缀。
        marker = ".gate_up_proj" if is_w13 else ".down_proj"
        prefix = name.split(marker, 1)[0]
        experts = self._experts_module(name)
        if experts is None:
            # 格式已识别，但本地层没有 Experts 模块；视为已处理，避免落入普通加载逻辑。
            return True
        # checkpoint 名称映射为内部融合参数名，供最终未加载参数检查使用。
        param_name = f"{prefix}.{'w13_weight' if is_w13 else 'w2_weight'}"
        if is_w13:
            # 校验/转置布局，将 HF 的 [gate,up] 改为内部 [up,gate]，再取 EP/TP 分片。
            # 本地 w13 为 [e,2i,H]：e=本 rank 的专家数，i=I/MoE TP 大小。
            experts.load_fused_w13(loaded_weight)
            kind = "w13"
        else:
            # 校验/转置布局，并取相同专家范围和中间维分片；本地 w2 为 [e,H,i]。
            experts.load_fused_w2(loaded_weight)
            kind = "w2"
        # loaded 记录已写入的目标参数名；fused_coverage 记录该层已完整加载的融合类型。
        # 完整性检查遇到 w13 / w2 标记，就无需再逐个检查对应专家的源投影是否齐全。
        loaded.add(param_name)
        fused_coverage.setdefault(prefix, set()).add(kind)
        return True

    # 检查本地专家的 gate/up/down 源权重是否齐全，缺失时直接报错。
    def _assert_expert_coverage(
        self,
        params_dict: dict[str, nn.Parameter],
        coverage: dict[str, set[tuple[int, str]]],
        fused_coverage: dict[str, set[str]],
    ) -> None:
        # params_dict 是 {参数名: 本 rank 参数张量}；这里只检查
        # w13_weight [e,2*i,H] / w2_weight [e,H,i] 的源权重覆盖记录。
        # 按本地专家检查源投影是否齐全；仅记录目标参数名无法发现 w13 缺少 gate 或 up。
        par = self.parallel
        start = par.ep_rank * (int(self.config.num_experts) // par.ep_size)
        end = start + int(self.config.num_experts) // par.ep_size
        for name in params_dict:
            if name.endswith(".experts.w13_weight"):
                prefix = name.removesuffix(".w13_weight")
                if "w13" in fused_coverage.get(prefix, set()):
                    continue
                expected = {
                    (eid, proj)
                    for eid in range(start, end)
                    for proj in ("gate_proj", "up_proj")
                }
            elif name.endswith(".experts.w2_weight"):
                prefix = name.removesuffix(".w2_weight")
                if "w2" in fused_coverage.get(prefix, set()):
                    continue
                expected = {(eid, "down_proj") for eid in range(start, end)}
            else:
                continue
            missing = sorted(expected - coverage.get(prefix, set()))
            if missing:
                preview = ", ".join(f"expert {eid} {proj}" for eid, proj in missing[:8])
                suffix = " ..." if len(missing) > 8 else ""
                raise RuntimeError(
                    f"Qwen3MoeForCausalLM: incomplete {name}: "
                    f"missing {len(missing)} source tensors: {preview}{suffix}"
                )

    # 将 HF 权重映射到本地 PP/TP/EP 参数，并检查专家加载完整性。
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        # 映射项为 (目标模块, HF 模块, 融合分区)；q/k/v 或 0/1 指定写入区间。
        stacked_attn = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
        ]
        stacked_dense_mlp = [
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        stacked_shared = [
            ("shared_expert_gate_up", "shared_expert.gate_proj", 0),
            ("shared_expert_gate_up", "shared_expert.up_proj", 1),
        ]
        # params 是本 stage 参数名到本 rank 参数张量的字典，形状随注意力/专家/词表参数变化。
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        expert_coverage: dict[str, set[tuple[int, str]]] = {}
        fused_coverage: dict[str, set[str]] = {}

        # 加载顺序：PP 过滤/重编号 → 专家 → 共享分支/QKV → 普通 MLP → 同名参数。
        for name, w in weights:
            # w 为 HF 全量源张量：专家格式见上述两个加载函数；注意力/词表/Norm 见父类。
            # 其余源权重：router [E,H]；普通 gate/up [F,H]、down [H,F]；
            # 共享 gate/up [J,H]、down [H,J]、标量门控 [1,H]；校正偏置 [E]（跳过）。
            layer_idx = _parse_layer_idx(name)
            if layer_idx is not None:
                if not (self.model.start_layer <= layer_idx < self.model.end_layer):
                    continue
                name = name.replace(
                    f"model.layers.{layer_idx}.",
                    f"model.layers.{layer_idx - self.model.start_layer}.",
                    1,
                )
            # 当前路由不使用该校正偏置。
            if "e_score_correction_bias" in name:
                continue
            if self._load_fused_expert_weight(name, w, loaded, fused_coverage):
                continue
            if ".mlp.experts." in name and "shared_expert" not in name:
                if self._load_expert_weight(name, w, loaded, expert_coverage):
                    continue
            if "shared_expert.down_proj" in name:
                mapped = name.replace("shared_expert.down_proj", "shared_expert_down")
                if mapped in params:
                    # 源 w [H,J] -> 本地 params[mapped] [H,j]（EP 时 j=J）。
                    get_weight_loader(params[mapped])(params[mapped], w)
                    loaded.add(mapped)
                    continue
            hit = False
            for mapping in (stacked_shared, stacked_attn): # 处理共享专家 hared_expert_gate_up和注意力 qkv_proj的堆叠权重 
                for param_name, weight_name, shard_id in mapping:
                    if weight_name not in name:
                        continue
                    our = name.replace(weight_name, param_name)
                    if our in params:
                        # 共享源 [J,H] -> 本地融合 [2*j,H] 的一个 [j,H] 半区；
                        # QKV 源/目标形状及 bias 见父类 load_weights 的融合加载分支。
                        params[our].weight_loader(params[our], w, shard_id)
                        loaded.add(our)
                    # hit 表示名字已匹配，即使当前 stage 没有对应参数，也不再走其他映射。
                    hit = True
                    break
                if hit:
                    break
            if hit:
                continue
            # 普通 gate/up 合并须避开专家权重与 router gate。
            if ".mlp.experts." not in name and ".mlp.gate." not in name:
                for param_name, weight_name, shard_id in stacked_dense_mlp:
                    if weight_name not in name:
                        continue
                    our = name.replace(weight_name, param_name)
                    if our in params:
                        # 源 w [F,H] -> 本地 [2*F/P,H] 中对应的 [F/P,H] 半区。
                        params[our].weight_loader(params[our], w, shard_id)
                        loaded.add(our)
                    hit = True
                    break
                if hit:
                    continue
            if name in params:
                # 同名参数包含 router [E,H]、共享标量门控 [1,H]、普通 down [H,F/P]，
                # 以及父类定义的 O 投影/Norm/Embedding/LM Head；加载器决定目标 TP 形状。
                get_weight_loader(params[name])(params[name], w)
                loaded.add(name)

        unloaded = set(params) - loaded
        # 缺少 LM Head 且本地有 Embedding 时复制权重；[1:] 跳过 Embedding 的零向量哑元行。
        if "lm_head.weight" in unloaded and "model.embed_tokens.weight" in loaded:
            embed = params["model.embed_tokens.weight"].data  # [v+1,H]
            params["lm_head.weight"].data.copy_(embed[1:])  # [v,H] -> [v,H]
            loaded.add("lm_head.weight")
            unloaded.discard("lm_head.weight")
        self._assert_expert_coverage(params, expert_coverage, fused_coverage)
        if unloaded:
            print(f"[WARN] {len(unloaded)} params NOT loaded: {sorted(unloaded)[:10]}...")
