"""Triton grouped GEMM for fused MoE (align / silu / sum via ``kernels.cuda``)."""

from __future__ import annotations

# M/H=token数/隐藏维度，top_k=每token专家数；R=M*top_k，E/i=本地专家数/中间维度。
# 主流程：[M,H] → [R,2i] → SwiGLU [R,i] → 加权 Down [R,H] → 求和 [M,H]。
# _gemm 中 N/K 另指输出维度/矩阵乘法归约维度，K 不等于 top_k。
import torch
import triton
import triton.language as tl

from .cuda import moe_align_block_size, moe_sum, silu_and_mul

# 工作区同 key 重复使用；调用返回值可能与缓存共享存储。
_WS: dict[tuple, torch.Tensor] = {} # C 输出缓存


# 清空 Triton 工作区及其依赖的 CUDA 辅助算子张量缓存。
def clear_state() -> None:
    _WS.clear()
    from .cuda import clear_state as clear_cuda_state

    clear_cuda_state()


# 按 key 复用 Triton 工作区，不满足形状、类型或设备要求时重新分配。
def _scratch(key: tuple, *, shape, dtype, device) -> torch.Tensor:
    # Let Inductor own temporary lifetimes; filling the eager pool during
    # tracing adds cache-miss guards that fail on the very next call.
    if torch.compiler.is_compiling():
        return torch.empty(shape, dtype=dtype, device=device)
    buf = _WS.get(key)
    if buf is None or buf.shape != shape or buf.dtype != dtype or buf.device != device:
        buf = torch.empty(shape, dtype=dtype, device=device)
        _WS[key] = buf
    return buf


# 根据 token 数和平均专家负载，选择 GEMM tile、warp 数和流水级数。
def _blocks(M: int, E: int, top_k: int) -> tuple[int, int, int, int, int]:
    # 按每专家平均路由数估计选择 tile 大小，不读取 GPU 上的实际路由统计。
    tpe = max((M * top_k) // max(E, 1), 1)
    block_m = 16 if tpe <= 16 else 32 if tpe <= 40 else 64 if tpe <= 80 else 128
    block_n = 64 if M <= 64 else 128
    block_k = 128 if M <= 64 else 64
    warps = 4 if M <= 128 else 8
    stages = 4 if M <= 32 else 3
    return block_m, block_n, block_k, warps, stages


# 计算单个专家的 GEMM tile，可选乘路由权重，并按原路由顺序写回。
@triton.jit
def _gemm_kernel(
    a_ptr,  # 输入 A [输入行数,K] 的指针；Gate/Up 为 [M,H]，Down 为 [M * top_k,i]。
    b_ptr,  # 本地专家权重 B [E,N,K] 的指针；E 为本地专家数，按 B[e].T 参与计算。
    c_ptr,  # 输出 C [M*top_k,N] 的指针；按原路由项号写回，R=M*top_k。
    sorted_ptr,  # 分组路由索引 [容量C] 的指针；padding 哨兵为 R，naive 路径不读取。
    expert_ptr,  # 每行块的本地专家号指针；分组路径 [块容量Q]，naive 路径 [R]，-1 表示无效。
    n_post_ptr,  # int32 [1] 指针；分组路径为补齐后的有效行数，naive 路径为 R*BLOCK_M。
    topk_w_ptr,  # 路由权重 [R] 的指针；仅 mul_w=True 时读取，否则传占位张量。
    num_valid,  # 原始路由槽位数 R（含远端路由）；路由项号小于 R 才允许读写。
    N,  # 输出特征维度；Gate/Up 为 2i，Down 为 H。
    K,  # 矩阵乘法归约维度；Gate/Up 为 H，Down 为 i，与 top_k 无关。
    stride_am,  # A 沿输入行维移动一行的元素步长。
    stride_ak,  # A 沿归约维 K 移动一个元素的步长。
    stride_be,  # B 沿专家维 E 移动一个专家的元素步长。
    stride_bk,  # B 沿归约维 K 的元素步长，对应 B.stride(2)。
    stride_bn,  # B 沿输出维 N 的元素步长，对应 B.stride(1)，配合 stride_bk 实现逻辑转置。
    stride_cm,  # C 沿路由行维移动一行的元素步长。
    stride_cn,  # C 沿输出列维移动一列的元素步长。
    row_div: tl.constexpr,  # 编译期输入行映射除数；Gate/Up 为 top_k，Down 为 1。
    mul_w: tl.constexpr,  # 编译期是否乘路由权重；Gate/Up 为 False，Down 为 True。
    naive: tl.constexpr,  # 编译期路径选择；True 时每条路由独占一块且仅首行有效，False 时读取分组索引。
    BLOCK_M: tl.constexpr,  # 编译期每个 program 的路由行数；与路由对齐时的 block_size 一致。
    BLOCK_N: tl.constexpr,  # 编译期每个 program 计算的输出列数。
    BLOCK_K: tl.constexpr,  # 编译期每轮点积沿归约维 K 处理的元素数。
):
    # 一个 program 计算一个专家的 [BLOCK_M,BLOCK_N] tile；权重逻辑形状 [E,N,K]。
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_pid_n #pid_m 是当前 program 处理的路由行块号，pid_n 是输出列块号。
    pid_n = pid % num_pid_n
    n_post = tl.load(n_post_ptr)
    if pid_m * BLOCK_M >= n_post: #BLOCK_M = sorted_ids中每个行块的大小
        return

    offs = tl.arange(0, BLOCK_M) #offs = [0, 1, ..., 15]
    if naive: #naive=True：每条路由独占一个行块，因此行块号 pid_m 恰好等于原始路由项号。
        # 极稀疏路径每块只启用首行，其余行用哨兵 R 屏蔽。
        token = tl.where(offs == 0, pid_m, num_valid) # token = [pid_m, 6, 6, ..., 6]，长度16
    else:
        token = tl.load(sorted_ptr + pid_m * BLOCK_M + offs) #token = [0, 2, 5, 6, ..., 6]   # 长度16 元素是行块中的各个路由项号

    expert = tl.load(expert_ptr + pid_m) #expert = 1
    if expert < 0:
        return

    # token [BLOCK_M] 是原路由项号；首个 GEMM 除 top_k 找原 token，第二个直接索引展开激活。
    a_row = tl.where(token < num_valid, token // row_div, 0) # a_row = [0, 1, 2, 0] a_row 就是该路由项对应的原始 token 编号
    offs_k = tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    # a_ptrs [BLOCK_M,BLOCK_K]，b_ptrs [BLOCK_K,BLOCK_N]，按 stride 将权重逻辑转置。
    a_ptrs = a_ptr + a_row[:, None] * stride_am + offs_k[None, :] * stride_ak # a_ptrs [block_m, BLOCK_K]，每行对应一个原始 token 的输入向量
    b_ptrs = ( #有转置效果 b_ptrs [block_k, BLOCK_N]，每行对应一个专家的权重向量
        b_ptr
        + expert * stride_be
        + offs_k[:, None] * stride_bk
        + offs_n[None, :] * stride_bn 
    )

    # FP32 累加 tile [BLOCK_M,BLOCK_N]；越界 token/特征由 load mask 补零。
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _k in range(0, tl.cdiv(K, BLOCK_K)):
        k = _k * BLOCK_K
        a = tl.load(
            a_ptrs,
            mask=(token[:, None] < num_valid) & (offs_k[None, :] + k < K),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=(offs_k[:, None] + k < K) & (offs_n[None, :] < N),
            other=0.0,
        )
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # 仅 Down GEMM 乘一次路由系数：w [BLOCK_M] 沿输出列广播。
    if mul_w:
        w = tl.load(topk_w_ptr + token, mask=token < num_valid, other=0.0)
        acc = acc * w[:, None]

    # 按原路由号散射回 C [R,N]，恢复原顺序，供后续按 top_k 求和。 R 为路由项个数
    tl.store(
        c_ptr + token[:, None] * stride_cm + offs_n[None, :] * stride_cn,
        acc.to(c_ptr.dtype.element_ty),
        mask=(token[:, None] < num_valid) & (offs_n[None, :] < N),
    )


# 准备输出缓冲区并启动分组 GEMM，预清零被跳过的远端专家贡献。
def _gemm(
    A: torch.Tensor,  # 输入 [输入行数,K]；Gate/Up 为 [M,H]，Down 为 [R,i]，R=M*top_k。
    B: torch.Tensor,  # 本地专家权重 [E,N,K]；Gate/Up 为 [E,2i,H]，Down 为 [E,H,i]。
    *,  # 后续参数必须使用参数名传入。
    sorted_ids: torch.Tensor | None,  # 分组路由项号 [容量C]，padding 为 R；naive 路径传 None。
    expert_ids: torch.Tensor,  # 每行块的本地专家号；分组路径 [块容量Q]，naive 路径 [R]，-1 表示无效。
    num_post: torch.Tensor,  # GPU int32 [1]；分组路径为补齐后的有效行数，naive 路径为 R*block_m。
    num_valid: int,  # 路由槽位总数 R=M*top_k（含远端路由），决定输出行数和路由索引上界。
    row_div: int,  # 路由项号除以此值得到 A 的行号；Gate/Up 为 top_k，Down 为 1。
    block_m: int,  # 每个 program 的路由行数，与分组补齐使用的块大小一致。 token维度
    block_n: int,  # 每个 program 计算的输出列数。 输出维度
    block_k: int,  # 每轮点积沿归约维 K 处理的元素数；K 与 top_k 无关。
    warps: int,  # 每个 Triton program 使用的 warp 数。
    stages: int,  # 传给 Triton 编译器的软件流水级数。
    grid_tokens: int,  # 启动网格使用的行数；分组路径为容量C，naive 路径为 R*block_m。
    out_key: tuple,  # 输出缓存键（用途、GPU编号、R、N、dtype），用于复用输出缓冲区。
    naive: bool,  # True 为每条路由独占一块的路径，False 为按专家分组路径。
    topk_w: torch.Tensor | None = None,  # 可选路由权重 [R]；Down 传入并逐行加权，Gate/Up 不传。
) -> torch.Tensor:
    # A [输入行数,K] × B[e].T [K,N] → C [max(R,1),N]；R=num_valid 含远端路由。
    _, K = A.shape #A [M,H] [R,i]
    _, N, Kb = B.shape #B [E,2i,H] [E,H,i]
    assert Kb == K
    C = _scratch(out_key, shape=(max(num_valid, 1), N), dtype=A.dtype, device=A.device) #找到或创建输出缓冲区
    # 远端专家编号为 -1，kernel 会跳过；预清零避免残留上次调用的贡献。
    C.zero_()
    if num_valid == 0 or grid_tokens == 0:
        return C
    sorted_ids = expert_ids if sorted_ids is None else sorted_ids
    tw = topk_w if topk_w is not None else A
    # grid 按固定容量启动，kernel 用设备上的 num_post 跳过无效块，避免 .item() 同步。
    grid = (triton.cdiv(grid_tokens, block_m) * triton.cdiv(N, block_n),)
    _gemm_kernel[grid](
        A,
        B,
        C,
        sorted_ids,
        expert_ids,
        num_post,
        tw,
        num_valid,
        N,
        K,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(2),
        B.stride(1),
        C.stride(0),
        C.stride(1),
        row_div=row_div,
        mul_w=topk_w is not None,
        naive=naive,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=warps,
        num_stages=stages,
    )
    return C


# 执行专家分组、Gate/Up GEMM、SwiGLU、加权 Down GEMM 和 Top-K 求和。
def forward(
    *,
    hidden_states: torch.Tensor, # [M,H]
    topk_ids: torch.Tensor,  # [M,top_K]
    topk_weights: torch.Tensor, # [M,top_K]
    w13_weight: torch.Tensor, # [E,2i,H]
    w2_weight: torch.Tensor, # [E,H,i]
) -> torch.Tensor:
    # hidden [M,H]、本地编号/权重 [M,top_k]、w13 [E,2i,H]、w2 [E,H,i]。
    w13 = w13_weight.contiguous()
    w2 = w2_weight.contiguous()
    M, top_k = hidden_states.shape[0], int(topk_ids.shape[1])
    E, num_valid = w13.shape[0], M * top_k #这里的 E 是当前 EP rank 持有的本地专家数。当 ep_size=1 时，它才等于全局专家数。
    dev = hidden_states.device.index or 0
    block_m, block_n, block_k, warps, stages = _blocks(M, E, top_k)

    if M * top_k * 4 <= E:
        # 每条路由占一块：expert_ids [R]，num_post [1] 保存虚拟行数 R*block_m。
        expert_ids = topk_ids.reshape(-1).to(torch.int32)
        grid_tokens = expert_ids.numel() * block_m
        num_post = torch.empty(1, dtype=torch.int32, device=topk_ids.device)
        num_post.fill_(grid_tokens)
        sorted_ids, naive = None, True
    else:
        # 按专家分组并补齐：sorted_ids [容量C]，expert_ids [块容量Q]，num_post [1]。
        sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, block_m, E) #topk_ids [M,top_k] block_m=4
        # 缩小块大小示意：M=3 个 token，top_k=2，E=3，block_m=4；n=M*top_k=6。
        # topk_ids [3,2] = [[1,0], [1,2], [0,1]]，展平后的路由项号为 0..5。
        # 专家 0/1/2 分别收到路由项 [1,4] / [0,2,5] / [3]，各补齐为 4 行。
        # CUDA 路径容量 C=n+E*(block_m-1)=15，块容量 Q=ceil(C/block_m)=4。
        # 一种合法输出（同专家内顺序可变；6 是 padding 哨兵）：
        # sorted_ids [15] = [
        # 1,4,6,6, 
        # 0,2,5,6,
        # 3,6,6,6, 
        # 6,6,6]
        # expert_ids [4] = [0,1,2,-1]：前三块分别属于专家 0/1/2，尾部容量块无效。
        # num_post [1] = [12]：有效区间为 sorted_ids[:12]，包含各专家内部的 padding。
        # sorted_ids 保存路由项号 r，原 token 为 r//top_k；最后 3 项仅为容量余量。
        grid_tokens, naive = sorted_ids.numel(), False

    # gate_up [max(R,1),2i]，内部顺序 [up,gate]；row_div=top_k 复用原输入。
    gate_up = _gemm(
        hidden_states,
        w13,
        sorted_ids=sorted_ids,
        expert_ids=expert_ids,
        num_post=num_post,
        num_valid=num_valid,
        row_div=top_k,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warps=warps,
        stages=stages,
        grid_tokens=grid_tokens,
        out_key=("gu", dev, num_valid, w13.shape[1], hidden_states.dtype),  # 输出缓存键："gu"=Gate/Up用途，dev=GPU编号，num_valid=路由槽位数R=M*top_k（含远端），w13.shape[1]=输出维度2i，hidden_states.dtype=输出数据类型。
        naive=naive,
    )
    # 激活 [max(R,1),i] → down [max(R,1),H]，每路已乘对应的 topk_weights。
    down = _gemm(
        silu_and_mul(gate_up), #[R,i]
        w2, #[E,H,i]
        sorted_ids=sorted_ids,
        expert_ids=expert_ids,
        num_post=num_post,
        num_valid=num_valid,
        row_div=1,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warps=warps,
        stages=stages,
        grid_tokens=grid_tokens,
        out_key=("dn", dev, num_valid, w2.shape[1], hidden_states.dtype),  # 输出缓存键："dn"=Down用途，dev=GPU编号，num_valid=路由槽位数R=M*top_k（含远端），w2.shape[1]=输出维度H，hidden_states.dtype=输出数据类型。
        naive=naive,
        topk_w=topk_weights.reshape(-1).contiguous(),
    )
    return moe_sum(down, M, top_k) # down [R,H]= [M * top_k, H] → out [M,H]，沿 top_k 求和。
