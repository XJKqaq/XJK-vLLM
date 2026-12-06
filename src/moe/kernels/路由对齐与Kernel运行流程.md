# MoE 路由对齐与 Kernel 运行流程

本文对照本目录当前实现，记录 MoE 计算中的路由对齐、线程分工与结果聚合过程，重点展开通用规模 CUDA 对齐路径。代码阅读顺序为：

1. [cuda.py](cuda.py)：Python 包装、容量计算、输出缓冲区复用。
2. [moe_kernels.cu](moe_kernels.cu)：CUDA 对齐入口、两种对齐实现、激活与求和。
3. [triton.py](triton.py)：调用对齐、两次 grouped GEMM、最终求和。

## 1. 先分清四种编号

设 M 为本轮 token 数，K 为每个 token 的路由槽位数，H 为隐藏维度，E 为本地专家数，B 为 `block_size`，n=M×K 为原始路由项数量。专家号已经通过上层 `expert_map` 映射为本地编号，远端路由为 -1。

输入 `topk_ids` 是形状 `[M,K]` 的整数张量。展平后 `flat` 的形状为 `[n]`。

```python
r = token_id * K + slot   # 原始路由项编号
token_id = r // K         # 原 token 编号
slot = r % K              # token 内的路由槽位
expert_id = flat[r]       # 本地专家号
```

另一个编号是分组后的输出位置 `pos`：

```python
sorted_ids[pos] = r
```

`sorted_ids` 存原始路由项编号，不存专家号，也不直接存原 token 编号。对齐函数只组织索引；hidden 特征仍在原来的 `[M,H]` 输入中，由 GEMM 根据索引读取。

还要区分两种“块”：CUDA block 是一组线程；GEMM 行块是 B 条路由构成的数据块，后者由 `expert_ids` 标注专家归属。二者不应混用。

## 2. 三个输出分别表示什么

三个输出都是与输入位于同一设备的 int32 张量：

- `sorted_ids [C]`：按专家分组的原路由项编号；padding 哨兵是 n，合法路由项号为 0～n-1。
- `expert_ids [Q]`：每个 B 行块使用哪个本地专家，Q=ceil(C/B)；额外容量块填 -1。
- `num_post [1]`：本轮所有专家补齐后的使用长度 L，包含专家区间内的 padding。

其中 C 为预分配容量上界，通常大于等于 L。有效路由数、补齐后长度 L、分配容量 C 是三个不同的量。

## 3. 整条调用链

```mermaid
flowchart TD
    A["Triton forward：输入 hidden 与本地专家号"] --> B{"n × 4 ≤ E？"}
    B -->|是| C["每条路由独占一个行块，跳过 align"]
    B -->|否| D["cuda.py：moe_align_block_size"]
    D --> E{"自定义 CUDA 扩展可用？"}
    E -->|否| F["_align_torch 回退"]
    E -->|是| G{"n < 1024 且 E ≤ 64？"}
    G -->|是| H["小规模：单个 CUDA block 完成对齐"]
    G -->|否| I["通用 Kernel 1：统计、区间、初始化"]
    I --> J["通用 Kernel 2：散射路由项编号"]
    C --> K["GEMM1 → SwiGLU → 加权 GEMM2 → Top-K 求和"]
    F --> K
    H --> K
    J --> K
```

这里有两层独立的路径选择：Triton 先决定是否调用 align；真正进入 CUDA 对齐入口后，再选择小规模或通用实现。

## 4. Python 包装层：分配容量与复用输出

对应 `cuda.py` 中的 `align_capacity` 和 `moe_align_block_size`。

### 4.1 展平与空输入

```python
flat = topk_ids.reshape(-1)
n = flat.numel()
```

n 为 0 时返回两个空 int32 张量和 `[0]`，不启动 CUDA 对齐。

### 4.2 容量上界

```python
C = n + E * (B - 1)
if n < E:
    C = min(n * B, C)
Q = (C + B - 1) // B
```

每个专家最多补 B-1 行，因此第一项给出上界。n<E 时，收到路由的专家最多 n 个，可以进一步收紧容量。

C 不必是 B 的倍数，但实际使用长度 L 一定是 B 的倍数。

### 4.3 输出缓冲复用

缓存 `_ALIGN` 的 key 为：

```python
(device.index or 0, n, E, B)
```

没有匹配缓冲时分配 `sorted_ids [C]`、`expert_ids [Q]`、`num_post [1]`；命中时复用。之后将输入规范为连续的 int32/int64 数组，调用 C++ 扩展原地填写输出。

输出缓存会在后续相同 key 的调用中被覆盖，长期保留某一轮结果需要复制。

固定容量和复用地址有利于 CUDA Graph；后续 GEMM 在设备端读取 `num_post`，无需将实际长度 `.item()` 到 CPU 再决定 grid。通用 C++ 分支仍单独分配临时 `cumsum_buffer`，不能据此把所有临时张量都描述为已池化。PyTorch 对齐回退包含动态筛选与主机侧布尔判断，也不应直接套用自定义 CUDA 路径的捕获性质。

## 5. 完整实例：输入与准备工作

为了逐项追踪，直接调用 `moe_align_block_size`，设：

```python
M, K, E, B = 6, 2, 65, 4
topk_ids = [
    [ 1,  0],
    [ 1,  2],
    [ 0,  1],
    [ 1, -1],
    [ 1,  2],
    [64,  1],
]  # [6,2]
```

这是对齐函数的直接调用示例。E=65 使其进入通用 CUDA 分支；B=4 仅为缩小展示尺寸。若将此输入原样交给当前 Triton `forward`，由于 n×4=48≤65，会先命中跳过 align 的分支，因此不能把它当作该 `forward` 自动进入通用对齐的例子。

展平后：

```text
路由项 r：  0  1  2  3  4  5  6   7  8  9  10  11
目标专家：  1  0  1  2  0  1  1  -1  1  2  64   1
```

输出容量：

```text
n = 12
C = min(12×4, 12+65×3) = 48
Q = ceil(48/4) = 12

sorted_ids [48]
expert_ids [12]
num_post   [1]
```

### 5.1 padded_num_experts：专家计数槽位补齐

```cpp
int64_t padded_num_experts =
    ((num_experts + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE;
```

文件中 WARP_SIZE=32，因此 65 个专家补成 96 个计数槽位。通用路径为 `shared_counts` 配置 96 个 int32 的动态共享内存，即 384 字节。CUB BlockScan 的临时空间另由静态共享内存声明提供。

补齐专家计数槽位不增加实际专家。路由合法性仍按 E=65 检查。这与“每个专家的路由数按 B 补齐”是两种不同的补齐。

### 5.2 cumsum_buffer：跨 kernel 的区间与游标

```cpp
auto cumsum_buffer = torch::empty(
    {num_experts + 1}, topk_ids.options().dtype(torch::kInt32));
```

这是与输入同设备、位于 GPU 全局内存中的 int32 张量 `[E+1]=[66]`。`empty` 不初始化内容，Kernel 1 会写入它。

E 个区间需要 E+1 个边界。Kernel 1 后它保存区间边界，Kernel 2 中前 E 项会被原子加修改为写入游标；Kernel 2 后不能再将这些值当作原始区间起点。

## 6. 通用 Kernel 1：统计、前缀和与初始化

入口为 `moe_align_block_size_kernel`，实际执行 `_moe_align_block_size`。

```cpp
align_kernel<<<2, 1024, shared_mem_size, stream>>>(...);
```

启动 2 个 block，每个 block 1024 个线程：

```text
blockIdx.x=0：计数 → 补齐 → 前缀和 → expert_ids、num_post
blockIdx.x=1：将整个 sorted_ids 填为哨兵 n
```

### 6.1 block 1：初始化 sorted_ids

```cpp
if (blockIdx.x % 2) {
    for (size_t it = threadIdx.x; it < C; it += blockDim.x)
        sorted_token_ids[it] = numel;
    return;
}
```

本例线程 0～47 各写一个位置，得到长度 48、全为 12 的数组。其他线程无需写入。容量更大时，每个线程间隔 1024 继续初始化。

block 1 不参与统计，也不生成前缀和。

### 6.2 block 0：清零共享计数

```cpp
warp_id = threadIdx.x / 32;
lane_id = threadIdx.x % 32;
my_expert_start = warp_id * experts_per_warp;
```

该调用传入 `experts_per_warp=32`，所以：

```text
warp 0 初始化 shared_counts[ 0:32]
warp 1 初始化 shared_counts[32:64]
warp 2 初始化 shared_counts[64:96]
```

随后 `__syncthreads()`，保证本 block 清零完成，再开始计数。动态共享内存属于各自 block，block 1 与 block 0 不共享这块计数数组。

### 6.3 block 0：遍历路由并原子计数

```cpp
for (size_t i = threadIdx.x; i < numel; i += blockDim.x) {
    int expert_id = get_local_expert_id(i, topk_ids, num_experts);
    if (expert_id != -1)
        atomicAdd(&shared_counts[expert_id], 1);
}
__syncthreads();
```

本例线程 0～11 各读一条路由；线程 7 读到 -1，跳过。`get_local_expert_id` 也会过滤大于等于 E 的编号。

不同线程可能同时更新同一个专家计数，因此使用共享内存原子加。对于更大的输入：

```text
线程 0 处理 r=0、1024、2048……
线程 1 处理 r=1、1025、2049……
```

计数结果：

```text
专家 0 ：2 条，路由项 [1,4]
专家 1 ：6 条，路由项 [0,2,5,6,8,11]
专家 2 ：2 条，路由项 [3,9]
专家 64：1 条，路由项 [10]
专家 3～63：0 条
```

总有效路由数为 11。第二次 block 内同步保证所有计数更新完成。

### 6.4 block 0：线程角色切换，每个线程代表一个专家

```cpp
int expert_count = 0;
int expert_id = threadIdx.x;
if (expert_id < num_experts) {
    expert_count = shared_counts[expert_id];
    expert_count = CEILDIV(expert_count, block_size) * block_size;
}
```

这里 `expert_count` 是每个线程自己的局部变量。补齐结果：

```text
线程 0 ：2 → 4
线程 1 ：6 → 8
线程 2 ：2 → 4
线程 3～63：0 → 0
线程 64：1 → 4
线程 65～1023：无真实专家，保持 0
```

同一组线程在不同阶段有不同职责：计数阶段按路由项划分，当前阶段按专家号划分。某个专家可以占多个 B 行块，例如专家 1 占两块。

### 6.5 block 0：1024 个线程做排他前缀和

```cpp
using BlockScan = cub::BlockScan<int32_t, 1024>;
__shared__ typename BlockScan::TempStorage temp_storage;
BlockScan(temp_storage).ExclusiveSum(expert_count, cumsum_val);
```

所有 1024 个线程共同参与，线程 t 的结果是所有编号小于 t 的线程的补齐计数之和：

```text
线程 0 ：0
线程 1 ：4
线程 2 ：4+8=12
线程 3 ：4+8+4=16
线程 4～64：16
线程 65：4+8+4+4=20
```

写回规则是 `threadIdx.x <= E`，因此包含额外的第 E 个边界：

```text
cumsum[0]     = 0
cumsum[1]     = 4
cumsum[2]     = 12
cumsum[3～64] = 16
cumsum[65]    = 20
```

线程 E 同时写 `num_post[0]=20`。对应区间：

```text
专家 0 ：[ 0, 4)
专家 1 ：[ 4,12)
专家 2 ：[12,16)
专家 3～63：空区间 [16,16)
专家 64：[16,20)
```

随后再执行一次 `__syncthreads()`，确保区间边界写完后，线程才读取相邻边界。

### 6.6 block 0：生成每个行块的专家号

```cpp
if (threadIdx.x < num_experts) {
    for (int i = cumsum[threadIdx.x];
         i < cumsum[threadIdx.x + 1]; i += block_size)
        expert_ids[i / block_size] = threadIdx.x;
}
```

每个专家线程按照自己的区间写入：

```text
线程 0 ：起点 0       → expert_ids[0] = 0
线程 1 ：起点 4、8    → expert_ids[1] = 1，expert_ids[2] = 1
线程 2 ：起点 12      → expert_ids[3] = 2
线程 64：起点 16      → expert_ids[4] = 64
```

实际使用块数为 20/4=5，额外容量块从下标 5 开始填 -1：

```text
expert_ids = [0,1,1,2,64,-1,-1,-1,-1,-1,-1,-1]
num_post = [20]
```

Kernel 1 结束时，`sorted_ids` 仍全为 12，等待下一阶段散射。

## 7. 通用 Kernel 2：按原路由编号分工，按专家游标写入

入口为 `count_and_sort_expert_tokens_kernel`，实际执行 `_count_and_sort_expert_tokens`。

### 7.1 启动参数与全局线程编号

```cpp
block_threads = 256;
num_blocks = (numel + 255) / 256;
actual_blocks = min(num_blocks, 65535);
dim3 gridDims(1, actual_blocks);
kernel<<<gridDims, block_threads, 0, stream>>>(...);
```

grid 沿 y 维展开，所以全局线程编号使用 `blockIdx.y`：

```cpp
tid = blockIdx.y * blockDim.x + threadIdx.x;
stride = blockDim.x * gridDim.y;
```

这里 block 不绑定专家。它组织 256 个线程，每个线程按原始路由项编号领取工作。

### 7.2 600 条路由时，各 block/thread 的工作

另取 n=600，启动 3 个 block、每 block 256 个线程：

```text
block 0：thread 0～255 → 路由项   0～255
block 1：thread 0～255 → 路由项 256～511
block 2：thread 0～87  → 路由项 512～599
         thread 88～255 的 tid≥600，不进入循环
```

例如 block 1 的 thread 7：

```text
tid = 1×256+7 = 263
```

它读取 `topk_ids_flat[263]` 获取目标专家；若 K=2，这条路由属于 token 131 的槽位 1。

`stride=768`，第二轮索引已经越界，所以本例每个有效线程只处理一条路由。

### 7.3 核心操作：读取专家、申请位置、写原索引

```cpp
for (size_t i = tid; i < numel; i += stride) {
    int expert_id = get_local_expert_id(i, topk_ids, num_experts);
    if (expert_id != -1) {
        int32_t pos = atomicAdd(&cumsum_buffer[expert_id], 1);
        sorted_token_ids[pos] = static_cast<int32_t>(i);
    }
}
```

线程编号决定读哪条路由；专家游标决定写哪个输出位置。

`atomicAdd` 返回加一之前的旧值，同时推进游标。`cumsum_buffer` 位于全局内存，所有 block 共享同一份，所以来自不同 block、指向同一个专家的线程也能拿到不同位置。

回到 12 条路由的完整实例。专家 1 的游标最初为 4，一种合法的申请顺序是：

```text
路由 0 ：拿到位置 4，游标变 5  → sorted_ids[4] = 0
路由 2 ：拿到位置 5，游标变 6  → sorted_ids[5] = 2
路由 5 ：拿到位置 6，游标变 7  → sorted_ids[6] = 5
路由 6 ：拿到位置 7，游标变 8  → sorted_ids[7] = 6
路由 8 ：拿到位置 8，游标变 9  → sorted_ids[8] = 8
路由 11：拿到位置 9，游标变 10 → sorted_ids[9] = 11
```

专家 1 的区间为 `[4,12)`，只写前 6 个位置，最后两个位置保持哨兵 12。其他专家同理。路由 7 对应 -1，直接跳过。

原子操作的先后不固定，因此同专家内的路由顺序不固定；所有有效路由仍会各自出现一次，且出现在正确的专家区间。

### 7.4 grid-stride loop 为什么存在

```cpp
for (i = tid; i < numel; i += stride)
```

每个线程的索引序列为 `tid、tid+stride、tid+2×stride……`。最大 block 数限制为 65535，总线程数最多为：

```text
T = 65535×256 = 16,776,960
```

若 n>T，线程 0 继续处理路由 T、2T……，线程 1 继续处理 T+1、2T+1……。循环保证受 grid 上限约束时仍能覆盖整个输入。

### 7.5 同步关系

两个 kernel 使用同一 CUDA stream，Kernel 2 在 Kernel 1 完成后才执行，因而不需要 Kernel 1 的两个 block 之间显式同步。

Kernel 1 中的 `__syncthreads()` 仅同步一个 block 内的线程，不能同步其他 block。

Kernel 2 的线程独立读取路由、原子申请位置、写独占槽位，无需 `__syncthreads()`。写入后也没有其他线程在同一 kernel 中消费这些输出；后续同 stream 的 GEMM 会在它结束后读取。

## 8. 完整实例的最终状态

一种合法的输出为：

```python
sorted_ids = [
    1, 4, 12, 12,        # 行块0：专家0
    0, 2, 5, 6,          # 行块1：专家1
    8, 11, 12, 12,       # 行块2：专家1
    3, 9, 12, 12,        # 行块3：专家2
    10, 12, 12, 12,      # 行块4：专家64
] + [12] * 28            # 行块5～11：额外容量

expert_ids = [0,1,1,2,64] + [-1] * 7
num_post = [20]
```

这时三个数量是：有效路由 11 条，实际补齐长度 20，分配容量 48。

被修改的临时游标为：

```text
cumsum[0]  = 2     原起点0  + 实际路由数2
cumsum[1]  = 10    原起点4  + 实际路由数6
cumsum[2]  = 14    原起点12 + 实际路由数2
cumsum[3～63] = 16
cumsum[64] = 17    原起点16 + 实际路由数1
cumsum[65] = 20    总长度边界不参与原子加
```

Kernel 2 不会把游标推进到 padding 末尾，只按真实写入条数推进。最终边界已经保存在 `num_post`，块归属已经保存在 `expert_ids`，后续 GEMM 不依赖这些被修改的游标。

## 9. 对比小规模对齐路径

进入条件为 n<1024 且 E≤64。入口为 `moe_align_block_size_small_batch_expert_kernel`，只启动一个 block：

```text
前256个线程：初始化 sorted_ids 哨兵
后T个线程：计数、前缀和、生成块归属、散射
T=max(E,32)
```

共享内存分成 `cumsum [E+1]` 和 `tokens_cnts [T+1,E]` 两部分。

1. 每个计算线程统计自己处理的路由，写到 `tokens_cnts[tid+1,e]`，不同线程使用不同计数行。
2. 每个专家线程沿线程维累加，形成“前面线程处理此专家的路由数”。
3. 计算线程0根据所有专家总数，计算补齐区间和 `num_post`。
4. 生成 `expert_ids`。
5. 每个线程利用“专家区间起点 + 前面线程的路由数 + 本线程已写数量”定位输出。

例如某专家起点为 4，线程0有2条该专家路由、线程1有1条：线程0写位置4、5，线程1从4+2=6开始写。每个线程的区间提前分开，因此无需散射时的原子加。

填充线程也参与三次 block 级同步后才能返回，与计算线程的三次 `__syncthreads()` 配对，确保初始化、计数、前缀信息与边界在被使用前已经就绪。

## 10. 对齐结果如何进入后续计算

### 10.1 GEMM1：索引决定输入行，expert_ids 决定权重

Triton 每个 program 计算一个专家行块、一个输出列块的 tile。设行块号为 q：

```python
if q * B >= num_post[0]:
    return
expert = expert_ids[q]
route_ids = sorted_ids[q*B : (q+1)*B]
```

合法路由项 r 映射到输入行 `r//K`；哨兵 n 通过 mask 屏蔽。

例如实例中的行块2：

```text
expert=1
route_ids=[8,11,12,12]
合法路由项=[8,11]
原token=[4,5]
```

设 i 为本地专家中间维度，权重 `w13 [E,2i,H]` 按 `[up|gate]` 存放。GEMM1 根据专家号读取权重，将 `hidden [M,H]` 投影到 `gate_up [n,2i]`。

虽然执行顺序按专家组织，输出按原路由项 r 写回：

```python
gate_up[r] = hidden[r//K] @ w13[expert].T
```

因此不需要再对中间结果做一次显式逆排序。

### 10.2 SwiGLU：每个 block 处理一条路由行

`cuda.py` 的 Python 函数名为 `silu_and_mul`，但它传给 CUDA 的是 `mul_and_silu`，对应 `[up|gate]` 布局：

```python
up, gate = gate_up.chunk(2, dim=-1)
activation = up * silu(gate)  # [n,i]
```

CUDA 的 `act_and_mul_kernel` 使用 `blockIdx.x` 选择路由行，block 内线程沿中间特征维分工：

```text
block r：处理第r条路由
thread t：处理特征 t、t+blockDim.x、t+2×blockDim.x……
```

block 线程数为 min(i,1024)。另一入口 `silu_and_mul` 则激活前半部分，用于 `[gate|up]` 布局，阅读时要区分 Python 包装名与 C++ 导出名。

### 10.3 GEMM2：直接读路由行，再乘一次路由权重

`activation [n,i]` 已按原路由项排列，所以第二次 GEMM 用 r 直接读取输入行，`row_div=1`；第一次 GEMM 则是 `row_div=K`。

```python
down[r] = activation[r] @ w2[expert].T
down[r] *= topk_weights.reshape(-1)[r]
```

其中 `w2 [E,H,i]`，`topk_weights [M,K]`，输出 `down [n,H]`。路由权重在 GEMM2 写回前乘入，只乘一次。

GEMM 输出缓冲预先清零，远端路由被跳过后保留零贡献，避免复用缓冲时残留上一轮数值。

### 10.4 moe_sum：将 K 条路由还原成一个 token 输出

输入视为 `[M,K,H]`，沿 K 求和得到 `[M,H]`：

```python
out = down.view(M,K,H).sum(dim=1)
```

`moe_sum_vec_kernel` 和动态K版本按连续16字节对应的特征组分工。若模型类型为fp16，每组8个元素；线程全局编号决定 token 和特征组，线程内部遍历K并以FP32累加。常见K有模板特化，其他K使用动态循环。

不满足向量化条件时，`moe_sum_scalar_kernel` 每个 block 处理一个 token，线程按隐藏特征编号分工，每个线程沿K累加。这里路由权重已经乘过，不再重复加权。

## 11. 复习时检查这些不变量

1. 每条有效原始路由项在 `sorted_ids[:L]` 中恰好出现一次，-1 等无效专家对应的路由不会出现。
2. 每条有效路由被放进其目标专家对应的行块；同专家内顺序可以变化。
3. L 是 B 的倍数；零路由专家占0行，不强制占一块。
4. L以内的空位和L以后的容量尾部都使用哨兵n；`expert_ids[L/B:]` 为-1。
5. 每个专家的块数是 ceil(真实路由数/B)，所以 `expert_ids` 可以连续多次出现同一个专家号。
6. Kernel 1 的 block 0 在不同阶段分别按路由、专家分工；block 1只负责填哨兵。
7. Kernel 2 始终按原路由项分配工作，专家归组由全局原子游标完成。
8. `num_post` 是补齐后长度，不是有效路由条数，也不是预分配容量。
9. align、GEMM、激活、sum 是不同 kernel 调用；“fused MoE”不表示整条链只有一个 CUDA kernel。

阅读定位可直接搜索：`align_capacity`、`moe_align_block_size`、`_moe_align_block_size`、`_count_and_sort_expert_tokens`、`_moe_align_block_size_small_batch_expert`、`_gemm_kernel`、`act_and_mul_kernel`、`moe_sum`。
