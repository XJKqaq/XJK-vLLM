#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/cub.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>


// 辅助算子：路由对齐、top-K 求和、SwiGLU；不包含专家 GEMM。
// M/K/H=token数/每token专家数/隐藏维度；n=M*K，E=本地专家数，B=对齐块大小。
#define CEILDIV(x, y) (((x) + (y) - 1) / (y)) //向上取整，计算需要多少个行块
#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif

namespace vllm_moe {


// 读取并校验本地专家号，无效或远端专家返回 -1。
template <typename scalar_t>
__device__ __forceinline__ int get_local_expert_id(size_t idx,
                                                  const scalar_t* __restrict__ topk_ids,
                                                  int32_t num_experts) {
  int expert_id = static_cast<int>(topk_ids[idx]);
  if (expert_id >= num_experts || expert_id < 0) return -1;
  return expert_id;
}

// 统计专家路由数并计算对齐区间，生成各计算块的专家编号。
template <typename scalar_t>
__device__ void _moe_align_block_size(
    const scalar_t* __restrict__ topk_ids, int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids, int32_t* __restrict__ total_tokens_post_pad,
    int32_t num_experts, int32_t padded_num_experts, int32_t experts_per_warp,
    int32_t block_size, size_t numel, int32_t* __restrict__ cumsum,
    int32_t max_num_tokens_padded, int32_t max_num_m_blocks) {
  // 对齐输出 int32：sorted_token_ids [容量C]、expert_ids [ceil(C/B)]、有效长度 [1]。
  // 排序保存原路由项号 r（原 token 为 r/K）；padding 填 n，容量尾部专家号填 -1。
  extern __shared__ int32_t shared_counts[];

  // 两个 block 分工：block 1 填哨兵，block 0 统计；实际散射在后续 kernel 执行。
  if (blockIdx.x % 2) {
    for (size_t it = threadIdx.x; it < static_cast<size_t>(max_num_tokens_padded);
         it += blockDim.x) {
      sorted_token_ids[it] = static_cast<int32_t>(numel);
    }
    return;
  }

  const int warp_id = threadIdx.x / WARP_SIZE;
  const int lane_id = threadIdx.x % WARP_SIZE;
  const int my_expert_start = warp_id * experts_per_warp;
  for (int i = lane_id; i < experts_per_warp; i+= WARP_SIZE) {
    if (my_expert_start + i < padded_num_experts) {
      shared_counts[my_expert_start + i] = 0;
    }
  }
  __syncthreads();

  const size_t tid = threadIdx.x;
  const size_t stride = blockDim.x;
  for (size_t i = tid; i < numel; i += stride) {
    int expert_id = get_local_expert_id(i, topk_ids, num_experts);
    if (expert_id != -1) {
      atomicAdd(&shared_counts[expert_id], 1); //多线程并发更新
    }
  }
  __syncthreads();

  using BlockScan = cub::BlockScan<int32_t, 1024>;
  __shared__ typename BlockScan::TempStorage temp_storage;

  int expert_count = 0;
  int expert_id = threadIdx.x;
  if (expert_id < num_experts) {
    expert_count = shared_counts[expert_id];
    expert_count = CEILDIV(expert_count, block_size) * block_size;//对齐到 block_size 的整数倍
  }

  int cumsum_val;
  // 每专家计数向 B 取整后做排他前缀和；cumsum [E+1] 给出各专家起点与有效长度 L。
  BlockScan(temp_storage).ExclusiveSum(expert_count, cumsum_val); //cumsum_val = 编号比自己小的所有线程的expert_count之和
  if (expert_id <= num_experts) {
    cumsum[expert_id] = cumsum_val;
  }
  if (expert_id == num_experts) {
    total_tokens_post_pad[0] = cumsum_val;
  }
  __syncthreads();

  if (threadIdx.x < num_experts) {
    for (int i = cumsum[threadIdx.x]; i < cumsum[threadIdx.x + 1]; i += block_size) {
      expert_ids[i / block_size] = threadIdx.x;
    }
  }
  const size_t fill_start_idx = cumsum[num_experts] / block_size + threadIdx.x;
  for (size_t i = fill_start_idx; i < static_cast<size_t>(max_num_m_blocks);
       i += blockDim.x) {
    expert_ids[i] = -1;
  }
}

// 在单个线程块内完成小批量路由的计数、前缀和及索引散射。
template <typename scalar_t, int32_t fill_threads>
__device__ void _moe_align_block_size_small_batch_expert(
    const scalar_t* __restrict__ topk_ids, int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids, int32_t* __restrict__ total_tokens_post_pad,
    int32_t num_experts, int32_t block_size, size_t numel,
    int32_t max_num_tokens_padded, int32_t max_num_m_blocks) {
  if (threadIdx.x < fill_threads) {
    for (size_t it = threadIdx.x; it < static_cast<size_t>(max_num_tokens_padded);
         it += fill_threads) {
      sorted_token_ids[it] = static_cast<int32_t>(numel); //将 sorted_token_ids分配的所有位置 填充为 numel
    }
    // 填充线程也须参与计算线程的三次 block 级同步，才能安全退出。
    __syncthreads();
    __syncthreads();
    __syncthreads();
    return;
  }

  const size_t tid = threadIdx.x - fill_threads; //线程编号
  const size_t stride = blockDim.x - fill_threads; //除填充线程外的线程数

  extern __shared__ int32_t shared_mem[];
  // 小批次共享内存：cumsum [E+1]，tokens_cnts [T+1,E]；T 为除填充线程外的线程数。
  int32_t* cumsum = shared_mem;
  int32_t* tokens_cnts = shared_mem + num_experts + 1; //统计每个线程分配的专家路由数，tokens_cnts [T+1,E]

  for (int i = 0; i < num_experts; ++i) {
    tokens_cnts[(tid + 1) * num_experts + i] = 0;
  }

  for (size_t i = tid; i < numel; i += stride) {
    int expert_id = get_local_expert_id(i, topk_ids, num_experts);
    if (expert_id != -1) {
      tokens_cnts[(tid + 1) * num_experts + expert_id] += 1;
    }
  }
  __syncthreads();

  if (tid < static_cast<size_t>(num_experts)) {
    tokens_cnts[tid] = 0;
    for (int i = 1; i <= static_cast<int>(stride); ++i) {
      tokens_cnts[i * num_experts + tid] += tokens_cnts[(i - 1) * num_experts + tid];
    }
  } //tokens_cnts[tid, e] 表示：在计算编号tid之前的计算线程一共处理了多少条发往专家 e 的路由项。
  __syncthreads();

  if (tid == 0) {
    cumsum[0] = 0;
    for (int i = 1; i <= num_experts; ++i) {
      cumsum[i] =
          cumsum[i - 1] +
          CEILDIV(tokens_cnts[stride * num_experts + i - 1], block_size) * block_size;
    }
    total_tokens_post_pad[0] = cumsum[num_experts]; //cumsum[i] 既是专家 i-1 区间的结束位置，也是i专家区间的起点。
  }
  __syncthreads();

  if (tid < static_cast<size_t>(num_experts)) {
    for (int i = cumsum[tid]; i < cumsum[tid + 1]; i += block_size) { //expert tid 分配的块区间区间是
      expert_ids[i / block_size] = static_cast<int32_t>(tid);//[cumsum[tid]/block_size, cumsum[tid + 1]/block_size）
    }
  }
  const size_t fill_start_idx = cumsum[num_experts] / block_size + tid;
  for (size_t i = fill_start_idx; i < static_cast<size_t>(max_num_m_blocks);
       i += stride) {
    expert_ids[i] = -1;
  }

  for (size_t i = tid; i < numel; i += stride) {
    int expert_id = get_local_expert_id(i, topk_ids, num_experts);
    if (expert_id != -1) {
      // 线程前缀计数 + 专家起点分配互不重叠的区间，小批次散射无需原子操作。
      int32_t rank_post_pad =
          tokens_cnts[tid * num_experts + expert_id] + cumsum[expert_id];//tokens_cnts[tid, expert_id]：初始为前面线程处理专家expert_id的路由总数
      sorted_token_ids[rank_post_pad] = static_cast<int32_t>(i);
      ++tokens_cnts[tid * num_experts + expert_id];//本线程已经写入一条该专家的路由，游标加一。
      //以后如果同一线程再次遇到这个专家，就写到下一个位置，避免覆盖。
    }
  }
}

// 按专家区间的原子游标，将有效路由索引散射到分组后的输出位置。
template <typename scalar_t>
__device__ void _count_and_sort_expert_tokens(
    const scalar_t* __restrict__ topk_ids, int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ cumsum_buffer, size_t numel, int32_t num_experts,
    int32_t max_num_tokens_padded) {
  const size_t tid = blockIdx.y * blockDim.x + threadIdx.x;
  const size_t stride = blockDim.x * gridDim.y;
  for (size_t i = tid; i < numel; i += stride) {
    int expert_id = get_local_expert_id(i, topk_ids, num_experts);
    if (expert_id != -1) {
      // 通用散射用专家游标分配写位置；同一专家内部顺序不必固定。
      int32_t rank_post_pad = atomicAdd(&cumsum_buffer[expert_id], 1);
      sorted_token_ids[rank_post_pad] = static_cast<int32_t>(i);
    }
  }
  (void)max_num_tokens_padded;
}

// 启动通用对齐第一阶段，生成专家计数、对齐区间及填充哨兵。
template <typename scalar_t>
__global__ void moe_align_block_size_kernel(
    const scalar_t* __restrict__ topk_ids, int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids, int32_t* __restrict__ total_tokens_post_pad,
    int32_t num_experts, int32_t padded_num_experts, int32_t experts_per_warp,
    int32_t block_size, size_t numel, int32_t* __restrict__ cumsum,
    int32_t max_num_tokens_padded) {
  _moe_align_block_size(topk_ids, sorted_token_ids, expert_ids,
                        total_tokens_post_pad, num_experts, padded_num_experts,
                        experts_per_warp, block_size, numel, cumsum,
                        max_num_tokens_padded,
                        CEILDIV(max_num_tokens_padded, block_size));
}

// 启动通用对齐第二阶段，将原路由索引按专家分组写出。
template <typename scalar_t>
__global__ void count_and_sort_expert_tokens_kernel(
    const scalar_t* __restrict__ topk_ids, int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ cumsum_buffer, size_t numel, int32_t num_experts,
    int32_t max_num_tokens_padded) {
  _count_and_sort_expert_tokens(topk_ids, sorted_token_ids, cumsum_buffer, numel,
                                num_experts, max_num_tokens_padded);
}

// 启动小批量专用 kernel，在单个线程块内完成路由对齐。
template <typename scalar_t, int32_t fill_threads>
__global__ void moe_align_block_size_small_batch_expert_kernel(
    const scalar_t* __restrict__ topk_ids, int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids, int32_t* __restrict__ total_tokens_post_pad,
    int32_t num_experts, int32_t block_size, size_t numel,
    int32_t max_num_tokens_padded) {
  _moe_align_block_size_small_batch_expert<scalar_t, fill_threads>(
      topk_ids, sorted_token_ids, expert_ids, total_tokens_post_pad, num_experts,
      block_size, numel, max_num_tokens_padded,
      CEILDIV(max_num_tokens_padded, block_size));
}

// 校验输入并选择小批量或通用两阶段 CUDA 路由对齐实现。
void moe_align_block_size(torch::Tensor topk_ids, int64_t num_experts,
                          int64_t block_size, torch::Tensor sorted_token_ids,
                          torch::Tensor experts_ids,
                          torch::Tensor num_tokens_post_pad) { //cuda.py中 moe_align_block_size c++入口程序
  TORCH_CHECK(topk_ids.is_cuda(), "topk_ids must be CUDA");
  TORCH_CHECK(sorted_token_ids.dtype() == torch::kInt32);
  TORCH_CHECK(experts_ids.dtype() == torch::kInt32);
  TORCH_CHECK(num_tokens_post_pad.dtype() == torch::kInt32);

  // 在输入设备的当前 stream 启动，保证统计/填充完成后才执行散射。
  const at::cuda::OptionalCUDAGuard device_guard(device_of(topk_ids));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  int64_t padded_num_experts =
      ((num_experts + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE;
  TORCH_CHECK(padded_num_experts < 1024, "padded_num_experts must be < 1024");

  AT_DISPATCH_INTEGRAL_TYPES(topk_ids.scalar_type(), "moe_align_block_size", [&] {
    const bool small_batch =
        (topk_ids.numel() < 1024) && (num_experts <= 64);
    // 少量路由且 E<=64 时单 block 完成；否则使用统计、散射两个 kernel。
    if (small_batch) { //小批量
      const int32_t threads = std::max<int32_t>(static_cast<int32_t>(num_experts),
                                                WARP_SIZE); // thread = max(num_experts, 32)
      const int32_t shared_mem_size =
          ((threads + 1) * num_experts + (num_experts + 1)) * sizeof(int32_t);
      constexpr int32_t fill_threads = 256;
      auto kernel =
          moe_align_block_size_small_batch_expert_kernel<scalar_t, fill_threads>; // scalar_t定义数据类型, fill_threads定义编译期常量
      kernel<<<1, fill_threads + threads, shared_mem_size, stream>>>(
          topk_ids.data_ptr<scalar_t>(),
          sorted_token_ids.data_ptr<int32_t>(), experts_ids.data_ptr<int32_t>(),
          num_tokens_post_pad.data_ptr<int32_t>(),
          static_cast<int32_t>(num_experts), static_cast<int32_t>(block_size),
          static_cast<size_t>(topk_ids.numel()),
          static_cast<int32_t>(sorted_token_ids.size(0)));
    } else {
      auto cumsum_buffer =
          torch::empty({num_experts + 1}, topk_ids.options().dtype(torch::kInt32));
      int threads = 1024;
      threads = ((threads + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE; //threads补全为WARP_SIZE的整数倍
      size_t num_warps = CEILDIV(padded_num_experts, WARP_SIZE);
      size_t shared_mem_size = num_warps * WARP_SIZE * sizeof(int32_t);//这块共享内存用于保存各专家的路由计数。
      auto align_kernel = moe_align_block_size_kernel<scalar_t>;
      align_kernel<<<2, threads, shared_mem_size, stream>>>(
          topk_ids.data_ptr<scalar_t>(),
          sorted_token_ids.data_ptr<int32_t>(), experts_ids.data_ptr<int32_t>(),
          num_tokens_post_pad.data_ptr<int32_t>(),
          static_cast<int32_t>(num_experts),
          static_cast<int32_t>(padded_num_experts), WARP_SIZE,
          static_cast<int32_t>(block_size),
          static_cast<size_t>(topk_ids.numel()),
          cumsum_buffer.data_ptr<int32_t>(),
          static_cast<int32_t>(sorted_token_ids.size(0)));
      // sorted_token_ids [C]：初始化为哨兵 n，等待第二阶段写入真实路由项号。
      // cumsum [E+1]：各专家的补齐区间边界。
      // total_tokens_post_pad [1]：有效总长度 L。
      // expert_ids [ceil(C/B)]：有效块填写专家号，尾部填写 -1。
      const int block_threads = std::min(256, threads);
      const int num_blocks =
          (topk_ids.numel() + block_threads - 1) / block_threads;
      const int actual_blocks = std::min(num_blocks, 65535);
      dim3 gridDims(1, actual_blocks);
      count_and_sort_expert_tokens_kernel<scalar_t>
          <<<gridDims, block_threads, 0, stream>>>(
              topk_ids.data_ptr<scalar_t>(),
              sorted_token_ids.data_ptr<int32_t>(),
              cumsum_buffer.data_ptr<int32_t>(),
              static_cast<size_t>(topk_ids.numel()),
              static_cast<int32_t>(num_experts),
              static_cast<int32_t>(sorted_token_ids.size(0)));
    }
  });
}


template <typename scalar_t>
// 求和：已加权 input [M,K,H] → output [M,H]；按连续 16 字节元素组分工，FP32 累加。
constexpr int MOE_SUM_VEC = 16 / sizeof(scalar_t);

// 沿编译期固定的 Top-K 维向量化求和，以 FP32 累加后写回模型类型。
template <typename scalar_t, int TOPK>
__global__ void moe_sum_vec_kernel(scalar_t* __restrict__ out,
                                   const scalar_t* __restrict__ input,
                                   int64_t num_tokens, int d, //d= H
                                   int64_t stride_token, int64_t stride_topk) {
  constexpr int VEC = MOE_SUM_VEC<scalar_t>; //每组VEC个元素，16字节对齐
  const int64_t n_vec = d / VEC; //一个 token 的 H 个隐藏特征，可以分成n_vec组，每组 VEC 个元素。
  const int64_t total = num_tokens * n_vec; //一共有 total 个组，每个组有 VEC 个元素。
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (int64_t)gridDim.x * blockDim.x) {
    const int64_t token = i / n_vec; //处理的token号
    const int64_t v = i % n_vec; //处理的token的组号
    const scalar_t* in_tok = input + token * stride_token + v * VEC;
    float acc[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) acc[j] = 0.f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      const scalar_t* src = in_tok + k * stride_topk;
#pragma unroll
      for (int j = 0; j < VEC; ++j) acc[j] += static_cast<float>(src[j]);
    }
    scalar_t* dst = out + token * d + v * VEC;
#pragma unroll
    for (int j = 0; j < VEC; ++j) dst[j] = static_cast<scalar_t>(acc[j]);
  }
}

// 沿运行时指定的 Top-K 维向量化求和，覆盖非特化的 K 值。
template <typename scalar_t>
__global__ void moe_sum_vec_dynamic_kernel(
    scalar_t* __restrict__ out, const scalar_t* __restrict__ input,
    int64_t num_tokens, int d, int topk, int64_t stride_token,
    int64_t stride_topk) {
  constexpr int VEC = MOE_SUM_VEC<scalar_t>;
  const int64_t n_vec = d / VEC;
  const int64_t total = num_tokens * n_vec;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (int64_t)gridDim.x * blockDim.x) {
    const int64_t token = i / n_vec;
    const int64_t v = i % n_vec;
    const scalar_t* in_tok = input + token * stride_token + v * VEC;
    float acc[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) acc[j] = 0.f;
    for (int k = 0; k < topk; ++k) {
      const scalar_t* src = in_tok + k * stride_topk;
#pragma unroll
      for (int j = 0; j < VEC; ++j) acc[j] += static_cast<float>(src[j]);
    }
    scalar_t* dst = out + token * d + v * VEC;
#pragma unroll
    for (int j = 0; j < VEC; ++j) dst[j] = static_cast<scalar_t>(acc[j]);
  }
}

// 按输入步长逐元素求 Top-K 和，作为无法向量化时的回退。
template <typename scalar_t>
__global__ void moe_sum_scalar_kernel(scalar_t* __restrict__ out,
                                      const scalar_t* __restrict__ input, int d,
                                      int topk, int64_t stride_token,
                                      int64_t stride_topk,
                                      int64_t stride_hidden) {
  const int64_t token_idx = blockIdx.x; //每个 block 处理一个 token
  const scalar_t* in_tok = input + token_idx * stride_token;
  for (int64_t idx = threadIdx.x; idx < d; idx += blockDim.x) {
    float x = 0.f;
    for (int k = 0; k < topk; ++k) {
      x += static_cast<float>(in_tok[k * stride_topk + idx * stride_hidden]);
    }
    out[token_idx * d + idx] = static_cast<scalar_t>(x);
  }
}

// 校验专家输出并按对齐条件和 K 值选择向量化或标量求和 kernel。
void moe_sum(torch::Tensor input, torch::Tensor output) { //input [M,K,H] → output [M,H]
  TORCH_CHECK(input.is_cuda() && output.is_cuda());
  TORCH_CHECK(output.is_contiguous());
  TORCH_CHECK(input.dim() == 3 && output.dim() == 2);
  TORCH_CHECK(input.size(0) == output.size(0));
  TORCH_CHECK(input.size(2) == output.size(1));

  const int hidden_size = static_cast<int>(input.size(2));
  const int64_t num_tokens = output.size(0);
  const int topk = static_cast<int>(input.size(1));
  const int64_t stride_token = input.stride(0);
  const int64_t stride_topk = input.stride(1);
  const int64_t stride_hidden = input.stride(2);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, input.scalar_type(),
      "moe_sum", [&] {
        auto* out_ptr = output.data_ptr<scalar_t>();
        auto* in_ptr = input.data_ptr<scalar_t>();
        constexpr int VEC = MOE_SUM_VEC<scalar_t>;
        constexpr int WIDTH = VEC * sizeof(scalar_t);
        // 隐藏维、步长和地址满足对齐条件才走分组路径 即1个线程处理8个相邻特征；否则按 stride 逐元素处理。
        const bool can_vec =
            (stride_hidden == 1) && (hidden_size % VEC == 0) &&
            (stride_token % VEC == 0) && (stride_topk % VEC == 0) &&
            (reinterpret_cast<uintptr_t>(in_ptr) % WIDTH == 0) &&
            (reinterpret_cast<uintptr_t>(out_ptr) % WIDTH == 0);
        if (can_vec) {
          const int64_t n_vec = hidden_size / VEC; //一个 token 的 H 个隐藏特征，1组固定处理16字节，可以分成多少组，每组 VEC 个元素。
          const int64_t total = num_tokens * n_vec;//所有 token 的特征组总数
          const int block = 256;
          const dim3 grid(std::min<int64_t>((total + block - 1) / block, 65535));
          switch (topk) {
            case 1:
              moe_sum_vec_kernel<scalar_t, 1><<<grid, block, 0, stream>>>(
                  out_ptr, in_ptr, num_tokens, hidden_size, stride_token,
                  stride_topk);
              break;
            case 2:
              moe_sum_vec_kernel<scalar_t, 2><<<grid, block, 0, stream>>>(
                  out_ptr, in_ptr, num_tokens, hidden_size, stride_token,
                  stride_topk);
              break;
            case 4:
              moe_sum_vec_kernel<scalar_t, 4><<<grid, block, 0, stream>>>(
                  out_ptr, in_ptr, num_tokens, hidden_size, stride_token,
                  stride_topk);
              break;
            case 8:
              moe_sum_vec_kernel<scalar_t, 8><<<grid, block, 0, stream>>>(
                  out_ptr, in_ptr, num_tokens, hidden_size, stride_token,
                  stride_topk);
              break;
            default:
              moe_sum_vec_dynamic_kernel<scalar_t><<<grid, block, 0, stream>>>(
                  out_ptr, in_ptr, num_tokens, hidden_size, topk, stride_token,
                  stride_topk);
              break;
          }
        } else {
          dim3 grid(num_tokens);
          dim3 block(std::min(hidden_size, 1024));
          moe_sum_scalar_kernel<scalar_t><<<grid, block, 0, stream>>>(
              out_ptr, in_ptr, hidden_size, topk, stride_token, stride_topk,
              stride_hidden);
        }
      });
}


// 以 FP32 计算单个数值的 SiLU 激活。
template <typename T>
__device__ __forceinline__ float silu_f(float x) {
  return x / (1.f + ::expf(-x));
}

// 逐行将一半特征做 SiLU 后与另一半相乘，由模板参数决定激活哪半。
// 连续 input [...,2d] → out [...,d]；act_first 决定 SiLU 作用于前半还是后半。
template <typename scalar_t, bool act_first>
__global__ void act_and_mul_kernel(scalar_t* __restrict__ out,
                                   const scalar_t* __restrict__ input, int d) {
  const int64_t token = blockIdx.x; //路由行号
  const scalar_t* x_ptr = input + token * 2 * d;
  const scalar_t* y_ptr = x_ptr + d;
  scalar_t* out_ptr = out + token * d;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float a = static_cast<float>(x_ptr[i]);
    float b = static_cast<float>(y_ptr[i]);
    float r;
    if constexpr (act_first) {
      r = silu_f<scalar_t>(a) * b;
    } else {
      r = a * silu_f<scalar_t>(b);
    }
    out_ptr[i] = static_cast<scalar_t>(r);
  }
}

// 校验激活输入输出，并按数据类型和激活顺序启动 CUDA kernel。
void launch_act_and_mul(torch::Tensor& out, torch::Tensor& input, bool act_first) {
  TORCH_CHECK(input.is_cuda() && out.is_cuda()); // input [R,2i] out [R,i]，R=token数，i=隐藏维度
  TORCH_CHECK(input.size(-1) % 2 == 0);
  const int d = static_cast<int>(input.size(-1) / 2);
  TORCH_CHECK(out.size(-1) == d); //  d = i
  const int64_t num_tokens = input.numel() / input.size(-1);
  TORCH_CHECK(out.numel() / d == num_tokens);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(num_tokens); // 每个block处理一行input
  dim3 block(std::min(d, 1024));

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, input.scalar_type(),
      "act_and_mul", [&] {
        if (act_first) {
          act_and_mul_kernel<scalar_t, true><<<grid, block, 0, stream>>>(
              out.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(), d);
        } else {
          act_and_mul_kernel<scalar_t, false><<<grid, block, 0, stream>>>(
              out.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(), d);
        }
      });
}

// 接收 [gate,up] 布局，计算 silu(gate)*up。
void silu_and_mul(torch::Tensor& out, torch::Tensor& input) {
  launch_act_and_mul(out, input, /*act_first=*/true);
}

// 接收 [up,gate] 布局，计算 up*silu(gate)，供 Python MoE 包装层使用。
void mul_and_silu(torch::Tensor& out, torch::Tensor& input) {
  launch_act_and_mul(out, input, /*act_first=*/false);
}

}  // namespace vllm_moe

// 向 Python 扩展模块注册路由对齐、专家求和及两种激活接口。
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_align_block_size", &vllm_moe::moe_align_block_size,
        "MoE align block size (CUDA)");
  m.def("moe_sum", &vllm_moe::moe_sum, "MoE sum over topk (CUDA)");
  m.def("silu_and_mul", &vllm_moe::silu_and_mul, "silu(gate)*up for [gate|up]");
  m.def("mul_and_silu", &vllm_moe::mul_and_silu, "up*silu(gate) for [up|gate]");
}
