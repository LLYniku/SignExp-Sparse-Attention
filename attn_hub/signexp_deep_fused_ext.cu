#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>

#include <limits>
#include <stdexcept>

namespace {

__global__ void init_token_indices_i64(long* out, int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = idx;
    }
}

__global__ void init_head_token_indices_i64(long* out, int heads, int tokens) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(heads) * tokens;
    if (idx < total) {
        out[idx] = idx % tokens;
    }
}

__global__ void mask_forced_scores(
    float* scores,
    const long* forced,
    int forced_count,
    int heads,
    int tokens,
    float min_value) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = heads * forced_count;
    if (idx >= total) {
        return;
    }
    int head = idx / forced_count;
    int fpos = idx - head * forced_count;
    long token = forced[fpos];
    if (token >= 0 && token < tokens) {
        scores[static_cast<int64_t>(head) * tokens + token] = min_value;
    }
}

__global__ void mark_rank_major_first_pos(
    const long* sorted_idx,
    int* first_pos,
    int heads,
    int tokens,
    int remaining_k) {
    int pos = blockIdx.x * blockDim.x + threadIdx.x;
    int total = heads * remaining_k;
    if (pos >= total) {
        return;
    }
    int rank = pos / heads;
    int head = pos - rank * heads;
    long token = sorted_idx[static_cast<int64_t>(head) * tokens + rank];
    if (token >= 0 && token < tokens) {
        atomicMin(first_pos + token, pos);
    }
}

__global__ void copy_selected(
    long* out,
    const long* forced,
    int forced_count,
    const long* candidate_tokens,
    int remaining_k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = forced_count + remaining_k;
    if (idx >= total) {
        return;
    }
    if (idx < forced_count) {
        out[idx] = forced[idx];
    } else {
        out[idx] = candidate_tokens[idx - forced_count];
    }
}

inline void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

}  // namespace

torch::Tensor rank_major_union(torch::Tensor scores, int64_t token_budget, torch::Tensor forced_indices) {
    TORCH_CHECK(scores.is_cuda(), "scores must be CUDA");
    TORCH_CHECK(forced_indices.is_cuda(), "forced_indices must be CUDA");
    TORCH_CHECK(scores.dim() == 2, "scores must be [heads, tokens]");
    TORCH_CHECK(forced_indices.dim() == 1, "forced_indices must be 1-D");
    TORCH_CHECK(scores.size(0) > 0 && scores.size(1) > 0, "scores must be non-empty");

    auto device = scores.device();
    auto stream = at::cuda::getCurrentCUDAStream(device.index()).stream();
    int heads = static_cast<int>(scores.size(0));
    int tokens = static_cast<int>(scores.size(1));
    int k = static_cast<int>(std::min<int64_t>(std::max<int64_t>(token_budget, 0), scores.size(1)));
    if (k <= 0) {
        return torch::empty({0}, torch::TensorOptions().device(device).dtype(torch::kLong));
    }

    auto forced_all = forced_indices.to(torch::kLong).contiguous();
    int forced_count = static_cast<int>(std::min<int64_t>(forced_all.numel(), k));
    auto forced = forced_all;
    if (forced_all.numel() > forced_count) {
        forced = forced_all.narrow(0, 0, forced_count).contiguous();
    }
    int remaining_k = k - forced_count;

    if (remaining_k <= 0) {
        auto out = forced.clone();
        auto out_ptr = thrust::device_pointer_cast(out.data_ptr<long>());
        thrust::sort(thrust::cuda::par.on(stream), out_ptr, out_ptr + k);
        check_cuda(cudaGetLastError(), "sort forced output");
        return out;
    }

    auto work_scores = scores.to(torch::kFloat32).contiguous();
    auto sorted_idx = torch::empty({heads, tokens}, torch::TensorOptions().device(device).dtype(torch::kLong));
    int threads = 256;
    int64_t total_scores = static_cast<int64_t>(heads) * tokens;
    int blocks = static_cast<int>((total_scores + threads - 1) / threads);
    init_head_token_indices_i64<<<blocks, threads, 0, stream>>>(
        sorted_idx.data_ptr<long>(),
        heads,
        tokens);
    check_cuda(cudaGetLastError(), "init head token indices");

    if (forced_count > 0) {
        int mask_total = heads * forced_count;
        int mask_blocks = (mask_total + threads - 1) / threads;
        mask_forced_scores<<<mask_blocks, threads, 0, stream>>>(
            work_scores.data_ptr<float>(),
            forced.data_ptr<long>(),
            forced_count,
            heads,
            tokens,
            -std::numeric_limits<float>::infinity());
        check_cuda(cudaGetLastError(), "mask forced scores");
    }

    float* score_ptr = work_scores.data_ptr<float>();
    long* idx_ptr = sorted_idx.data_ptr<long>();
    for (int h = 0; h < heads; ++h) {
        auto key_begin = thrust::device_pointer_cast(score_ptr + static_cast<int64_t>(h) * tokens);
        auto key_end = key_begin + tokens;
        auto val_begin = thrust::device_pointer_cast(idx_ptr + static_cast<int64_t>(h) * tokens);
        thrust::sort_by_key(
            thrust::cuda::par.on(stream),
            key_begin,
            key_end,
            val_begin,
            thrust::greater<float>());
    }
    check_cuda(cudaGetLastError(), "per-head score sort");

    int large_pos = heads * remaining_k + forced_count + tokens + 1;
    auto first_pos = torch::full(
        {tokens},
        large_pos,
        torch::TensorOptions().device(device).dtype(torch::kInt32));
    int mark_total = heads * remaining_k;
    int mark_blocks = (mark_total + threads - 1) / threads;
    mark_rank_major_first_pos<<<mark_blocks, threads, 0, stream>>>(
        sorted_idx.data_ptr<long>(),
        first_pos.data_ptr<int>(),
        heads,
        tokens,
        remaining_k);
    check_cuda(cudaGetLastError(), "mark rank-major first positions");

    auto token_order = torch::empty({tokens}, torch::TensorOptions().device(device).dtype(torch::kLong));
    int token_blocks = (tokens + threads - 1) / threads;
    init_token_indices_i64<<<token_blocks, threads, 0, stream>>>(token_order.data_ptr<long>(), tokens);
    check_cuda(cudaGetLastError(), "init token order");

    auto pos_begin = thrust::device_pointer_cast(first_pos.data_ptr<int>());
    auto pos_end = pos_begin + tokens;
    auto tok_begin = thrust::device_pointer_cast(token_order.data_ptr<long>());
    thrust::sort_by_key(thrust::cuda::par.on(stream), pos_begin, pos_end, tok_begin);
    check_cuda(cudaGetLastError(), "sort first positions");

    auto out = torch::empty({k}, torch::TensorOptions().device(device).dtype(torch::kLong));
    int copy_blocks = (k + threads - 1) / threads;
    copy_selected<<<copy_blocks, threads, 0, stream>>>(
        out.data_ptr<long>(),
        forced.data_ptr<long>(),
        forced_count,
        token_order.data_ptr<long>(),
        remaining_k);
    check_cuda(cudaGetLastError(), "copy selected");

    auto out_begin = thrust::device_pointer_cast(out.data_ptr<long>());
    thrust::sort(thrust::cuda::par.on(stream), out_begin, out_begin + k);
    check_cuda(cudaGetLastError(), "sort selected output");
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rank_major_union", &rank_major_union, "SignExp rank-major shared union (CUDA)");
}
