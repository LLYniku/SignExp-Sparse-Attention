#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>

#include <cmath>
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

__global__ void rank_major_union_from_topk_kernel(
    const long* topk_indices,
    const long* forced,
    long* out,
    unsigned char* visited,
    int heads,
    int candidates_per_head,
    int token_budget,
    int forced_count,
    int tokens) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }

    int out_count = 0;
    for (int i = 0; i < forced_count && out_count < token_budget; ++i) {
        long token = forced[i];
        if (token >= 0 && token < tokens && visited[token] == 0) {
            visited[token] = 1;
            out[out_count++] = token;
        }
    }

    for (int rank = 0; rank < candidates_per_head && out_count < token_budget; ++rank) {
        for (int head = 0; head < heads && out_count < token_budget; ++head) {
            long token = topk_indices[static_cast<int64_t>(head) * candidates_per_head + rank];
            if (token >= 0 && token < tokens && visited[token] == 0) {
                visited[token] = 1;
                out[out_count++] = token;
            }
        }
    }

    // This mirrors the vectorized reference behavior for pathological duplicate
    // candidate sets: keep the requested visible budget instead of returning a
    // shorter tensor. Normal SignExp top-k inputs reach token_budget before this.
    for (int token = 0; token < tokens && out_count < token_budget; ++token) {
        if (visited[token] == 0) {
            visited[token] = 1;
            out[out_count++] = token;
        }
    }
}

template <typename scalar_t>
__global__ void rank_major_union_gather_direct_compact_kernel(
    const long* topk_indices,
    const long* forced,
    const scalar_t* key,
    const scalar_t* value,
    long* selected,
    unsigned char* visited,
    scalar_t* out_key,
    scalar_t* out_value,
    int heads,
    int kv_heads,
    int candidates_per_head,
    int token_budget,
    int forced_count,
    int tokens,
    int head_dim,
    bool sort_selected) {
    if (blockIdx.x != 0) {
        return;
    }

    if (threadIdx.x == 0) {
        int out_count = 0;
        for (int i = 0; i < forced_count && out_count < token_budget; ++i) {
            long token = forced[i];
            if (token >= 0 && token < tokens && visited[token] == 0) {
                visited[token] = 1;
                selected[out_count++] = token;
            }
        }

        for (int rank = 0; rank < candidates_per_head && out_count < token_budget; ++rank) {
            for (int head = 0; head < heads && out_count < token_budget; ++head) {
                long token = topk_indices[static_cast<int64_t>(head) * candidates_per_head + rank];
                if (token >= 0 && token < tokens && visited[token] == 0) {
                    visited[token] = 1;
                    selected[out_count++] = token;
                }
            }
        }

        for (int token = 0; token < tokens && out_count < token_budget; ++token) {
            if (visited[token] == 0) {
                visited[token] = 1;
                selected[out_count++] = token;
            }
        }

        if (sort_selected) {
            for (int i = 0; i < token_budget - 1; ++i) {
                int best = i;
                long best_val = selected[i];
                for (int j = i + 1; j < token_budget; ++j) {
                    long cur = selected[j];
                    if (cur < best_val) {
                        best = j;
                        best_val = cur;
                    }
                }
                if (best != i) {
                    long tmp = selected[i];
                    selected[i] = selected[best];
                    selected[best] = tmp;
                }
            }
        }
    }
    __syncthreads();

    int n_rep = heads / kv_heads;
    int64_t total = static_cast<int64_t>(heads) * token_budget * head_dim;
    for (int64_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
        int d = static_cast<int>(idx % head_dim);
        int64_t tmp = idx / head_dim;
        int pos = static_cast<int>(tmp % token_budget);
        int head = static_cast<int>(tmp / token_budget);
        int kv_head = head / n_rep;
        long token = selected[pos];
        int64_t src = (static_cast<int64_t>(kv_head) * tokens + token) * head_dim + d;
        int64_t dst = (static_cast<int64_t>(head) * token_budget + pos) * head_dim + d;
        out_key[dst] = key[src];
        out_value[dst] = value[src];
    }
}

template <typename scalar_t>
__global__ void direct_indexed_attention_kernel(
    const scalar_t* query,
    const scalar_t* key,
    const scalar_t* value,
    const long* selected,
    scalar_t* out,
    int heads,
    int kv_heads,
    int selected_tokens,
    int tokens,
    int head_dim,
    float scale,
    int scratch_stride,
    float* score_scratch) {
    int head = blockIdx.x;
    if (head >= heads) {
        return;
    }
    int kv_head = head / (heads / kv_heads);
    float* scores = score_scratch + static_cast<int64_t>(head) * scratch_stride;

    if (threadIdx.x == 0) {
        float max_score = -INFINITY;
        for (int pos = 0; pos < selected_tokens; ++pos) {
            long token = selected[pos];
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                int64_t q_idx = static_cast<int64_t>(head) * head_dim + d;
                int64_t k_idx = (static_cast<int64_t>(kv_head) * tokens + token) * head_dim + d;
                dot += static_cast<float>(query[q_idx]) * static_cast<float>(key[k_idx]);
            }
            float score = dot * scale;
            scores[1 + pos] = score;
            max_score = fmaxf(max_score, score);
        }
        float denom = 0.0f;
        for (int pos = 0; pos < selected_tokens; ++pos) {
            float ex = expf(scores[1 + pos] - max_score);
            scores[1 + pos] = ex;
            denom += ex;
        }
        scores[0] = denom;
    }
    __syncthreads();

    float denom = scores[0];
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int pos = 0; pos < selected_tokens; ++pos) {
            long token = selected[pos];
            float prob = scores[1 + pos] / denom;
            int64_t v_idx = (static_cast<int64_t>(kv_head) * tokens + token) * head_dim + d;
            acc += prob * static_cast<float>(value[v_idx]);
        }
        int64_t out_idx = static_cast<int64_t>(head) * head_dim + d;
        out[out_idx] = static_cast<scalar_t>(acc);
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

torch::Tensor rank_major_union_from_topk(
    torch::Tensor topk_indices,
    int64_t token_budget,
    torch::Tensor forced_indices,
    int64_t seq_len) {
    TORCH_CHECK(topk_indices.is_cuda(), "topk_indices must be CUDA");
    TORCH_CHECK(forced_indices.is_cuda(), "forced_indices must be CUDA");
    TORCH_CHECK(topk_indices.dim() == 2, "topk_indices must be [heads, candidates_per_head]");
    TORCH_CHECK(forced_indices.dim() == 1, "forced_indices must be 1-D");
    TORCH_CHECK(topk_indices.size(0) > 0, "topk_indices must have at least one head");
    TORCH_CHECK(seq_len > 0, "seq_len must be positive");

    auto device = topk_indices.device();
    auto stream = at::cuda::getCurrentCUDAStream(device.index()).stream();
    int heads = static_cast<int>(topk_indices.size(0));
    int candidates_per_head = static_cast<int>(topk_indices.size(1));
    int tokens = static_cast<int>(seq_len);
    int k = static_cast<int>(std::min<int64_t>(std::max<int64_t>(token_budget, 0), seq_len));
    if (k <= 0) {
        return torch::empty({0}, torch::TensorOptions().device(device).dtype(torch::kLong));
    }

    auto forced_all = forced_indices.to(torch::kLong).contiguous();
    int forced_count = static_cast<int>(std::min<int64_t>(forced_all.numel(), k));
    auto forced = forced_all;
    if (forced_all.numel() > forced_count) {
        forced = forced_all.narrow(0, 0, forced_count).contiguous();
    }
    auto topk = topk_indices.to(torch::kLong).contiguous();
    auto out = torch::empty({k}, torch::TensorOptions().device(device).dtype(torch::kLong));
    auto visited = torch::empty({tokens}, torch::TensorOptions().device(device).dtype(torch::kUInt8));
    check_cuda(cudaMemsetAsync(visited.data_ptr<unsigned char>(), 0, static_cast<size_t>(tokens), stream), "clear visited");

    rank_major_union_from_topk_kernel<<<1, 1, 0, stream>>>(
        topk.data_ptr<long>(),
        forced.data_ptr<long>(),
        out.data_ptr<long>(),
        visited.data_ptr<unsigned char>(),
        heads,
        candidates_per_head,
        k,
        forced_count,
        tokens);
    check_cuda(cudaGetLastError(), "rank major union from topk");

    auto out_begin = thrust::device_pointer_cast(out.data_ptr<long>());
    thrust::sort(thrust::cuda::par.on(stream), out_begin, out_begin + k);
    check_cuda(cudaGetLastError(), "sort selected topk-union output");
    return out;
}

std::vector<torch::Tensor> rank_major_union_gather_direct_compact(
    torch::Tensor topk_indices,
    int64_t token_budget,
    torch::Tensor forced_indices,
    torch::Tensor key,
    torch::Tensor value,
    int64_t num_heads,
    int64_t seq_len,
    bool sort_output) {
    TORCH_CHECK(topk_indices.is_cuda(), "topk_indices must be CUDA");
    TORCH_CHECK(forced_indices.is_cuda(), "forced_indices must be CUDA");
    TORCH_CHECK(key.is_cuda() && value.is_cuda(), "key/value must be CUDA");
    TORCH_CHECK(topk_indices.dim() == 2, "topk_indices must be [heads, candidates_per_head]");
    TORCH_CHECK(forced_indices.dim() == 1, "forced_indices must be 1-D");
    TORCH_CHECK(key.dim() == 4 && value.dim() == 4, "key/value must be [1, kv_heads, tokens, head_dim]");
    TORCH_CHECK(key.sizes() == value.sizes(), "key/value shapes must match");
    TORCH_CHECK(key.size(0) == 1, "direct compact prototype currently supports batch=1");
    TORCH_CHECK(key.size(2) >= seq_len && value.size(2) >= seq_len, "key/value sequence length is shorter than seq_len");
    TORCH_CHECK(num_heads == topk_indices.size(0), "num_heads must match topk_indices heads");
    TORCH_CHECK(num_heads % key.size(1) == 0, "num_heads must be divisible by kv_heads");
    TORCH_CHECK(key.scalar_type() == value.scalar_type(), "key/value dtypes must match");

    auto device = topk_indices.device();
    auto stream = at::cuda::getCurrentCUDAStream(device.index()).stream();
    int heads = static_cast<int>(num_heads);
    int kv_heads = static_cast<int>(key.size(1));
    int candidates_per_head = static_cast<int>(topk_indices.size(1));
    int tokens = static_cast<int>(seq_len);
    int head_dim = static_cast<int>(key.size(3));
    int k = static_cast<int>(std::min<int64_t>(std::max<int64_t>(token_budget, 0), seq_len));
    if (k <= 0) {
        auto empty_selected = torch::empty({0}, torch::TensorOptions().device(device).dtype(torch::kLong));
        auto empty_key = torch::empty({1, heads, 0, head_dim}, key.options());
        auto empty_value = torch::empty_like(empty_key);
        return {empty_selected, empty_key, empty_value};
    }

    auto topk = topk_indices.to(torch::kLong).contiguous();
    auto forced_all = forced_indices.to(torch::kLong).contiguous();
    int forced_count = static_cast<int>(std::min<int64_t>(forced_all.numel(), k));
    auto forced = forced_all;
    if (forced_all.numel() > forced_count) {
        forced = forced_all.narrow(0, 0, forced_count).contiguous();
    }
    auto key_c = key.contiguous();
    auto value_c = value.contiguous();
    auto selected = torch::empty({k}, torch::TensorOptions().device(device).dtype(torch::kLong));
    auto visited = torch::empty({tokens}, torch::TensorOptions().device(device).dtype(torch::kUInt8));
    auto out_key = torch::empty({1, heads, k, head_dim}, key.options());
    auto out_value = torch::empty_like(out_key);
    check_cuda(cudaMemsetAsync(visited.data_ptr<unsigned char>(), 0, static_cast<size_t>(tokens), stream), "clear direct compact visited");

    constexpr int threads = 256;
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        key_c.scalar_type(),
        "rank_major_union_gather_direct_compact",
        [&] {
            rank_major_union_gather_direct_compact_kernel<scalar_t><<<1, threads, 0, stream>>>(
                topk.data_ptr<long>(),
                forced.data_ptr<long>(),
                key_c.data_ptr<scalar_t>(),
                value_c.data_ptr<scalar_t>(),
                selected.data_ptr<long>(),
                visited.data_ptr<unsigned char>(),
                out_key.data_ptr<scalar_t>(),
                out_value.data_ptr<scalar_t>(),
                heads,
                kv_heads,
                candidates_per_head,
                k,
                forced_count,
                tokens,
                head_dim,
                sort_output);
        });
    check_cuda(cudaGetLastError(), "rank major union gather direct compact");
    return {selected, out_key, out_value};
}

torch::Tensor direct_indexed_attention(
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor selected_indices,
    int64_t num_heads,
    int64_t seq_len) {
    TORCH_CHECK(query.is_cuda() && key.is_cuda() && value.is_cuda() && selected_indices.is_cuda(), "all tensors must be CUDA");
    TORCH_CHECK(query.dim() == 4, "query must be [1, heads, 1, head_dim]");
    TORCH_CHECK(key.dim() == 4 && value.dim() == 4, "key/value must be [1, kv_heads, tokens, head_dim]");
    TORCH_CHECK(key.sizes() == value.sizes(), "key/value shapes must match");
    TORCH_CHECK(query.size(0) == 1 && query.size(2) == 1, "direct attention prototype supports batch=1 and q_len=1");
    TORCH_CHECK(key.size(0) == 1, "direct attention prototype supports batch=1");
    TORCH_CHECK(num_heads == query.size(1), "num_heads must match query heads");
    TORCH_CHECK(num_heads % key.size(1) == 0, "num_heads must be divisible by kv_heads");
    TORCH_CHECK(query.size(3) == key.size(3), "query/key head_dim must match");
    TORCH_CHECK(key.scalar_type() == value.scalar_type() && query.scalar_type() == key.scalar_type(), "query/key/value dtypes must match");

    auto device = query.device();
    auto stream = at::cuda::getCurrentCUDAStream(device.index()).stream();
    int heads = static_cast<int>(num_heads);
    int kv_heads = static_cast<int>(key.size(1));
    int selected_tokens = static_cast<int>(selected_indices.numel());
    int tokens = static_cast<int>(seq_len);
    int head_dim = static_cast<int>(query.size(3));
    auto q_c = query.contiguous();
    auto k_c = key.contiguous();
    auto v_c = value.contiguous();
    auto selected = selected_indices.to(torch::kLong).contiguous();
    auto out = torch::empty({1, heads, 1, head_dim}, query.options());
    if (selected_tokens <= 0) {
        return out.zero_();
    }
    auto score_scratch = torch::empty({heads, selected_tokens + 1}, torch::TensorOptions().device(device).dtype(torch::kFloat32));
    constexpr int threads = 256;
    float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half,
        at::ScalarType::BFloat16,
        q_c.scalar_type(),
        "direct_indexed_attention",
        [&] {
            direct_indexed_attention_kernel<scalar_t><<<heads, threads, 0, stream>>>(
                q_c.data_ptr<scalar_t>(),
                k_c.data_ptr<scalar_t>(),
                v_c.data_ptr<scalar_t>(),
                selected.data_ptr<long>(),
                out.data_ptr<scalar_t>(),
                heads,
                kv_heads,
                selected_tokens,
                tokens,
                head_dim,
                scale,
                selected_tokens + 1,
                score_scratch.data_ptr<float>());
        });
    check_cuda(cudaGetLastError(), "direct indexed attention");
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rank_major_union", &rank_major_union, "SignExp rank-major shared union (CUDA)");
    m.def("rank_major_union_from_topk", &rank_major_union_from_topk, "SignExp rank-major shared union from per-head topk indices (CUDA)");
    m.def("rank_major_union_gather_direct_compact", &rank_major_union_gather_direct_compact, "SignExp rank-major union plus direct K/V compact prototype (CUDA)");
    m.def("direct_indexed_attention", &direct_indexed_attention, "SignExp direct indexed attention prototype (CUDA)");
}
