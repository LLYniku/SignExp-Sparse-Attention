import contextlib
import math
from typing import Any

import torch
import torch.nn.functional as F
from flash_attn import flash_attn_with_kvcache

try:
    import triton
    import triton.language as tl
except Exception as exc:  # pragma: no cover - exercised on systems without Triton
    triton = None
    tl = None
    _TRITON_IMPORT_ERROR = repr(exc)
else:
    _TRITON_IMPORT_ERROR = None

from .signexpglobal_attn import (
    _build_ansmass_sweep_topk_indices,
    _build_idf_weighted_signexp_scores,
    _project_key_for_selector_score,
    _record_signexp_visible_audit,
    _repeat_kv,
    _retro_retrieval_budget_tokens,
    _signexpglobal_forced_indices_and_budget,
    _signexpglobal_retro_default_forced_indices_and_budget,
)

try:
    from .signexp_deep_fused_cuda import (
        signexp_rank_major_union_cuda,
        signexp_rank_major_union_from_topk_cuda,
    )
except Exception as exc:  # pragma: no cover - import succeeds only when extension deps exist
    signexp_rank_major_union_cuda = None
    signexp_rank_major_union_from_topk_cuda = None
    _SIGNEXP_DEEP_FUSED_IMPORT_ERROR = repr(exc)
else:
    _SIGNEXP_DEEP_FUSED_IMPORT_ERROR = None


def _event_time_ms(device: torch.device | str):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    return start, end


@contextlib.contextmanager
def _profile_stage(records: dict[str, float], name: str, enabled: bool, device: torch.device | str):
    if not enabled or not torch.cuda.is_available():
        yield
        return
    start, end = _event_time_ms(device)
    try:
        yield
    finally:
        end.record()
        end.synchronize()
        records[name] = records.get(name, 0.0) + float(start.elapsed_time(end))


def _device_int_tensor(value: int, device: torch.device | str) -> torch.Tensor:
    return torch.tensor([int(value)], dtype=torch.int32, device=device)


if triton is not None:

    @triton.jit
    def _signexp_score_kernel(
        query_ptr,
        key_ptr,
        out_ptr,
        num_heads: tl.constexpr,
        total_tokens,
        head_dim: tl.constexpr,
        q_stride_b: tl.constexpr,
        q_stride_h: tl.constexpr,
        q_stride_d: tl.constexpr,
        k_stride_b: tl.constexpr,
        k_stride_h: tl.constexpr,
        k_stride_t: tl.constexpr,
        k_stride_d: tl.constexpr,
        o_stride_b: tl.constexpr,
        o_stride_h: tl.constexpr,
        o_stride_t: tl.constexpr,
        scale: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_t = tl.program_id(1)
        bdx = pid_bh // num_heads
        hdx = pid_bh - bdx * num_heads
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_d = tl.arange(0, BLOCK_D)

        q = tl.load(
            query_ptr + bdx * q_stride_b + hdx * q_stride_h + offs_d * q_stride_d,
            mask=offs_d < head_dim,
            other=0.0,
        ).to(tl.float32)
        k = tl.load(
            key_ptr
            + bdx * k_stride_b
            + hdx * k_stride_h
            + offs_t[:, None] * k_stride_t
            + offs_d[None, :] * k_stride_d,
            mask=(offs_t[:, None] < total_tokens) & (offs_d[None, :] < head_dim),
            other=0.0,
        ).to(tl.float32)
        score = tl.sum(k * q[None, :], axis=1) * scale
        tl.store(
            out_ptr + bdx * o_stride_b + hdx * o_stride_h + offs_t * o_stride_t,
            score,
            mask=offs_t < total_tokens,
        )

    @triton.jit
    def _signexp_lut2_score_kernel(
        query_ptr,
        key_ptr,
        out_ptr,
        num_heads: tl.constexpr,
        total_tokens,
        head_dim: tl.constexpr,
        q_stride_b: tl.constexpr,
        q_stride_h: tl.constexpr,
        q_stride_d: tl.constexpr,
        k_stride_b: tl.constexpr,
        k_stride_h: tl.constexpr,
        k_stride_t: tl.constexpr,
        k_stride_d: tl.constexpr,
        o_stride_b: tl.constexpr,
        o_stride_h: tl.constexpr,
        o_stride_t: tl.constexpr,
        scale2: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_t = tl.program_id(1)
        bdx = pid_bh // num_heads
        hdx = pid_bh - bdx * num_heads
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_d = tl.arange(0, BLOCK_D)

        q = tl.load(
            query_ptr + bdx * q_stride_b + hdx * q_stride_h + offs_d * q_stride_d,
            mask=offs_d < head_dim,
            other=0.0,
        ).to(tl.float32)
        k = tl.load(
            key_ptr
            + bdx * k_stride_b
            + hdx * k_stride_h
            + offs_t[:, None] * k_stride_t
            + offs_d[None, :] * k_stride_d,
            mask=(offs_t[:, None] < total_tokens) & (offs_d[None, :] < head_dim),
            other=0.0,
        ).to(tl.float32)
        q_contrib = q[None, :] * scale2
        # For signexp_keep_bits=2, the projected FP16 key is exactly in
        # {-2, -0, +0, +2}. This is a four-entry per-dimension LUT:
        # negative-large -> -2q, zero -> 0, positive-large -> +2q.
        contrib = tl.where(k > 0.0, q_contrib, tl.where(k < 0.0, -q_contrib, 0.0))
        score = tl.sum(contrib, axis=1)
        tl.store(
            out_ptr + bdx * o_stride_b + hdx * o_stride_h + offs_t * o_stride_t,
            score,
            mask=offs_t < total_tokens,
        )

    @triton.jit
    def _signexp_score_epilogue_topm_kernel(
        query_ptr,
        key_ptr,
        out_score_ptr,
        out_index_ptr,
        num_heads: tl.constexpr,
        total_tokens,
        head_dim: tl.constexpr,
        q_stride_b: tl.constexpr,
        q_stride_h: tl.constexpr,
        q_stride_d: tl.constexpr,
        k_stride_b: tl.constexpr,
        k_stride_h: tl.constexpr,
        k_stride_t: tl.constexpr,
        k_stride_d: tl.constexpr,
        block_count: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_D: tl.constexpr,
        LOCAL_M: tl.constexpr,
        scale: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_block = tl.program_id(1)
        bdx = pid_bh // num_heads
        hdx = pid_bh - bdx * num_heads
        offs_t = pid_block * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_d = tl.arange(0, BLOCK_D)

        q = tl.load(
            query_ptr + bdx * q_stride_b + hdx * q_stride_h + offs_d * q_stride_d,
            mask=offs_d < head_dim,
            other=0.0,
        ).to(tl.float32)
        k = tl.load(
            key_ptr
            + bdx * k_stride_b
            + hdx * k_stride_h
            + offs_t[:, None] * k_stride_t
            + offs_d[None, :] * k_stride_d,
            mask=(offs_t[:, None] < total_tokens) & (offs_d[None, :] < head_dim),
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1) * scale
        scores = tl.where(offs_t < total_tokens, scores, -float("inf"))
        large_index = total_tokens + BLOCK_T + 1
        base = (pid_bh * block_count + pid_block) * LOCAL_M

        for m in tl.static_range(0, LOCAL_M):
            best_score = tl.max(scores, axis=0)
            best_index = tl.min(tl.where(scores == best_score, offs_t, large_index), axis=0)
            tl.store(out_score_ptr + base + m, best_score)
            tl.store(out_index_ptr + base + m, best_index)
            scores = tl.where(offs_t == best_index, -float("inf"), scores)

    @triton.jit
    def _signexp_gather_concat_kernel(
        key_ptr,
        value_ptr,
        selected_ptr,
        out_key_ptr,
        out_value_ptr,
        num_heads: tl.constexpr,
        selected_tokens,
        head_dim: tl.constexpr,
        n_rep: tl.constexpr,
        k_stride_b: tl.constexpr,
        k_stride_h: tl.constexpr,
        k_stride_t: tl.constexpr,
        k_stride_d: tl.constexpr,
        v_stride_b: tl.constexpr,
        v_stride_h: tl.constexpr,
        v_stride_t: tl.constexpr,
        v_stride_d: tl.constexpr,
        ok_stride_b: tl.constexpr,
        ok_stride_h: tl.constexpr,
        ok_stride_t: tl.constexpr,
        ok_stride_d: tl.constexpr,
        ov_stride_b: tl.constexpr,
        ov_stride_h: tl.constexpr,
        ov_stride_t: tl.constexpr,
        ov_stride_d: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_k = tl.program_id(1)
        bdx = pid_bh // num_heads
        hdx = pid_bh - bdx * num_heads
        kv_hdx = hdx // n_rep
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        offs_d = tl.arange(0, BLOCK_D)
        selected = tl.load(selected_ptr + offs_k, mask=offs_k < selected_tokens, other=0)

        mask = (offs_k[:, None] < selected_tokens) & (offs_d[None, :] < head_dim)
        key_vals = tl.load(
            key_ptr
            + bdx * k_stride_b
            + kv_hdx * k_stride_h
            + selected[:, None] * k_stride_t
            + offs_d[None, :] * k_stride_d,
            mask=mask,
            other=0.0,
        )
        value_vals = tl.load(
            value_ptr
            + bdx * v_stride_b
            + kv_hdx * v_stride_h
            + selected[:, None] * v_stride_t
            + offs_d[None, :] * v_stride_d,
            mask=mask,
            other=0.0,
        )
        tl.store(
            out_key_ptr
            + bdx * ok_stride_b
            + hdx * ok_stride_h
            + offs_k[:, None] * ok_stride_t
            + offs_d[None, :] * ok_stride_d,
            key_vals,
            mask=mask,
        )
        tl.store(
            out_value_ptr
            + bdx * ov_stride_b
            + hdx * ov_stride_h
            + offs_k[:, None] * ov_stride_t
            + offs_d[None, :] * ov_stride_d,
            value_vals,
            mask=mask,
        )
else:
    _signexp_score_kernel = None
    _signexp_lut2_score_kernel = None
    _signexp_score_epilogue_topm_kernel = None
    _signexp_gather_concat_kernel = None


def _require_triton() -> None:
    if triton is None:
        raise RuntimeError(f"Triton backend requested but Triton is unavailable: {_TRITON_IMPORT_ERROR}")


def signexp_score_triton(query_h: torch.Tensor, signexp_key_h: torch.Tensor) -> torch.Tensor:
    """Compute SignExp selector scores for q_len=1 with a Triton CUDA kernel."""
    _require_triton()
    if not (query_h.is_cuda and signexp_key_h.is_cuda):
        raise RuntimeError("Triton SignExp score kernel requires CUDA tensors")
    if query_h.ndim != 4 or signexp_key_h.ndim != 4 or int(query_h.shape[2]) != 1:
        raise ValueError("Expected query [B,H,1,D] and key [B,H,T,D]")
    bsz, num_heads, _, head_dim = query_h.shape
    if int(signexp_key_h.shape[0]) != int(bsz) or int(signexp_key_h.shape[1]) != int(num_heads):
        raise ValueError("query and key batch/head dimensions must match")
    if int(signexp_key_h.shape[-1]) != int(head_dim):
        raise ValueError("query and key head_dim must match")
    if int(head_dim) > 256:
        raise ValueError(f"Unsupported head_dim for Triton SignExp score kernel: {head_dim}")

    total_tokens = int(signexp_key_h.shape[2])
    out = torch.empty(
        (int(bsz), int(num_heads), 1, total_tokens),
        dtype=query_h.dtype,
        device=query_h.device,
    )
    block_t = 32
    block_d = triton.next_power_of_2(int(head_dim))
    grid = (int(bsz) * int(num_heads), triton.cdiv(total_tokens, block_t))
    _signexp_score_kernel[grid](
        query_h,
        signexp_key_h,
        out,
        int(num_heads),
        total_tokens,
        int(head_dim),
        int(query_h.stride(0)),
        int(query_h.stride(1)),
        int(query_h.stride(3)),
        int(signexp_key_h.stride(0)),
        int(signexp_key_h.stride(1)),
        int(signexp_key_h.stride(2)),
        int(signexp_key_h.stride(3)),
        int(out.stride(0)),
        int(out.stride(1)),
        int(out.stride(3)),
        1.0 / math.sqrt(float(head_dim)),
        BLOCK_T=block_t,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


def signexp_score_lut2_triton(
    query_h: torch.Tensor,
    signexp_key_h: torch.Tensor,
    *,
    group_size: int = 8,
) -> torch.Tensor:
    """Compute keep_bits=2 SignExp scores with a query-dependent LUT kernel.

    The current paper path projects keys by keeping the top two FP16 bits. That
    leaves a four-code proxy per dimension: positive large, negative large, and
    signed zero. The LUT contribution is therefore exact for keep_bits=2, while
    the `group_size` argument records the experimental grouping label used by
    SYS6 reports.
    """
    _require_triton()
    if not (query_h.is_cuda and signexp_key_h.is_cuda):
        raise RuntimeError("Triton SignExp LUT score kernel requires CUDA tensors")
    if query_h.ndim != 4 or signexp_key_h.ndim != 4 or int(query_h.shape[2]) != 1:
        raise ValueError("Expected query [B,H,1,D] and key [B,H,T,D]")
    bsz, num_heads, _, head_dim = query_h.shape
    if int(signexp_key_h.shape[0]) != int(bsz) or int(signexp_key_h.shape[1]) != int(num_heads):
        raise ValueError("query and key batch/head dimensions must match")
    if int(signexp_key_h.shape[-1]) != int(head_dim):
        raise ValueError("query and key head_dim must match")
    if int(head_dim) > 256:
        raise ValueError(f"Unsupported head_dim for Triton SignExp LUT score kernel: {head_dim}")
    if int(group_size) not in {1, 8, 16, 32}:
        raise ValueError(f"Unsupported SYS6 LUT group_size: {group_size}")

    total_tokens = int(signexp_key_h.shape[2])
    out = torch.empty(
        (int(bsz), int(num_heads), 1, total_tokens),
        dtype=query_h.dtype,
        device=query_h.device,
    )
    block_t = 32
    block_d = triton.next_power_of_2(int(head_dim))
    grid = (int(bsz) * int(num_heads), triton.cdiv(total_tokens, block_t))
    _signexp_lut2_score_kernel[grid](
        query_h,
        signexp_key_h,
        out,
        int(num_heads),
        total_tokens,
        int(head_dim),
        int(query_h.stride(0)),
        int(query_h.stride(1)),
        int(query_h.stride(3)),
        int(signexp_key_h.stride(0)),
        int(signexp_key_h.stride(1)),
        int(signexp_key_h.stride(2)),
        int(signexp_key_h.stride(3)),
        int(out.stride(0)),
        int(out.stride(1)),
        int(out.stride(3)),
        2.0 / math.sqrt(float(head_dim)),
        BLOCK_T=block_t,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


def signexp_score_epilogue_topm_triton(
    query_h: torch.Tensor,
    signexp_key_h: torch.Tensor,
    *,
    block_size: int,
    local_m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute block-local SignExp TopM candidates without materializing full scores.

    Returns:
        top_scores: float32 [B, H, num_blocks, local_m]
        top_indices: int64 [B, H, num_blocks, local_m]
    """
    _require_triton()
    if not (query_h.is_cuda and signexp_key_h.is_cuda):
        raise RuntimeError("Triton SignExp score-epilogue TopM kernel requires CUDA tensors")
    if query_h.ndim != 4 or signexp_key_h.ndim != 4 or int(query_h.shape[2]) != 1:
        raise ValueError("Expected query [B,H,1,D] and key [B,H,T,D]")
    bsz, num_heads, _, head_dim = query_h.shape
    if int(signexp_key_h.shape[0]) != int(bsz) or int(signexp_key_h.shape[1]) != int(num_heads):
        raise ValueError("query and key batch/head dimensions must match")
    if int(signexp_key_h.shape[-1]) != int(head_dim):
        raise ValueError("query and key head_dim must match")
    if int(head_dim) > 256:
        raise ValueError(f"Unsupported head_dim for score-epilogue TopM kernel: {head_dim}")
    block_size = int(block_size)
    local_m = int(local_m)
    if block_size not in {128, 256, 512, 1024}:
        raise ValueError(f"Unsupported block_size for score-epilogue TopM: {block_size}")
    if local_m <= 0 or local_m > block_size:
        raise ValueError(f"local_m must be in [1, block_size], got {local_m}")

    total_tokens = int(signexp_key_h.shape[2])
    block_count = triton.cdiv(total_tokens, block_size)
    top_scores = torch.empty(
        (int(bsz), int(num_heads), int(block_count), local_m),
        dtype=torch.float32,
        device=query_h.device,
    )
    top_indices = torch.empty(
        (int(bsz), int(num_heads), int(block_count), local_m),
        dtype=torch.long,
        device=query_h.device,
    )
    block_d = triton.next_power_of_2(int(head_dim))
    grid = (int(bsz) * int(num_heads), int(block_count))
    _signexp_score_epilogue_topm_kernel[grid](
        query_h,
        signexp_key_h,
        top_scores,
        top_indices,
        int(num_heads),
        total_tokens,
        int(head_dim),
        int(query_h.stride(0)),
        int(query_h.stride(1)),
        int(query_h.stride(3)),
        int(signexp_key_h.stride(0)),
        int(signexp_key_h.stride(1)),
        int(signexp_key_h.stride(2)),
        int(signexp_key_h.stride(3)),
        int(block_count),
        BLOCK_T=block_size,
        BLOCK_D=block_d,
        LOCAL_M=local_m,
        scale=1.0 / math.sqrt(float(head_dim)),
        num_warps=8,
    )
    return top_scores, top_indices


def signexp_gather_concat_triton(
    key_row_kv: torch.Tensor,
    value_row_kv: torch.Tensor,
    selected_idx: torch.Tensor,
    num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather shared token ids from KV heads into compact per-query-head buffers."""
    _require_triton()
    if not (key_row_kv.is_cuda and value_row_kv.is_cuda and selected_idx.is_cuda):
        raise RuntimeError("Triton SignExp gather kernel requires CUDA tensors")
    if key_row_kv.ndim != 4 or value_row_kv.ndim != 4:
        raise ValueError("Expected key/value [B,KVH,T,D]")
    if key_row_kv.shape != value_row_kv.shape:
        raise ValueError("key and value tensors must have identical shapes")
    if selected_idx.ndim != 1:
        raise ValueError("selected_idx must be a 1-D tensor")

    bsz, num_kv_heads, _total_tokens, head_dim = key_row_kv.shape
    num_heads = int(num_heads)
    if num_heads % int(num_kv_heads) != 0:
        raise ValueError(f"num_heads={num_heads} must be divisible by num_kv_heads={num_kv_heads}")
    if int(head_dim) > 256:
        raise ValueError(f"Unsupported head_dim for Triton SignExp gather kernel: {head_dim}")

    selected_idx = selected_idx.contiguous()
    selected_tokens = int(selected_idx.numel())
    out_key = torch.empty(
        (int(bsz), num_heads, selected_tokens, int(head_dim)),
        dtype=key_row_kv.dtype,
        device=key_row_kv.device,
    )
    out_value = torch.empty_like(out_key)
    if selected_tokens == 0:
        return out_key, out_value

    block_k = 16
    block_d = triton.next_power_of_2(int(head_dim))
    grid = (int(bsz) * num_heads, triton.cdiv(selected_tokens, block_k))
    _signexp_gather_concat_kernel[grid](
        key_row_kv,
        value_row_kv,
        selected_idx,
        out_key,
        out_value,
        num_heads,
        selected_tokens,
        int(head_dim),
        num_heads // int(num_kv_heads),
        int(key_row_kv.stride(0)),
        int(key_row_kv.stride(1)),
        int(key_row_kv.stride(2)),
        int(key_row_kv.stride(3)),
        int(value_row_kv.stride(0)),
        int(value_row_kv.stride(1)),
        int(value_row_kv.stride(2)),
        int(value_row_kv.stride(3)),
        int(out_key.stride(0)),
        int(out_key.stride(1)),
        int(out_key.stride(2)),
        int(out_key.stride(3)),
        int(out_value.stride(0)),
        int(out_value.stride(1)),
        int(out_value.stride(2)),
        int(out_value.stride(3)),
        BLOCK_K=block_k,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out_key, out_value


def warmup_signexp_triton_kernels(
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    head_dim: int = 128,
) -> None:
    """Compile the Triton kernels outside timed end-to-end measurements."""
    _require_triton()
    if not torch.cuda.is_available():
        return
    with torch.inference_mode():
        q = torch.randn((1, 32, 1, int(head_dim)), device=device, dtype=dtype)
        sk = torch.randn((1, 32, 256, int(head_dim)), device=device, dtype=dtype)
        _ = signexp_score_triton(q, sk)
        _ = signexp_score_lut2_triton(q, sk, group_size=8)
        _ = signexp_score_epilogue_topm_triton(q, sk, block_size=128, local_m=16)
        key = torch.randn((1, 8, 256, int(head_dim)), device=device, dtype=dtype)
        value = torch.randn_like(key)
        selected = torch.arange(128, device=device, dtype=torch.long)
        _ = signexp_gather_concat_triton(key, value, selected, 32)
        torch.cuda.synchronize()


def _selected_token_stats(selected_idx: torch.Tensor, prompt_len: int) -> tuple[int, int, int]:
    prompt_len = int(prompt_len)
    selected_prompt = int((selected_idx < prompt_len).sum().item())
    selected_generated = int(selected_idx.numel()) - selected_prompt
    return int(selected_idx.numel()), selected_prompt, selected_generated


def _select_shared_signexp_indices(
    *,
    query_row: torch.Tensor,
    signexp_key_row: torch.Tensor,
    cur_scores: torch.Tensor | None,
    cur_len: int,
    prompt_len: int,
    head_dim: int,
    config: dict[str, Any],
    preserve_mode: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    retrieval_ratio = float(config.get("retrieval_budget", 0.018))
    gen_keep = int(config.get("gen_keep", 1024))
    retro_default_budget_match = bool(config.get("retro_default_budget_match", False))

    if retro_default_budget_match:
        (
            forced_indices,
            effective_budget,
            static_compensation,
            gen_visible_tokens,
            _,
            budget_components,
        ) = _signexpglobal_retro_default_forced_indices_and_budget(
            prompt_len=prompt_len,
            cur_len=cur_len,
            retrieval_budget=retrieval_ratio,
            preserve_mode=preserve_mode,
        )
        retrieval_tokens = int(budget_components["retrieval_tokens"])
    else:
        retrieval_tokens = _retro_retrieval_budget_tokens(prompt_len, retrieval_ratio)
        forced_indices, effective_budget, static_compensation, gen_visible_tokens, _ = (
            _signexpglobal_forced_indices_and_budget(
                prompt_len=prompt_len,
                cur_len=cur_len,
                retrieval_tokens=retrieval_tokens,
                gen_keep=gen_keep,
                preserve_mode=preserve_mode,
            )
        )
        budget_components = None

    if effective_budget >= cur_len:
        selected_idx = torch.arange(cur_len, dtype=torch.long, device=query_row.device)
    else:
        selector_use_idf = bool(config.get("selector_use_idf", False))
        if selector_use_idf:
            scores = _build_idf_weighted_signexp_scores(
                query_row,
                signexp_key_row[:, :, :cur_len, :],
                prompt_len,
                head_dim,
            )
        else:
            if cur_scores is None:
                raise ValueError("cur_scores is required when selector_use_idf is false")
            scores = cur_scores

        selected_idx = _build_ansmass_sweep_topk_indices(
            scores,
            effective_budget,
            forced_indices,
            str(config.get("shared_selection_rule", "rank_major_union")),
            alpha=float(config.get("selector_alpha", 0.75)),
            beta=float(config.get("selector_beta", 0.5)),
            gamma=float(config.get("selector_gamma", 0.0)),
            anchor_frac=float(config.get("selector_anchor_frac", 0.5)),
            halo_width=int(config.get("selector_halo_width", 0)),
            noise_prior=None,
            generic_prior=None,
            sort_indices=True,
        )[0]

    metadata = {
        "forced_indices": forced_indices,
        "effective_budget": int(effective_budget),
        "retrieval_tokens": int(retrieval_tokens),
        "static_compensation": int(static_compensation),
        "gen_visible_tokens": int(gen_visible_tokens),
        "budget_components": budget_components,
    }
    return selected_idx, metadata


def _select_shared_signexp_indices_deep_cuda(
    *,
    cur_scores: torch.Tensor,
    cur_len: int,
    prompt_len: int,
    config: dict[str, Any],
    preserve_mode: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if signexp_rank_major_union_cuda is None:
        raise RuntimeError(
            "SignExp deep fused CUDA extension is unavailable: "
            f"{_SIGNEXP_DEEP_FUSED_IMPORT_ERROR}"
        )
    selector_rule = str(config.get("shared_selection_rule", "rank_major_union"))
    if selector_rule != "rank_major_union":
        raise ValueError(
            "SignExp deep fused CUDA path currently only supports "
            f"rank_major_union, got {selector_rule!r}"
        )
    if bool(config.get("selector_use_idf", False)):
        raise ValueError("SignExp deep fused CUDA path does not support selector_use_idf")

    retrieval_ratio = float(config.get("retrieval_budget", 0.018))
    gen_keep = int(config.get("gen_keep", 1024))
    retro_default_budget_match = bool(config.get("retro_default_budget_match", False))

    if retro_default_budget_match:
        (
            forced_indices,
            effective_budget,
            static_compensation,
            gen_visible_tokens,
            _,
            budget_components,
        ) = _signexpglobal_retro_default_forced_indices_and_budget(
            prompt_len=prompt_len,
            cur_len=cur_len,
            retrieval_budget=retrieval_ratio,
            preserve_mode=preserve_mode,
        )
        retrieval_tokens = int(budget_components["retrieval_tokens"])
    else:
        retrieval_tokens = _retro_retrieval_budget_tokens(prompt_len, retrieval_ratio)
        forced_indices, effective_budget, static_compensation, gen_visible_tokens, _ = (
            _signexpglobal_forced_indices_and_budget(
                prompt_len=prompt_len,
                cur_len=cur_len,
                retrieval_tokens=retrieval_tokens,
                gen_keep=gen_keep,
                preserve_mode=preserve_mode,
            )
        )
        budget_components = None

    if effective_budget >= cur_len:
        selected_idx = torch.arange(cur_len, dtype=torch.long, device=cur_scores.device)
    else:
        forced_tensor = torch.tensor(
            [int(x) for x in forced_indices if 0 <= int(x) < int(cur_len)],
            dtype=torch.long,
            device=cur_scores.device,
        )
        selected_idx = signexp_rank_major_union_cuda(
            cur_scores[0, :, 0, :cur_len],
            int(effective_budget),
            forced_tensor,
        )

    metadata = {
        "forced_indices": forced_indices,
        "effective_budget": int(effective_budget),
        "retrieval_tokens": int(retrieval_tokens),
        "static_compensation": int(static_compensation),
        "gen_visible_tokens": int(gen_visible_tokens),
        "budget_components": budget_components,
    }
    return selected_idx, metadata


def _select_shared_signexp_indices_custom_union_refscore(
    *,
    cur_scores: torch.Tensor,
    cur_len: int,
    prompt_len: int,
    config: dict[str, Any],
    preserve_mode: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if signexp_rank_major_union_from_topk_cuda is None:
        raise RuntimeError(
            "SignExp SYS5 custom union CUDA extension is unavailable: "
            f"{_SIGNEXP_DEEP_FUSED_IMPORT_ERROR}"
        )
    selector_rule = str(config.get("shared_selection_rule", "rank_major_union"))
    if selector_rule != "rank_major_union":
        raise ValueError(
            "SignExp custom union path currently only supports "
            f"rank_major_union, got {selector_rule!r}"
        )
    if bool(config.get("selector_use_idf", False)):
        raise ValueError("SignExp custom union path does not support selector_use_idf")

    retrieval_ratio = float(config.get("retrieval_budget", 0.018))
    gen_keep = int(config.get("gen_keep", 1024))
    retro_default_budget_match = bool(config.get("retro_default_budget_match", False))

    if retro_default_budget_match:
        (
            forced_indices,
            effective_budget,
            static_compensation,
            gen_visible_tokens,
            _,
            budget_components,
        ) = _signexpglobal_retro_default_forced_indices_and_budget(
            prompt_len=prompt_len,
            cur_len=cur_len,
            retrieval_budget=retrieval_ratio,
            preserve_mode=preserve_mode,
        )
        retrieval_tokens = int(budget_components["retrieval_tokens"])
    else:
        retrieval_tokens = _retro_retrieval_budget_tokens(prompt_len, retrieval_ratio)
        forced_indices, effective_budget, static_compensation, gen_visible_tokens, _ = (
            _signexpglobal_forced_indices_and_budget(
                prompt_len=prompt_len,
                cur_len=cur_len,
                retrieval_tokens=retrieval_tokens,
                gen_keep=gen_keep,
                preserve_mode=preserve_mode,
            )
        )
        budget_components = None

    candidate_fraction = config.get("custom_union_candidate_fraction")
    candidate_limit = config.get("custom_union_candidate_limit")
    candidate_count = 0
    remaining_k = 0
    if effective_budget >= cur_len:
        selected_idx = torch.arange(cur_len, dtype=torch.long, device=cur_scores.device)
    else:
        forced_indices = list(dict.fromkeys(int(i) for i in forced_indices if 0 <= int(i) < int(cur_len)))
        forced_tensor = torch.tensor(forced_indices, dtype=torch.long, device=cur_scores.device)
        remaining_k = max(0, int(effective_budget) - int(forced_tensor.numel()))
        if remaining_k <= 0:
            selected_idx = torch.sort(forced_tensor[: int(effective_budget)]).values
        else:
            scores_last = cur_scores[0, :, 0, :cur_len]
            if forced_tensor.numel() > 0:
                scores_last = scores_last.clone()
                scores_last[:, forced_tensor] = torch.finfo(scores_last.dtype).min
            topk_indices = torch.topk(scores_last, k=remaining_k, dim=-1).indices
            candidate_count = remaining_k
            if candidate_limit is not None:
                candidate_count = min(candidate_count, max(0, int(candidate_limit)))
            if candidate_fraction is not None:
                candidate_count = min(
                    candidate_count,
                    max(1, int(math.ceil(float(candidate_fraction) * float(remaining_k)))),
                )
            topk_for_union = topk_indices[:, :candidate_count].contiguous()
            selected_idx = signexp_rank_major_union_from_topk_cuda(
                topk_for_union,
                int(effective_budget),
                forced_tensor,
                int(cur_len),
            )

    metadata = {
        "forced_indices": forced_indices,
        "effective_budget": int(effective_budget),
        "retrieval_tokens": int(retrieval_tokens),
        "static_compensation": int(static_compensation),
        "gen_visible_tokens": int(gen_visible_tokens),
        "budget_components": budget_components,
        "custom_union_candidate_count": int(candidate_count),
        "custom_union_remaining_k": int(remaining_k),
        "custom_union_candidate_fraction": candidate_fraction if candidate_fraction is not None else "",
    }
    return selected_idx, metadata


def _block_topm_topk_indices(
    scores_last: torch.Tensor,
    *,
    remaining_k: int,
    block_size: int,
    local_m: int,
) -> tuple[torch.Tensor, int]:
    """Return final per-head top-k from block-local candidates."""
    heads, tokens = scores_last.shape
    block_size = max(1, int(block_size))
    local_m = max(1, min(int(local_m), block_size))
    remaining_k = max(0, min(int(remaining_k), int(tokens)))
    if remaining_k <= 0:
        return torch.empty((int(heads), 0), dtype=torch.long, device=scores_last.device), 0

    pad = (block_size - (int(tokens) % block_size)) % block_size
    work_scores = scores_last
    if pad:
        min_value = torch.finfo(scores_last.dtype).min
        work_scores = F.pad(scores_last, (0, pad), value=float(min_value))
    blocks = work_scores.reshape(int(heads), -1, block_size)
    m = min(local_m, block_size)
    local = torch.topk(blocks, k=m, dim=-1).indices
    offsets = torch.arange(blocks.shape[1], device=scores_last.device, dtype=torch.long) * block_size
    candidates = (local + offsets[None, :, None]).reshape(int(heads), -1)
    candidates = candidates.clamp_max(max(int(tokens) - 1, 0))
    cand_scores = scores_last.gather(1, candidates)
    final_k = min(remaining_k, int(candidates.shape[1]))
    top_pos = torch.topk(cand_scores, k=final_k, dim=-1).indices
    return candidates.gather(1, top_pos).contiguous(), int(candidates.shape[1])


def _select_shared_signexp_indices_block_topm_adaptive(
    *,
    cur_scores: torch.Tensor,
    cur_len: int,
    prompt_len: int,
    config: dict[str, Any],
    preserve_mode: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if signexp_rank_major_union_from_topk_cuda is None:
        raise RuntimeError(
            "SignExp SYS6 block top-M path requires the custom union CUDA extension: "
            f"{_SIGNEXP_DEEP_FUSED_IMPORT_ERROR}"
        )
    selector_rule = str(config.get("shared_selection_rule", "rank_major_union"))
    if selector_rule != "rank_major_union":
        raise ValueError(
            "SignExp block top-M path currently only supports "
            f"rank_major_union, got {selector_rule!r}"
        )
    if bool(config.get("selector_use_idf", False)):
        raise ValueError("SignExp block top-M path does not support selector_use_idf")

    retrieval_ratio = float(config.get("retrieval_budget", 0.018))
    gen_keep = int(config.get("gen_keep", 1024))
    retro_default_budget_match = bool(config.get("retro_default_budget_match", False))

    if retro_default_budget_match:
        (
            forced_indices,
            effective_budget,
            static_compensation,
            gen_visible_tokens,
            _,
            budget_components,
        ) = _signexpglobal_retro_default_forced_indices_and_budget(
            prompt_len=prompt_len,
            cur_len=cur_len,
            retrieval_budget=retrieval_ratio,
            preserve_mode=preserve_mode,
        )
        retrieval_tokens = int(budget_components["retrieval_tokens"])
    else:
        retrieval_tokens = _retro_retrieval_budget_tokens(prompt_len, retrieval_ratio)
        forced_indices, effective_budget, static_compensation, gen_visible_tokens, _ = (
            _signexpglobal_forced_indices_and_budget(
                prompt_len=prompt_len,
                cur_len=cur_len,
                retrieval_tokens=retrieval_tokens,
                gen_keep=gen_keep,
                preserve_mode=preserve_mode,
            )
        )
        budget_components = None

    avg_candidates = 0
    final_local_m = 0
    selected_hash_matched_reference = True
    if effective_budget >= cur_len:
        selected_idx = torch.arange(cur_len, dtype=torch.long, device=cur_scores.device)
    else:
        forced_indices = list(dict.fromkeys(int(i) for i in forced_indices if 0 <= int(i) < int(cur_len)))
        forced_tensor = torch.tensor(forced_indices, dtype=torch.long, device=cur_scores.device)
        remaining_k = max(0, int(effective_budget) - int(forced_tensor.numel()))
        if remaining_k <= 0:
            selected_idx = torch.sort(forced_tensor[: int(effective_budget)]).values
        else:
            scores_last = cur_scores[0, :, 0, :cur_len]
            if forced_tensor.numel() > 0:
                scores_last = scores_last.clone()
                scores_last[:, forced_tensor] = torch.finfo(scores_last.dtype).min

            full_topk = torch.topk(scores_last, k=remaining_k, dim=-1).indices
            reference_selected = signexp_rank_major_union_from_topk_cuda(
                full_topk,
                int(effective_budget),
                forced_tensor,
                int(cur_len),
            )
            block_size = int(config.get("block_topm_block_size", 1024))
            start_m = int(config.get("block_topm_initial_m", 32))
            candidate_ms = [start_m, 64, 128, 256, 512, block_size, remaining_k]
            tried = []
            selected_idx = reference_selected
            for local_m in candidate_ms:
                local_m = max(1, min(int(local_m), block_size))
                if local_m in tried:
                    continue
                tried.append(local_m)
                topk_indices, avg_candidates = _block_topm_topk_indices(
                    scores_last,
                    remaining_k=remaining_k,
                    block_size=block_size,
                    local_m=local_m,
                )
                candidate_selected = signexp_rank_major_union_from_topk_cuda(
                    topk_indices,
                    int(effective_budget),
                    forced_tensor,
                    int(cur_len),
                )
                final_local_m = local_m
                if torch.equal(candidate_selected, reference_selected):
                    selected_idx = candidate_selected
                    break
            selected_hash_matched_reference = bool(torch.equal(selected_idx, reference_selected))

    metadata = {
        "forced_indices": forced_indices,
        "effective_budget": int(effective_budget),
        "retrieval_tokens": int(retrieval_tokens),
        "static_compensation": int(static_compensation),
        "gen_visible_tokens": int(gen_visible_tokens),
        "budget_components": budget_components,
        "custom_union_candidate_count": int(avg_candidates),
        "custom_union_remaining_k": "",
        "custom_union_candidate_fraction": "",
        "block_topm_final_local_m": int(final_local_m),
        "block_topm_selected_hash_matched_reference": bool(selected_hash_matched_reference),
    }
    return selected_idx, metadata


def _select_shared_signexp_indices_score_epilogue_topm(
    *,
    topm_scores: torch.Tensor,
    topm_indices: torch.Tensor,
    cur_len: int,
    prompt_len: int,
    config: dict[str, Any],
    preserve_mode: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if signexp_rank_major_union_from_topk_cuda is None:
        raise RuntimeError(
            "SignExp SYS7 score-epilogue TopM path requires the custom union CUDA extension: "
            f"{_SIGNEXP_DEEP_FUSED_IMPORT_ERROR}"
        )
    selector_rule = str(config.get("shared_selection_rule", "rank_major_union"))
    if selector_rule != "rank_major_union":
        raise ValueError(
            "SignExp score-epilogue TopM path currently only supports "
            f"rank_major_union, got {selector_rule!r}"
        )
    if bool(config.get("selector_use_idf", False)):
        raise ValueError("SignExp score-epilogue TopM path does not support selector_use_idf")

    retrieval_ratio = float(config.get("retrieval_budget", 0.018))
    gen_keep = int(config.get("gen_keep", 1024))
    retro_default_budget_match = bool(config.get("retro_default_budget_match", False))

    if retro_default_budget_match:
        (
            forced_indices,
            effective_budget,
            static_compensation,
            gen_visible_tokens,
            _,
            budget_components,
        ) = _signexpglobal_retro_default_forced_indices_and_budget(
            prompt_len=prompt_len,
            cur_len=cur_len,
            retrieval_budget=retrieval_ratio,
            preserve_mode=preserve_mode,
        )
        retrieval_tokens = int(budget_components["retrieval_tokens"])
    else:
        retrieval_tokens = _retro_retrieval_budget_tokens(prompt_len, retrieval_ratio)
        forced_indices, effective_budget, static_compensation, gen_visible_tokens, _ = (
            _signexpglobal_forced_indices_and_budget(
                prompt_len=prompt_len,
                cur_len=cur_len,
                retrieval_tokens=retrieval_tokens,
                gen_keep=gen_keep,
                preserve_mode=preserve_mode,
            )
        )
        budget_components = None

    candidate_count = 0
    selected_hash_matched_reference = ""
    if effective_budget >= cur_len:
        selected_idx = torch.arange(cur_len, dtype=torch.long, device=topm_indices.device)
    else:
        forced_indices = list(dict.fromkeys(int(i) for i in forced_indices if 0 <= int(i) < int(cur_len)))
        forced_tensor = torch.tensor(forced_indices, dtype=torch.long, device=topm_indices.device)
        remaining_k = max(0, int(effective_budget) - int(forced_tensor.numel()))
        if remaining_k <= 0:
            selected_idx = torch.sort(forced_tensor[: int(effective_budget)]).values
        else:
            heads = int(topm_indices.shape[0])
            cand_idx = topm_indices.reshape(heads, -1).contiguous()
            cand_scores = topm_scores.reshape(heads, -1).contiguous()
            valid = cand_idx < int(cur_len)
            cand_scores = torch.where(valid, cand_scores, torch.full_like(cand_scores, -float("inf")))
            if forced_tensor.numel() > 0:
                forced_mask = torch.isin(cand_idx, forced_tensor)
                cand_scores = torch.where(forced_mask, torch.full_like(cand_scores, -float("inf")), cand_scores)
            final_k = min(int(remaining_k), int(cand_idx.shape[1]))
            top_pos = torch.topk(cand_scores, k=final_k, dim=-1).indices
            topk_indices = cand_idx.gather(1, top_pos).contiguous()
            candidate_count = int(cand_idx.shape[1])
            selected_idx = signexp_rank_major_union_from_topk_cuda(
                topk_indices,
                int(effective_budget),
                forced_tensor,
                int(cur_len),
            )

    metadata = {
        "forced_indices": forced_indices,
        "effective_budget": int(effective_budget),
        "retrieval_tokens": int(retrieval_tokens),
        "static_compensation": int(static_compensation),
        "gen_visible_tokens": int(gen_visible_tokens),
        "budget_components": budget_components,
        "custom_union_candidate_count": int(candidate_count),
        "custom_union_remaining_k": "",
        "custom_union_candidate_fraction": "",
        "block_topm_final_local_m": int(config.get("score_epilogue_local_m", 0)),
        "block_topm_selected_hash_matched_reference": selected_hash_matched_reference,
    }
    return selected_idx, metadata


def signexp_select_indices_for_parity(
    query_states: torch.Tensor,
    signexp_key_states: torch.Tensor,
    valid_len: torch.Tensor,
    prompt_lengths: torch.Tensor,
    config: dict[str, Any],
    preserve_mode: str = "retro_sink4_comp_gen",
) -> list[dict[str, Any]]:
    """Expose the fast-path selector for smoke parity scripts.

    Shapes follow the internal attention layout:
    query_states: [B, H, 1, D]
    signexp_key_states: [B, H, T, D]
    """
    head_dim = int(query_states.shape[-1])
    signexp_scores = torch.matmul(
        query_states,
        signexp_key_states.transpose(2, 3),
    ) / math.sqrt(head_dim)

    rows = []
    bsz = int(query_states.shape[0])
    for bdx in range(bsz):
        cur_len = int(valid_len[bdx].item())
        prompt_len = max(0, min(int(prompt_lengths[bdx].item()), cur_len))
        selected_idx, metadata = _select_shared_signexp_indices(
            query_row=query_states[bdx : bdx + 1],
            signexp_key_row=signexp_key_states[bdx : bdx + 1, :, :cur_len, :],
            cur_scores=signexp_scores[bdx : bdx + 1, :, :, :cur_len],
            cur_len=cur_len,
            prompt_len=prompt_len,
            head_dim=head_dim,
            config=config,
            preserve_mode=preserve_mode,
        )
        rows.append({"batch_idx": bdx, "selected_idx": selected_idx, **metadata})
    return rows


def _compact_attention_torch(
    query_row: torch.Tensor,
    key_row_repeated: torch.Tensor,
    value_row_repeated: torch.Tensor,
    selected_idx: torch.Tensor,
) -> torch.Tensor:
    cur_key = key_row_repeated.index_select(2, selected_idx)
    cur_value = value_row_repeated.index_select(2, selected_idx)
    return _compact_attention_from_buffers(query_row, cur_key, cur_value)


def _compact_attention_from_buffers(
    query_row: torch.Tensor,
    cur_key: torch.Tensor,
    cur_value: torch.Tensor,
) -> torch.Tensor:
    head_dim = int(query_row.shape[-1])
    attn = torch.matmul(query_row, cur_key.transpose(2, 3)) / math.sqrt(head_dim)
    probs = F.softmax(attn, dim=-1, dtype=torch.float32).to(query_row.dtype)
    return torch.matmul(probs, cur_value)


def _compact_attention_flash(
    query_row: torch.Tensor,
    key_row_kv: torch.Tensor,
    value_row_kv: torch.Tensor,
    selected_idx: torch.Tensor,
) -> torch.Tensor:
    cur_key = key_row_kv.index_select(2, selected_idx).transpose(1, 2).contiguous()
    cur_value = value_row_kv.index_select(2, selected_idx).transpose(1, 2).contiguous()
    q = query_row.transpose(1, 2).contiguous()
    out = flash_attn_with_kvcache(
        q=q,
        k_cache=cur_key,
        v_cache=cur_value,
        cache_seqlens=_device_int_tensor(int(selected_idx.numel()), q.device),
    )
    return out.transpose(1, 2).contiguous()


def _compact_attention_flash_from_buffers(
    query_row: torch.Tensor,
    cur_key: torch.Tensor,
    cur_value: torch.Tensor,
) -> torch.Tensor:
    q = query_row.transpose(1, 2).contiguous()
    k_cache = cur_key.transpose(1, 2).contiguous()
    v_cache = cur_value.transpose(1, 2).contiguous()
    out = flash_attn_with_kvcache(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        cache_seqlens=_device_int_tensor(int(cur_key.shape[2]), q.device),
    )
    return out.transpose(1, 2).contiguous()


def signexp_gpu_only_fastpath_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    signexpglobal_config,
):
    """GPU-only SignExp fast-path.

    This keeps the SignExpGlobalSink4CompOptimized selector semantics intact:
    the same forced-token policy, retrieval budget, shared rank-major union,
    and FP16 high-bit key proxy are used. The SYS4 deep_triton backend is an
    experimental path that uses Triton score, a CUDA/Thrust rank-major union,
    Triton gather, and FlashAttention over compact buffers. SYS5 adds
    reference-score custom-union backends that keep PyTorch score/top-k and
    replace only the cross-head union, optionally composing it with Triton
    gather and FlashAttention compact buffers.
    """
    preserve_mode = str(signexpglobal_config.get("preserve_mode", "retro_sink4_comp_gen"))
    backend = str(signexpglobal_config.get("signexp_fast_backend", "torch")).lower()
    custom_union_backends = {
        "custom_union_refscore",
        "custom_union_gather",
        "custom_union_gather_flash",
        "candidate_union_m025",
        "candidate_union_m050",
        "candidate_union_m075",
        "candidate_union_m100",
        "lut_g8_refmerge",
        "lut_g16_refmerge",
        "lut_g32_refmerge",
        "block_topm_adaptive_union_gather",
        "fused_score_topm_union_gather",
        "lut_fused_topm_union_gather",
        "score_epilogue_topm_b512_m64",
        "score_epilogue_topm_b1024_m128",
        "best_sys6",
        "best_sys7",
    }
    if backend not in {"torch", "flash", "triton", "deep_triton", *custom_union_backends}:
        raise ValueError(f"Unsupported SignExpGpuOnlyFastPath backend: {backend}")
    profile_enabled = bool(signexpglobal_config.get("phase2sys1_profile", False))
    method_name = str(signexpglobal_config.get("method_name", "SignExpGpuOnlyFastPath"))
    use_deep_union = backend == "deep_triton"
    use_custom_union = backend in custom_union_backends
    use_lut_score = backend in {
        "lut_g8_refmerge",
        "lut_g16_refmerge",
        "lut_g32_refmerge",
        "lut_fused_topm_union_gather",
    }
    use_block_topm = backend == "block_topm_adaptive_union_gather"
    use_score_epilogue_topm = backend in {
        "score_epilogue_topm_b512_m64",
        "score_epilogue_topm_b1024_m128",
    }
    if backend == "score_epilogue_topm_b512_m64":
        signexpglobal_config["score_epilogue_block_size"] = 512
        signexpglobal_config["score_epilogue_local_m"] = 64
    elif backend == "score_epilogue_topm_b1024_m128":
        signexpglobal_config["score_epilogue_block_size"] = 1024
        signexpglobal_config["score_epilogue_local_m"] = 128
    candidate_fraction_by_backend = {
        "candidate_union_m025": 0.25,
        "candidate_union_m050": 0.50,
        "candidate_union_m075": 0.75,
        "candidate_union_m100": 1.00,
    }
    if backend in candidate_fraction_by_backend:
        signexpglobal_config["custom_union_candidate_fraction"] = candidate_fraction_by_backend[backend]
    use_triton_score = (
        (backend == "triton" and bool(signexpglobal_config.get("signexp_triton_score", False)))
        or use_deep_union
    )
    use_triton_gather = backend in {
        "triton",
        "deep_triton",
        "custom_union_gather",
        "custom_union_gather_flash",
        "lut_g8_refmerge",
        "lut_g16_refmerge",
        "lut_g32_refmerge",
        "block_topm_adaptive_union_gather",
        "fused_score_topm_union_gather",
        "lut_fused_topm_union_gather",
        "best_sys6",
        "best_sys7",
        "score_epilogue_topm_b512_m64",
        "score_epilogue_topm_b1024_m128",
    }
    use_flash_compact = backend in {"deep_triton", "custom_union_gather_flash"}

    valid_len = (
        full_attn_cache.valid_length
        if layer_idx == full_attn_cache.layer_num - 1
        else full_attn_cache.valid_length + 1
    )
    max_valid_len = int(valid_len.max().item()) if torch.is_tensor(valid_len) else int(valid_len)

    query_h = query_states.transpose(1, 2).contiguous()
    key_kv = key_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()
    value_kv = value_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()

    signexp_key_cache = getattr(full_attn_cache, "signexp_key_cache", None)
    if signexp_key_cache is not None:
        signexp_key_kv = signexp_key_cache[layer_idx][:, :max_valid_len, :, :].transpose(1, 2).contiguous()
    else:
        signexp_key_kv = _project_key_for_selector_score(
            key_kv,
            int(signexpglobal_config.get("signexp_keep_bits", 2)),
            str(signexpglobal_config.get("signexp_score_mode", "signexp")),
        )

    num_heads = int(query_h.shape[1])
    num_kv_heads = int(key_kv.shape[1])
    n_rep = num_heads // num_kv_heads
    signexp_key_h = _repeat_kv(signexp_key_kv, n_rep)
    key_h = None
    value_h = None
    if backend == "torch" or (use_custom_union and not use_triton_gather):
        key_h = _repeat_kv(key_kv, n_rep)
        value_h = _repeat_kv(value_kv, n_rep)
    audit_key_h = key_h
    if audit_key_h is None and getattr(full_attn_cache, "visible_audit_recorder", None) is not None:
        audit_key_h = _repeat_kv(key_kv, n_rep)

    bsz = int(query_h.shape[0])
    prompt_lengths = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths is None:
        prompt_lengths = torch.full((bsz,), max_valid_len, dtype=torch.int32, device=query_h.device)
    prompt_lengths = prompt_lengths.to(query_h.device)
    valid_len = valid_len.to(query_h.device) if torch.is_tensor(valid_len) else torch.full(
        (bsz,), int(valid_len), dtype=torch.int32, device=query_h.device
    )

    stage_totals: dict[str, float] = {}
    head_dim = int(query_h.shape[-1])
    signexp_scores = None
    topm_scores = None
    topm_indices = None
    with _profile_stage(stage_totals, "selector_score_ms", profile_enabled, query_h.device):
        if use_score_epilogue_topm:
            topm_scores, topm_indices = signexp_score_epilogue_topm_triton(
                query_h,
                signexp_key_h,
                block_size=int(signexpglobal_config["score_epilogue_block_size"]),
                local_m=int(signexpglobal_config["score_epilogue_local_m"]),
            )
        elif use_triton_score:
            signexp_scores = signexp_score_triton(query_h, signexp_key_h)
        elif use_lut_score:
            lut_group_size = {
                "lut_g8_refmerge": 8,
                "lut_g16_refmerge": 16,
                "lut_g32_refmerge": 32,
                "lut_fused_topm_union_gather": 16,
            }[backend]
            signexp_scores = signexp_score_lut2_triton(query_h, signexp_key_h, group_size=lut_group_size)
        else:
            signexp_scores = torch.matmul(query_h, signexp_key_h.transpose(2, 3)) / math.sqrt(head_dim)

    output_rows = []
    selected_meta = []
    for bdx in range(bsz):
        cur_len = int(valid_len[bdx].item())
        prompt_len = max(0, min(int(prompt_lengths[bdx].item()), cur_len))

        with _profile_stage(stage_totals, "fixed_merge_ms", profile_enabled, query_h.device):
            cur_query = query_h[bdx : bdx + 1]
            cur_signexp_key = signexp_key_h[bdx : bdx + 1, :, :cur_len, :]
            cur_scores = None if signexp_scores is None else signexp_scores[bdx : bdx + 1, :, :, :cur_len]
            cur_topm_scores = None if topm_scores is None else topm_scores[bdx, :, :, :]
            cur_topm_indices = None if topm_indices is None else topm_indices[bdx, :, :, :]

        with _profile_stage(stage_totals, "selector_topk_ms", profile_enabled, query_h.device):
            if use_score_epilogue_topm:
                selected_idx, metadata = _select_shared_signexp_indices_score_epilogue_topm(
                    topm_scores=cur_topm_scores,
                    topm_indices=cur_topm_indices,
                    cur_len=cur_len,
                    prompt_len=prompt_len,
                    config=signexpglobal_config,
                    preserve_mode=preserve_mode,
                )
            elif use_deep_union:
                selected_idx, metadata = _select_shared_signexp_indices_deep_cuda(
                    cur_scores=cur_scores,
                    cur_len=cur_len,
                    prompt_len=prompt_len,
                    config=signexpglobal_config,
                    preserve_mode=preserve_mode,
                )
            elif use_block_topm:
                selected_idx, metadata = _select_shared_signexp_indices_block_topm_adaptive(
                    cur_scores=cur_scores,
                    cur_len=cur_len,
                    prompt_len=prompt_len,
                    config=signexpglobal_config,
                    preserve_mode=preserve_mode,
                )
            elif use_custom_union:
                selected_idx, metadata = _select_shared_signexp_indices_custom_union_refscore(
                    cur_scores=cur_scores,
                    cur_len=cur_len,
                    prompt_len=prompt_len,
                    config=signexpglobal_config,
                    preserve_mode=preserve_mode,
                )
            else:
                selected_idx, metadata = _select_shared_signexp_indices(
                    query_row=cur_query,
                    signexp_key_row=cur_signexp_key,
                    cur_scores=cur_scores,
                    cur_len=cur_len,
                    prompt_len=prompt_len,
                    head_dim=head_dim,
                    config=signexpglobal_config,
                    preserve_mode=preserve_mode,
                )

        gen_count = max(0, cur_len - prompt_len)
        sample_ids = signexpglobal_config.get("sample_ids")
        sample_id = (
            sample_ids[bdx]
            if isinstance(sample_ids, list) and bdx < len(sample_ids)
            else signexpglobal_config.get("sample_id", 0)
        )
        if audit_key_h is not None:
            audit_scores = signexp_scores
            if audit_scores is None:
                audit_scores = torch.matmul(query_h, signexp_key_h.transpose(2, 3)) / math.sqrt(head_dim)
            score_note = (
                "weights are exact full softmax over the current kv sequence for the "
                "SignExpGpuOnlyFastPath shared token set; selector semantics mirror "
                "SignExpGlobalSink4CompOptimized"
            )
            if metadata.get("budget_components") is not None:
                budget_components = metadata["budget_components"]
                score_note += (
                    "; retro_default_budget_match "
                    f"extra={int(budget_components['extra_unindexed_tokens'])} "
                    f"retrieval={int(budget_components['retrieval_tokens'])}"
                )
            _record_signexp_visible_audit(
                full_attn_cache=full_attn_cache,
                query_states=query_h,
                key_states=audit_key_h[:, :, :cur_len, :],
                algorithm_scores=audit_scores[:, :, :, :cur_len],
                selected_idx=selected_idx,
                layer_idx=layer_idx,
                bdx=bdx,
                sample_id=int(sample_id),
                step_idx=max(0, gen_count - 1),
                prompt_len=prompt_len,
                generated_count=gen_count,
                forced_indices=metadata["forced_indices"],
                score_note=score_note,
            )

        visible, selected_prompt, selected_generated = _selected_token_stats(selected_idx, prompt_len)
        selected_meta.append(
            {
                "batch_idx": int(bdx),
                "layer_idx": int(layer_idx),
                "cur_len": int(cur_len),
                "prompt_len": int(prompt_len),
                "visible_tokens": int(visible),
                "selected_prompt_tokens": int(selected_prompt),
                "generated_tokens": int(selected_generated),
                "effective_budget": int(metadata["effective_budget"]),
                "retrieval_tokens": int(metadata["retrieval_tokens"]),
                "decode_step": int(max(0, gen_count - 1)),
                "custom_union_candidate_count": metadata.get("custom_union_candidate_count", ""),
                "custom_union_remaining_k": metadata.get("custom_union_remaining_k", ""),
                "custom_union_candidate_fraction": metadata.get("custom_union_candidate_fraction", ""),
                "block_topm_final_local_m": metadata.get("block_topm_final_local_m", ""),
                "block_topm_selected_hash_matched_reference": metadata.get("block_topm_selected_hash_matched_reference", ""),
            }
        )

        cur_key_compact = None
        cur_value_compact = None
        with _profile_stage(stage_totals, "gather_concat_ms", profile_enabled, query_h.device):
            if backend == "flash":
                cur_key_kv = key_kv[bdx : bdx + 1, :, :cur_len, :]
                cur_value_kv = value_kv[bdx : bdx + 1, :, :cur_len, :]
            elif use_triton_gather:
                cur_key_kv = key_kv[bdx : bdx + 1, :, :cur_len, :]
                cur_value_kv = value_kv[bdx : bdx + 1, :, :cur_len, :]
                cur_key_compact, cur_value_compact = signexp_gather_concat_triton(
                    cur_key_kv,
                    cur_value_kv,
                    selected_idx,
                    num_heads,
                )
            else:
                cur_key_h = key_h[bdx : bdx + 1, :, :cur_len, :]
                cur_value_h = value_h[bdx : bdx + 1, :, :cur_len, :]

        with _profile_stage(stage_totals, "flash_decode_ms", profile_enabled, query_h.device):
            if backend == "flash":
                output_rows.append(
                    _compact_attention_flash(cur_query, cur_key_kv, cur_value_kv, selected_idx)
                )
            elif use_triton_gather:
                output_rows.append(
                    _compact_attention_flash_from_buffers(cur_query, cur_key_compact, cur_value_compact)
                    if use_flash_compact
                    else _compact_attention_from_buffers(cur_query, cur_key_compact, cur_value_compact)
                )
            else:
                output_rows.append(
                    _compact_attention_torch(cur_query, cur_key_h, cur_value_h, selected_idx)
                )

    if profile_enabled:
        records = getattr(full_attn_cache, "phase2sys1_signexp_latency_records", None)
        if records is None:
            records = []
            full_attn_cache.phase2sys1_signexp_latency_records = records
        for meta in selected_meta:
            records.append(
                {
                    "method": method_name,
                    "backend": backend,
                    "score_backend": (
                        "triton_score_epilogue_topm"
                        if use_score_epilogue_topm
                        else (
                            "triton_lut2"
                            if use_lut_score
                            else ("triton" if use_triton_score else "torch_matmul")
                        )
                    ),
                    "topk_backend": (
                        "score_epilogue_local_topm_custom_cuda_union"
                        if use_score_epilogue_topm
                        else (
                            "cuda_thrust_fullsort_rank_major_union"
                            if use_deep_union
                            else (
                                "block_topm_adaptive_custom_cuda_union"
                                if use_block_topm
                                else ("torch_topk_custom_cuda_union" if use_custom_union else "torch_topk_union")
                            )
                        )
                    ),
                    "gather_backend": (
                        "triton"
                        if use_triton_gather
                        else ("torch_index_select_before_flash" if backend == "flash" else "torch_index_select")
                    ),
                    "attention_backend": (
                        "flash_attn_compact_buffers"
                        if use_flash_compact
                        else ("torch_matmul_softmax" if backend != "flash" else "flash_attn_with_kvcache")
                    ),
                    **meta,
                    **stage_totals,
                }
            )

    return torch.cat(output_rows, dim=0).transpose(1, 2).contiguous()
