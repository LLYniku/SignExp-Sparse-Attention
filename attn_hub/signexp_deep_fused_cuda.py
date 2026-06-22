from __future__ import annotations

import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


_EXT = None


def _load_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    this_dir = Path(__file__).resolve().parent
    verbose = bool(int(os.environ.get("SIGNEXP_DEEP_FUSED_VERBOSE", "0")))
    os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("SIGNEXP_DEEP_FUSED_ARCH_LIST", "8.0")
    _EXT = load(
        name="signexp_deep_fused_ext_sys7_sm80",
        sources=[str(this_dir / "signexp_deep_fused_ext.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=verbose,
    )
    return _EXT


def signexp_rank_major_union_cuda(
    scores: torch.Tensor,
    token_budget: int,
    forced_indices: torch.Tensor,
) -> torch.Tensor:
    """GPU rank-major union for SignExp shared selection.

    `scores` is `[H, T]` for one batch/layer/decode step. The returned indices
    are sorted ascending, matching the compact attention order used by the
    reference implementation.
    """
    if not scores.is_cuda:
        raise RuntimeError("signexp_rank_major_union_cuda requires CUDA scores")
    if scores.ndim != 2:
        raise ValueError("scores must have shape [num_heads, seq_len]")
    if forced_indices.ndim != 1:
        raise ValueError("forced_indices must be 1-D")
    forced_indices = forced_indices.to(device=scores.device, dtype=torch.long).contiguous()
    return _load_ext().rank_major_union(scores.contiguous(), int(token_budget), forced_indices)


def signexp_rank_major_union_from_topk_cuda(
    topk_indices: torch.Tensor,
    token_budget: int,
    forced_indices: torch.Tensor,
    seq_len: int,
) -> torch.Tensor:
    """GPU rank-major union over already-computed per-head top-k indices.

    This SYS5 helper intentionally keeps score calculation and per-head top-k
    in the reference PyTorch path. It only replaces the cross-head deterministic
    rank-major union step over `[num_heads, candidates_per_head]` token ids.
    """
    if not topk_indices.is_cuda:
        raise RuntimeError("signexp_rank_major_union_from_topk_cuda requires CUDA topk_indices")
    if topk_indices.ndim != 2:
        raise ValueError("topk_indices must have shape [num_heads, candidates_per_head]")
    if forced_indices.ndim != 1:
        raise ValueError("forced_indices must be 1-D")
    forced_indices = forced_indices.to(device=topk_indices.device, dtype=torch.long).contiguous()
    return _load_ext().rank_major_union_from_topk(
        topk_indices.contiguous(),
        int(token_budget),
        forced_indices,
        int(seq_len),
    )


def signexp_union_gather_direct_compact_cuda(
    topk_indices: torch.Tensor,
    token_budget: int,
    forced_indices: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    num_heads: int,
    seq_len: int,
    *,
    sort_output: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prototype rank-major union plus K/V compact in one CUDA launch.

    The returned selected indices are emitted for parity/debugging. The sorted
    variant matches the reference compact attention order; the unsorted variant
    keeps rank-major encounter order and is only a diagnostic prototype.
    """
    if not topk_indices.is_cuda:
        raise RuntimeError("signexp_union_gather_direct_compact_cuda requires CUDA topk_indices")
    if not (key.is_cuda and value.is_cuda):
        raise RuntimeError("signexp_union_gather_direct_compact_cuda requires CUDA key/value")
    if topk_indices.ndim != 2:
        raise ValueError("topk_indices must have shape [num_heads, candidates_per_head]")
    if forced_indices.ndim != 1:
        raise ValueError("forced_indices must be 1-D")
    if key.ndim != 4 or value.ndim != 4:
        raise ValueError("key/value must have shape [1, kv_heads, seq_len, head_dim]")
    forced_indices = forced_indices.to(device=topk_indices.device, dtype=torch.long).contiguous()
    selected, out_key, out_value = _load_ext().rank_major_union_gather_direct_compact(
        topk_indices.contiguous(),
        int(token_budget),
        forced_indices,
        key.contiguous(),
        value.contiguous(),
        int(num_heads),
        int(seq_len),
        bool(sort_output),
    )
    return selected, out_key, out_value


def signexp_direct_indexed_attention_cuda(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    selected_indices: torch.Tensor,
    num_heads: int,
    seq_len: int,
) -> torch.Tensor:
    """Naive direct indexed attention prototype over selected token ids."""
    if not (query.is_cuda and key.is_cuda and value.is_cuda and selected_indices.is_cuda):
        raise RuntimeError("signexp_direct_indexed_attention_cuda requires CUDA tensors")
    selected_indices = selected_indices.to(device=query.device, dtype=torch.long).contiguous()
    return _load_ext().direct_indexed_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        selected_indices,
        int(num_heads),
        int(seq_len),
    )
