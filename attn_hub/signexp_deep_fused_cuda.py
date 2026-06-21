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
        name="signexp_deep_fused_ext_sys5_sm80",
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
