import math
import json
import os

import torch
import torch.nn.functional as F

from .full_attn import full_decode_attn


RETRO_STATIC_START = 4
RETRO_STATIC_END = 64
RETRO_STATIC_TOTAL = RETRO_STATIC_START + RETRO_STATIC_END
RETRO_UPDATE_SEGMENT = 1024
RETRO_AVG_CLUSTER_SIZE = 16


def _truncate_fp16_keep_topn(x: torch.Tensor, keep_bits: int) -> torch.Tensor:
    if keep_bits < 1 or keep_bits > 6:
        raise ValueError(f"signexp keep_bits must be in [1, 6], got {keep_bits}")
    x16 = x.to(torch.float16)
    bits = x16.view(torch.int16).to(torch.int32) & 0xFFFF
    mask = ((1 << keep_bits) - 1) << (16 - keep_bits)
    masked = bits & mask
    return masked.to(torch.int16).view(torch.float16).to(x.dtype)


def _project_key_for_selector_score(x: torch.Tensor, keep_bits: int, mode: str) -> torch.Tensor:
    mode = str(mode or "signexp").lower()
    if mode == "signexp":
        return _truncate_fp16_keep_topn(x, keep_bits)
    x16 = x.to(torch.float16)
    bits = x16.view(torch.int16).to(torch.int32) & 0xFFFF
    sign = torch.where((bits & 0x8000) != 0, -1.0, 1.0).to(dtype=x.dtype, device=x.device)
    if mode == "sign_only":
        return sign
    exponent = ((bits >> 10) & 0x1F).to(dtype=x.dtype) / 31.0
    mantissa = (bits & 0x03FF).to(dtype=x.dtype) / 1023.0
    if mode == "exponent_only":
        return sign * exponent
    if mode == "mantissa_only_unsigned":
        return mantissa
    if mode == "sign_mantissa":
        return sign * mantissa
    raise ValueError(f"Unsupported C21 selector score mode: {mode}")


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    bsz, kv_heads, seq_len, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        bsz, kv_heads, n_rep, seq_len, head_dim
    )
    return hidden_states.reshape(bsz, kv_heads * n_rep, seq_len, head_dim)


def _retro_retrieval_budget_tokens(prompt_len: int, retrieval_budget: float) -> int:
    clustered_prompt = max(int(prompt_len) - 68, 0)
    if clustered_prompt <= 0:
        return 0
    n_centroids = clustered_prompt / 16.0
    nprobe = max(round(n_centroids * float(retrieval_budget)), 1)
    return int(nprobe * 16)


def _retro_update_retrieval_budget_tokens(retrieval_budget: float) -> int:
    update_centroids = max(round(RETRO_UPDATE_SEGMENT / RETRO_AVG_CLUSTER_SIZE) // 8 * 8, 8)
    update_nprobe = max(round(update_centroids * float(retrieval_budget)), 1)
    return int(update_nprobe * RETRO_AVG_CLUSTER_SIZE)


def _retro_default_budget_components(
    prompt_len: int,
    cur_len: int,
    retrieval_budget: float,
) -> dict[str, int | bool]:
    """Approximate RetroInfer default/offload visible-token schedule.

    This mirrors the default precision-eval policy (gpu_only=False,
    force_sparse_short_input=False): short prompts run dense until the steady
    zone reaches sink4 + 1024 update tokens + tail64, then each 1024-token
    update segment is clustered as a new block.
    """
    prompt_len = max(0, min(int(prompt_len), int(cur_len)))
    cur_len = max(0, int(cur_len))
    gen_count = max(0, cur_len - prompt_len)
    threshold = RETRO_STATIC_TOTAL + RETRO_UPDATE_SEGMENT

    if prompt_len < threshold and cur_len <= threshold:
        return {
            "is_full_fallback": True,
            "target_visible_count": cur_len,
            "retrieval_tokens": 0,
            "extra_unindexed_tokens": 0,
            "static_tokens": cur_len,
            "update_segments": 0,
        }

    update_retrieval_tokens = _retro_update_retrieval_budget_tokens(retrieval_budget)
    if prompt_len >= threshold:
        completed_update_segments = (max(gen_count, 1) - 1) // RETRO_UPDATE_SEGMENT
        extra_unindexed_tokens = ((max(gen_count, 1) - 1) % RETRO_UPDATE_SEGMENT) + 1
        retrieval_tokens = _retro_retrieval_budget_tokens(prompt_len, retrieval_budget)
        retrieval_tokens += int(completed_update_segments) * update_retrieval_tokens
        update_segments = int(completed_update_segments)
    else:
        # First sparse step happens after the first 1024 middle tokens are
        # clustered; the current token starts the next unindexed window.
        completed_update_segments = 1 + max(0, (cur_len - (threshold + 1)) // RETRO_UPDATE_SEGMENT)
        extra_unindexed_tokens = ((cur_len - (threshold + 1)) % RETRO_UPDATE_SEGMENT) + 1
        retrieval_tokens = int(completed_update_segments) * update_retrieval_tokens
        update_segments = int(completed_update_segments)

    static_tokens = min(cur_len, RETRO_STATIC_TOTAL + int(extra_unindexed_tokens))
    target_visible_count = min(cur_len, int(static_tokens) + int(retrieval_tokens))
    return {
        "is_full_fallback": False,
        "target_visible_count": int(target_visible_count),
        "retrieval_tokens": int(retrieval_tokens),
        "extra_unindexed_tokens": int(extra_unindexed_tokens),
        "static_tokens": int(static_tokens),
        "update_segments": int(update_segments),
    }


def _retro_steady_prompt_static_count(prompt_len: int) -> int:
    return len(_retro_steady_prompt_static_indices(prompt_len))


def _retro_steady_prompt_static_indices(prompt_len: int) -> list[int]:
    prompt_len = max(0, int(prompt_len))
    sink4_ids = list(range(min(4, prompt_len)))
    tail64_start = max(4, prompt_len - 64)
    tail64_ids = list(range(tail64_start, prompt_len))
    return list(dict.fromkeys(sink4_ids + tail64_ids))


def _retro_sink4_prompt_static_indices(prompt_len: int) -> list[int]:
    prompt_len = max(0, int(prompt_len))
    return list(range(min(4, prompt_len)))


def _signexpglobal_forced_indices_and_budget(
    *,
    prompt_len: int,
    cur_len: int,
    retrieval_tokens: int,
    gen_keep: int,
    preserve_mode: str,
    retro_default_budget_match: bool = False,
) -> tuple[list[int], int, int, int, int]:
    """
    Build the token set policy shared by native optimized SignExpGlobal variants.

    Returned tuple:
    - forced_indices: tokens that must be visible before SignExp ranking.
    - effective_budget: final visible-token count after SignExp selection.
    - static_compensation: Retro steady prompt static count, normally sink4+end64.
    - gen_visible_tokens: generated tokens forced visible.
    - prompt_forced_tokens: prompt tokens forced visible before SignExp ranking.
    """
    prompt_len = max(0, min(int(prompt_len), int(cur_len)))
    gen_count = max(0, int(cur_len) - prompt_len)
    keep_gen = min(int(gen_keep), gen_count)
    gen_ids = list(range(int(cur_len) - keep_gen, int(cur_len))) if keep_gen > 0 else []
    static_compensation = _retro_steady_prompt_static_count(prompt_len)

    if retro_default_budget_match:
        raise ValueError(
            "retro_default_budget_match must use "
            "_signexpglobal_retro_default_forced_indices_and_budget"
        )

    if preserve_mode == "retro_no_static_gen":
        prompt_forced = []
        effective_budget = int(retrieval_tokens) + static_compensation + len(gen_ids)
    elif preserve_mode == "retro_steady_gen":
        prompt_forced = _retro_steady_prompt_static_indices(prompt_len)
        effective_budget = int(retrieval_tokens) + len(prompt_forced) + len(gen_ids)
    elif preserve_mode == "retro_sink4_comp_gen":
        prompt_forced = _retro_sink4_prompt_static_indices(prompt_len)
        effective_budget = int(retrieval_tokens) + static_compensation + len(gen_ids)
    else:
        raise ValueError(f"Unsupported SignExpGlobal preserve_mode: {preserve_mode}")

    forced_indices = list(dict.fromkeys(prompt_forced + gen_ids))
    effective_budget = min(int(cur_len), int(effective_budget))
    return forced_indices, effective_budget, static_compensation, len(gen_ids), len(prompt_forced)


def _tail_and_extra_indices(cur_len: int, extra_unindexed_tokens: int) -> tuple[list[int], list[int]]:
    cur_len = max(0, int(cur_len))
    extra = max(0, min(int(extra_unindexed_tokens), max(cur_len - RETRO_STATIC_START, 0)))
    extra_start = max(RETRO_STATIC_START, cur_len - extra)
    extra_ids = list(range(extra_start, cur_len)) if extra > 0 else []
    tail_end = extra_start
    tail_start = max(RETRO_STATIC_START, tail_end - RETRO_STATIC_END)
    tail_ids = list(range(tail_start, tail_end)) if tail_end > tail_start else []
    return tail_ids, extra_ids


def _signexpglobal_retro_default_forced_indices_and_budget(
    *,
    prompt_len: int,
    cur_len: int,
    retrieval_budget: float,
    preserve_mode: str,
) -> tuple[list[int], int, int, int, int, dict[str, int | bool]]:
    components = _retro_default_budget_components(
        prompt_len=prompt_len,
        cur_len=cur_len,
        retrieval_budget=retrieval_budget,
    )
    if bool(components["is_full_fallback"]):
        forced_indices = list(range(int(cur_len)))
        return (
            forced_indices,
            int(cur_len),
            int(cur_len),
            0,
            int(cur_len),
            components,
        )

    sink_ids = list(range(min(RETRO_STATIC_START, int(cur_len))))
    tail64_ids, extra_ids = _tail_and_extra_indices(
        cur_len=int(cur_len),
        extra_unindexed_tokens=int(components["extra_unindexed_tokens"]),
    )
    target_visible_count = int(components["target_visible_count"])

    if preserve_mode == "retro_no_static_gen":
        forced_indices = []
    elif preserve_mode == "retro_steady_gen":
        forced_indices = sink_ids + tail64_ids + extra_ids
    elif preserve_mode == "retro_steady64_extra_retrieval":
        forced_indices = sink_ids + tail64_ids
    elif preserve_mode == "retro_sink4_comp_gen":
        forced_indices = sink_ids + extra_ids
    elif preserve_mode in (
        "retro_sink4_comp_extra_retrieval",
        "retro_sink4_comp_perhead_extra_retrieval",
    ):
        forced_indices = sink_ids
    else:
        raise ValueError(f"Unsupported SignExpGlobal preserve_mode: {preserve_mode}")

    forced_indices = list(dict.fromkeys(int(x) for x in forced_indices if 0 <= int(x) < int(cur_len)))
    return (
        forced_indices,
        target_visible_count,
        int(components["static_tokens"]),
        int(components["extra_unindexed_tokens"]),
        len(forced_indices),
        components,
    )


def _all_rows_retro_default_full_fallback(
    *,
    prompt_lengths: torch.Tensor,
    valid_len: torch.Tensor,
    retrieval_budget: float,
) -> bool:
    for bdx in range(int(prompt_lengths.numel())):
        components = _retro_default_budget_components(
            prompt_len=int(prompt_lengths[bdx].item()),
            cur_len=int(valid_len[bdx].item()),
            retrieval_budget=retrieval_budget,
        )
        if not bool(components["is_full_fallback"]):
            return False
    return True


def _build_shared_topk_mask(
    scores: torch.Tensor,
    token_budget: int,
    forced_indices: list[int],
) -> torch.Tensor:
    bsz, num_heads, _, kv_seq_len = scores.shape
    k = min(int(token_budget), int(kv_seq_len))
    if k <= 0:
        return torch.zeros(
            bsz, num_heads, 1, kv_seq_len, dtype=torch.bool, device=scores.device
        )

    forced_indices = list(dict.fromkeys(int(i) for i in forced_indices if 0 <= int(i) < kv_seq_len))
    forced_tensor = None
    if forced_indices:
        forced_tensor = torch.tensor(forced_indices, dtype=torch.long, device=scores.device)

    remaining_k = k - len(forced_indices)
    scores_last = scores[:, :, 0, :]
    if forced_tensor is not None and forced_tensor.numel() > 0:
        scores_last = scores_last.clone()
        scores_last[..., forced_tensor] = torch.finfo(scores_last.dtype).min

    top_idx = None
    if remaining_k > 0:
        top_idx = torch.topk(scores_last, k=remaining_k, dim=-1).indices

    shared_rows = []
    for bdx in range(bsz):
        seen = set(forced_indices)
        union = list(forced_indices)
        if remaining_k > 0:
            for rank in range(remaining_k):
                for head in range(num_heads):
                    idx = int(top_idx[bdx, head, rank].item())
                    if idx not in seen:
                        seen.add(idx)
                        union.append(idx)
                        if len(union) >= k:
                            break
                if len(union) >= k:
                    break
        if len(union) != k:
            raise RuntimeError(
                f"SignExpGlobalNoStatic failed to build exact shared budget: expected {k}, got {len(union)}"
            )
        shared_rows.append(union)

    shared_idx = torch.tensor(shared_rows, dtype=torch.long, device=scores.device)
    shared_idx = shared_idx[:, None, None, :].expand(-1, num_heads, 1, -1)
    mask = torch.zeros(
        bsz, num_heads, 1, kv_seq_len, dtype=torch.bool, device=scores.device
    )
    mask.scatter_(-1, shared_idx, True)
    return mask


def _build_shared_topk_indices(
    scores: torch.Tensor,
    token_budget: int,
    forced_indices: list[int],
    *,
    sort_indices: bool = True,
) -> torch.Tensor:
    """
    Return the same shared token set as _build_shared_topk_mask, but as compact
    token ids. Sorting keeps the final exact attention in sequence order, which
    is the closest compact equivalent of applying a full-length mask.
    """
    bsz, num_heads, _, kv_seq_len = scores.shape
    k = min(int(token_budget), int(kv_seq_len))
    if k <= 0:
        return torch.empty((bsz, 0), dtype=torch.long, device=scores.device)

    forced_indices = list(dict.fromkeys(int(i) for i in forced_indices if 0 <= int(i) < kv_seq_len))
    forced_tensor = None
    if forced_indices:
        forced_tensor = torch.tensor(forced_indices, dtype=torch.long, device=scores.device)

    remaining_k = k - len(forced_indices)
    scores_last = scores[:, :, 0, :]
    if forced_tensor is not None and forced_tensor.numel() > 0:
        scores_last = scores_last.clone()
        scores_last[..., forced_tensor] = torch.finfo(scores_last.dtype).min

    top_idx = None
    if remaining_k > 0:
        top_idx = torch.topk(scores_last, k=remaining_k, dim=-1).indices

    selected = []
    for bdx in range(bsz):
        if remaining_k <= 0:
            union_tensor = forced_tensor
        elif hasattr(torch.Tensor, "scatter_reduce_"):
            # Equivalent to the old rank-major Python loop:
            # rank0/head0..H, rank1/head0..H, then keep each token's first
            # occurrence. This avoids thousands of per-token .item() syncs per
            # decode layer on long reasoning generations.
            flat = top_idx[bdx].transpose(0, 1).reshape(-1)
            if forced_tensor is not None and forced_tensor.numel() > 0:
                flat = flat[~torch.isin(flat, forced_tensor)]
            first_pos = torch.full(
                (kv_seq_len,),
                flat.numel(),
                dtype=torch.long,
                device=scores.device,
            )
            positions = torch.arange(flat.numel(), dtype=torch.long, device=scores.device)
            first_pos.scatter_reduce_(0, flat, positions, reduce="amin", include_self=True)
            add_idx = torch.topk(first_pos, k=remaining_k, largest=False, sorted=True).indices
            if forced_tensor is not None and forced_tensor.numel() > 0:
                union_tensor = torch.cat([forced_tensor, add_idx])
            else:
                union_tensor = add_idx
        else:
            seen = set(forced_indices)
            union = list(forced_indices)
            for rank in range(remaining_k):
                for head in range(num_heads):
                    idx = int(top_idx[bdx, head, rank].item())
                    if idx not in seen:
                        seen.add(idx)
                        union.append(idx)
                        if len(union) >= k:
                            break
                if len(union) >= k:
                    break
            union_tensor = torch.tensor(union, dtype=torch.long, device=scores.device)
        if union_tensor is None or int(union_tensor.numel()) != k:
            raise RuntimeError(
                f"SignExpGlobalNoStatic failed to build exact shared budget: expected {k}, got "
                f"{0 if union_tensor is None else int(union_tensor.numel())}"
            )
        if sort_indices:
            union_tensor = torch.sort(union_tensor).values
        selected.append(union_tensor)

    return torch.stack(selected, dim=0).to(torch.long)


def _build_layermax_topk_indices(
    scores: torch.Tensor,
    token_budget: int,
    forced_indices: list[int],
    *,
    sort_indices: bool = True,
) -> torch.Tensor:
    """
    Select one token set per layer by max-pooling scores across heads.

    Existing shared selectors build a shared set by interleaving each head's
    top-k list. This C9 ablation instead computes max_h Score[h, token] and
    then takes top-k once, sharing the resulting tokens to all heads in the
    current layer.
    """
    bsz, _num_heads, _, kv_seq_len = scores.shape
    k = min(int(token_budget), int(kv_seq_len))
    if k <= 0:
        return torch.empty((bsz, 0), dtype=torch.long, device=scores.device)

    forced_indices = list(dict.fromkeys(int(i) for i in forced_indices if 0 <= int(i) < kv_seq_len))
    forced_tensor = None
    if forced_indices:
        forced_tensor = torch.tensor(forced_indices, dtype=torch.long, device=scores.device)

    remaining_k = k - len(forced_indices)
    if remaining_k < 0:
        selected = forced_tensor[:k]
        return torch.sort(selected).values.unsqueeze(0).expand(bsz, -1)

    layer_scores = scores[:, :, 0, :].to(torch.float32).max(dim=1).values
    if forced_tensor is not None and forced_tensor.numel() > 0:
        layer_scores = layer_scores.clone()
        layer_scores[:, forced_tensor] = torch.finfo(layer_scores.dtype).min

    rows = []
    if remaining_k > 0:
        top_idx = torch.topk(layer_scores, k=remaining_k, dim=-1).indices
    else:
        top_idx = torch.empty((bsz, 0), dtype=torch.long, device=scores.device)
    for bdx in range(bsz):
        if forced_tensor is not None and forced_tensor.numel() > 0:
            row = torch.cat([forced_tensor, top_idx[bdx]])
        else:
            row = top_idx[bdx]
        if int(row.numel()) != k:
            raise RuntimeError(
                f"LayerMax shared selector failed to build budget: expected {k}, got {int(row.numel())}"
            )
        if sort_indices:
            row = torch.sort(row).values
        rows.append(row)
    return torch.stack(rows, dim=0).to(torch.long)


def _zscore_lastdim(x: torch.Tensor) -> torch.Tensor:
    x = x.to(torch.float32)
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
    return (x - mean) / std


def _build_score_topk_indices(
    token_scores: torch.Tensor,
    token_budget: int,
    forced_indices: list[int],
    *,
    sort_indices: bool = True,
) -> torch.Tensor:
    bsz, kv_seq_len = token_scores.shape
    k = min(int(token_budget), int(kv_seq_len))
    if k <= 0:
        return torch.empty((bsz, 0), dtype=torch.long, device=token_scores.device)

    forced_indices = list(dict.fromkeys(int(i) for i in forced_indices if 0 <= int(i) < kv_seq_len))
    forced_tensor = None
    if forced_indices:
        forced_tensor = torch.tensor(forced_indices, dtype=torch.long, device=token_scores.device)
    remaining_k = max(0, k - len(forced_indices))

    scores_for_topk = token_scores
    if forced_tensor is not None and forced_tensor.numel() > 0:
        scores_for_topk = token_scores.clone()
        scores_for_topk[:, forced_tensor] = torch.finfo(scores_for_topk.dtype).min
    if remaining_k > 0:
        top_idx = torch.topk(scores_for_topk, k=remaining_k, dim=-1).indices
    else:
        top_idx = torch.empty((bsz, 0), dtype=torch.long, device=token_scores.device)

    selected = []
    for bdx in range(bsz):
        if forced_tensor is not None and forced_tensor.numel() > 0:
            row = torch.cat([forced_tensor, top_idx[bdx]])
        else:
            row = top_idx[bdx]
        if int(row.numel()) != k:
            raise RuntimeError(
                f"score top-k failed to build exact shared budget: expected {k}, got {int(row.numel())}"
            )
        if sort_indices:
            row = torch.sort(row).values
        selected.append(row)
    return torch.stack(selected, dim=0).to(torch.long)


def _head_support_scores(
    scores: torch.Tensor,
    forced_indices: list[int],
    support_topk: int,
    aggregate: str = "mean",
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, num_heads, _, kv_seq_len = scores.shape
    scores_last = scores[:, :, 0, :].to(torch.float32)
    forced_indices = list(dict.fromkeys(int(i) for i in forced_indices if 0 <= int(i) < kv_seq_len))
    if forced_indices:
        forced_tensor = torch.tensor(forced_indices, dtype=torch.long, device=scores.device)
        scores_last = scores_last.clone()
        scores_last[..., forced_tensor] = torch.finfo(scores_last.dtype).min
    k = max(0, min(int(support_topk), int(kv_seq_len) - len(forced_indices)))
    support = torch.zeros((bsz, kv_seq_len), dtype=torch.float32, device=scores.device)
    if k > 0:
        top_idx = torch.topk(scores_last, k=k, dim=-1).indices
        support.scatter_add_(
            1,
            top_idx.reshape(bsz, -1),
            torch.ones((bsz, num_heads * k), dtype=torch.float32, device=scores.device),
        )
    if aggregate == "max":
        base = scores_last.max(dim=1).values
    else:
        base = scores_last.mean(dim=1)
    return base, support


def _build_support_topk_indices(
    scores: torch.Tensor,
    token_budget: int,
    forced_indices: list[int],
    beta: float,
    *,
    sort_indices: bool = True,
) -> torch.Tensor:
    _bsz, _num_heads, _, kv_seq_len = scores.shape
    k = min(int(token_budget), int(kv_seq_len))
    forced_clean = [i for i in forced_indices if 0 <= int(i) < kv_seq_len]
    support_topk = max(0, k - len(forced_clean))
    base, support = _head_support_scores(scores, forced_clean, support_topk=support_topk, aggregate="mean")
    final_scores = _zscore_lastdim(base) + float(beta) * torch.log1p(support)
    return _build_score_topk_indices(final_scores, token_budget, forced_clean, sort_indices=sort_indices)


def _build_hybrid_topk_indices(
    scores: torch.Tensor,
    token_budget: int,
    forced_indices: list[int],
    alpha: float,
    *,
    sort_indices: bool = True,
) -> torch.Tensor:
    bsz, _num_heads, _, kv_seq_len = scores.shape
    k = min(int(token_budget), int(kv_seq_len))
    forced_clean = list(dict.fromkeys(int(i) for i in forced_indices if 0 <= int(i) < kv_seq_len))
    retrieval_k = max(0, k - len(forced_clean))
    if retrieval_k <= 0:
        zeros = torch.zeros((bsz, kv_seq_len), dtype=torch.float32, device=scores.device)
        return _build_score_topk_indices(zeros, k, forced_clean, sort_indices=sort_indices)

    first_k = max(0, min(retrieval_k, int(math.floor(float(alpha) * retrieval_k))))
    if first_k > 0:
        first_idx = _build_shared_topk_indices(
            scores,
            len(forced_clean) + first_k,
            forced_clean,
            sort_indices=False,
        )
    else:
        forced_tensor = torch.tensor(forced_clean, dtype=torch.long, device=scores.device)
        first_idx = forced_tensor[None, :].expand(bsz, -1)

    layer_scores = scores[:, :, 0, :].to(torch.float32).max(dim=1).values
    selected = []
    for bdx in range(bsz):
        forced_plus_first = [int(x) for x in first_idx[bdx].detach().cpu().tolist()]
        row = _build_score_topk_indices(
            layer_scores[bdx : bdx + 1],
            k,
            forced_plus_first,
            sort_indices=sort_indices,
        )[0]
        selected.append(row)
    return torch.stack(selected, dim=0).to(torch.long)


def _build_halo_topk_indices(
    scores: torch.Tensor,
    token_budget: int,
    forced_indices: list[int],
    beta: float,
    halo_width: int,
    *,
    sort_indices: bool = True,
) -> torch.Tensor:
    bsz, _num_heads, _, kv_seq_len = scores.shape
    k = min(int(token_budget), int(kv_seq_len))
    forced_clean = list(dict.fromkeys(int(i) for i in forced_indices if 0 <= int(i) < kv_seq_len))
    retrieval_k = max(0, k - len(forced_clean))
    base, support = _head_support_scores(scores, forced_clean, support_topk=retrieval_k, aggregate="mean")
    anchor_scores = _zscore_lastdim(base) + float(beta) * torch.log1p(support)
    if forced_clean:
        forced_tensor = torch.tensor(forced_clean, dtype=torch.long, device=scores.device)
        anchor_scores = anchor_scores.clone()
        anchor_scores[:, forced_tensor] = torch.finfo(anchor_scores.dtype).min
    if retrieval_k <= 0:
        return _build_score_topk_indices(anchor_scores, k, forced_clean, sort_indices=sort_indices)

    anchor_k = min(retrieval_k, kv_seq_len - len(forced_clean))
    anchor_idx = torch.topk(anchor_scores, k=anchor_k, dim=-1).indices
    offsets = torch.arange(-int(halo_width), int(halo_width) + 1, dtype=torch.long, device=scores.device)
    dist_penalty = offsets.abs().to(torch.float32) / float(max(1, int(halo_width) + 1))
    selected = []
    for bdx in range(bsz):
        cand = anchor_idx[bdx][:, None] + offsets[None, :]
        valid = (cand >= 0) & (cand < kv_seq_len)
        cand_flat = cand[valid].to(torch.long)
        anchor_base = anchor_scores[bdx].index_select(0, anchor_idx[bdx])[:, None].expand_as(cand)
        score_flat = (anchor_base - dist_penalty[None, :].expand_as(cand))[valid].to(torch.float32)
        candidate_scores = torch.full(
            (kv_seq_len,),
            torch.finfo(torch.float32).min,
            dtype=torch.float32,
            device=scores.device,
        )
        candidate_scores.scatter_reduce_(0, cand_flat, score_flat, reduce="amax", include_self=True)
        row = _build_score_topk_indices(
            candidate_scores[None, :],
            k,
            forced_clean,
            sort_indices=sort_indices,
        )[0]
        selected.append(row)
    return torch.stack(selected, dim=0).to(torch.long)


def _prior_tensor(
    prior_values,
    bsz: int,
    kv_seq_len: int,
    device,
) -> torch.Tensor:
    prior = torch.zeros((int(bsz), int(kv_seq_len)), dtype=torch.float32, device=device)
    if prior_values is None:
        return prior
    if torch.is_tensor(prior_values):
        values = prior_values.detach().to(device=device, dtype=torch.float32)
        if values.dim() == 1:
            n = min(int(values.numel()), int(kv_seq_len))
            prior[:, :n] = values[:n].unsqueeze(0)
        elif values.dim() >= 2:
            rows = min(int(values.shape[0]), int(bsz))
            n = min(int(values.shape[-1]), int(kv_seq_len))
            prior[:rows, :n] = values[:rows, :n]
        return prior
    try:
        if len(prior_values) > 0 and isinstance(prior_values[0], (list, tuple)):
            for row_idx, row in enumerate(prior_values[: int(bsz)]):
                n = min(len(row), int(kv_seq_len))
                if n > 0:
                    prior[row_idx, :n] = torch.tensor(row[:n], dtype=torch.float32, device=device)
        else:
            n = min(len(prior_values), int(kv_seq_len))
            if n > 0:
                row = torch.tensor(prior_values[:n], dtype=torch.float32, device=device)
                prior[:, :n] = row.unsqueeze(0)
    except Exception:
        pass
    return prior


def _build_anchor_halo_from_scores(
    token_scores: torch.Tensor,
    token_budget: int,
    forced_indices: list[int],
    anchor_frac: float,
    halo_width: int,
    *,
    sort_indices: bool = True,
) -> torch.Tensor:
    bsz, kv_seq_len = token_scores.shape
    k = min(int(token_budget), int(kv_seq_len))
    forced_clean = list(dict.fromkeys(int(i) for i in forced_indices if 0 <= int(i) < kv_seq_len))
    retrieval_k = max(0, k - len(forced_clean))
    if retrieval_k <= 0 or int(halo_width) <= 0:
        return _build_score_topk_indices(token_scores, k, forced_clean, sort_indices=sort_indices)

    anchor_k = max(1, int(round(float(anchor_frac) * float(retrieval_k))))
    anchor_k = min(anchor_k, retrieval_k, max(1, kv_seq_len - len(forced_clean)))
    anchor_scores = token_scores.clone()
    if forced_clean:
        forced_tensor = torch.tensor(forced_clean, dtype=torch.long, device=token_scores.device)
        anchor_scores[:, forced_tensor] = torch.finfo(anchor_scores.dtype).min
    anchor_idx = torch.topk(anchor_scores, k=anchor_k, dim=-1).indices
    offsets = torch.arange(-int(halo_width), int(halo_width) + 1, dtype=torch.long, device=token_scores.device)
    dist_penalty = offsets.abs().to(torch.float32) / float(max(1, int(halo_width) + 1))
    selected = []
    for bdx in range(bsz):
        cand = anchor_idx[bdx][:, None] + offsets[None, :]
        valid = (cand >= 0) & (cand < kv_seq_len)
        cand_flat = cand[valid].to(torch.long)
        anchor_base = anchor_scores[bdx].index_select(0, anchor_idx[bdx])[:, None].expand_as(cand)
        score_flat = (anchor_base - dist_penalty[None, :].expand_as(cand))[valid].to(torch.float32)
        candidate_scores = torch.full(
            (kv_seq_len,),
            torch.finfo(torch.float32).min,
            dtype=torch.float32,
            device=token_scores.device,
        )
        candidate_scores.scatter_reduce_(0, cand_flat, score_flat, reduce="amax", include_self=True)
        fill_scores = token_scores[bdx].to(torch.float32)
        candidate_scores = torch.maximum(candidate_scores, fill_scores - 1000.0)
        row = _build_score_topk_indices(
            candidate_scores[None, :],
            k,
            forced_clean,
            sort_indices=sort_indices,
        )[0]
        selected.append(row)
    return torch.stack(selected, dim=0).to(torch.long)


def _build_ansmass_sweep_topk_indices(
    scores: torch.Tensor,
    token_budget: int,
    forced_indices: list[int],
    rule: str,
    *,
    alpha: float = 0.75,
    beta: float = 0.5,
    gamma: float = 0.0,
    anchor_frac: float = 0.5,
    halo_width: int = 0,
    noise_prior=None,
    generic_prior=None,
    sort_indices: bool = True,
) -> torch.Tensor:
    bsz, _num_heads, _, kv_seq_len = scores.shape
    base, support = _head_support_scores(
        scores,
        forced_indices,
        support_topk=max(1, min(int(token_budget) * 2, int(kv_seq_len))),
        aggregate="mean",
    )
    noise = _prior_tensor(noise_prior, bsz, kv_seq_len, scores.device)
    generic = _prior_tensor(generic_prior, bsz, kv_seq_len, scores.device)
    support_score = _zscore_lastdim(base) + float(beta) * torch.log1p(support)
    noise_score = _zscore_lastdim(base) - float(gamma) * _zscore_lastdim(noise)
    generic_score = _zscore_lastdim(base) - float(gamma) * _zscore_lastdim(generic)
    support_noise_score = (
        _zscore_lastdim(base)
        + float(beta) * torch.log1p(support)
        - float(gamma) * _zscore_lastdim(noise + generic)
    )
    if rule == "rank_major_union":
        return _build_shared_topk_indices(scores, token_budget, forced_indices, sort_indices=sort_indices)
    if rule == "layermax":
        return _build_layermax_topk_indices(scores, token_budget, forced_indices, sort_indices=sort_indices)
    if rule == "hybrid":
        return _build_hybrid_topk_indices(scores, token_budget, forced_indices, alpha, sort_indices=sort_indices)
    if rule in {"support", "idf_support"}:
        return _build_support_topk_indices(scores, token_budget, forced_indices, beta, sort_indices=sort_indices)
    if rule == "noise":
        return _build_score_topk_indices(noise_score, token_budget, forced_indices, sort_indices=sort_indices)
    if rule == "generic":
        return _build_score_topk_indices(generic_score, token_budget, forced_indices, sort_indices=sort_indices)
    if rule == "anchor_halo":
        return _build_anchor_halo_from_scores(
            _zscore_lastdim(base), token_budget, forced_indices, anchor_frac, halo_width, sort_indices=sort_indices
        )
    if rule == "support_halo":
        return _build_anchor_halo_from_scores(
            support_score, token_budget, forced_indices, anchor_frac, halo_width, sort_indices=sort_indices
        )
    if rule == "noise_halo":
        return _build_anchor_halo_from_scores(
            noise_score, token_budget, forced_indices, anchor_frac, halo_width, sort_indices=sort_indices
        )
    if rule == "support_noise_halo":
        return _build_anchor_halo_from_scores(
            support_noise_score, token_budget, forced_indices, anchor_frac, halo_width, sort_indices=sort_indices
        )
    if rule == "idf_shared":
        return _build_shared_topk_indices(scores, token_budget, forced_indices, sort_indices=sort_indices)
    if rule == "idf_support_halo":
        return _build_halo_topk_indices(
            scores,
            token_budget,
            forced_indices,
            beta,
            halo_width,
            sort_indices=sort_indices,
        )
    raise ValueError(f"Unsupported C21 SignExp selector rule: {rule}")


def _build_idf_weighted_signexp_scores(
    query_row: torch.Tensor,
    signexp_key_row: torch.Tensor,
    prompt_len: int,
    head_dim: int,
) -> torch.Tensor:
    prompt_len = max(0, min(int(prompt_len), int(signexp_key_row.shape[2])))
    if prompt_len <= 0:
        return torch.matmul(query_row, signexp_key_row.transpose(2, 3)) / math.sqrt(head_dim)
    active = signexp_key_row[:, :, :prompt_len, :].abs() > 0
    df = active.to(torch.float32).sum(dim=2)
    idf = torch.log((float(prompt_len) + 1.0) / (df + 1.0)).to(signexp_key_row.dtype)
    weighted_key = signexp_key_row * idf.unsqueeze(2)
    return torch.matmul(query_row, weighted_key.transpose(2, 3)) / math.sqrt(head_dim)


def _sanitize_name(name: str) -> str:
    return str(name).replace("/", "-").replace("\\", "-").replace(" ", "_")


def _append_native_layer_step_log(
    *,
    config: dict,
    sample_id: int,
    batch_idx: int,
    layer_idx: int,
    step_idx: int,
    prompt_len: int,
    kv_len: int,
    retrieval_tokens: int,
    static_compensation: int,
    gen_visible_tokens: int,
    visible_tokens: int,
) -> None:
    if not bool(config.get("layer_step_log", False)):
        return
    out_dir = str(config.get("layer_step_log_dir", "signexp_layer_step_logs"))
    os.makedirs(out_dir, exist_ok=True)
    dataset = _sanitize_name(config.get("dataset", "unknown"))
    model_name = _sanitize_name(config.get("model_name", "unknown"))
    method_name = _sanitize_name(config.get("method_name", "SignExpGlobalNoStatic"))
    log_name = f"{model_name}__{dataset}__sid{sample_id}__{method_name}__layer_step.jsonl"
    log_path = os.path.join(out_dir, log_name)
    with open(log_path, "a", encoding="utf-8") as f:
        json.dump(
            {
                "sample_id": int(sample_id),
                "batch_idx": int(batch_idx),
                "layer_id": int(layer_idx),
                "phase": "decode",
                "step_idx": int(step_idx),
                "mode": "sparse",
                "q_len": 1,
                "prompt_len": int(prompt_len),
                "kv_len": int(kv_len),
                "retrieval_tokens": int(retrieval_tokens),
                "static_compensation": int(static_compensation),
                "gen_visible_tokens": int(gen_visible_tokens),
                "visible_tokens": int(visible_tokens),
            },
            f,
            ensure_ascii=False,
        )
        f.write("\n")


def _signexp_token_type(idx: int, prompt_len: int, forced_indices: set[int]) -> str:
    idx = int(idx)
    prompt_len = int(prompt_len)
    if idx >= prompt_len:
        return "generated"
    if idx in forced_indices:
        if idx < 4:
            return "sink"
        return "end"
    return "signexp"


def _record_signexp_visible_audit(
    *,
    full_attn_cache,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    algorithm_scores: torch.Tensor,
    selected_idx: torch.Tensor,
    layer_idx: int,
    bdx: int,
    sample_id: int,
    step_idx: int,
    prompt_len: int,
    generated_count: int,
    forced_indices: list[int],
    score_note: str,
) -> None:
    recorder = getattr(full_attn_cache, "visible_audit_recorder", None)
    if recorder is None or not recorder.wants_step(step_idx):
        return
    with torch.no_grad():
        idx = selected_idx.to(torch.long)
        cur_query = query_states[bdx : bdx + 1]
        cur_key = key_states[bdx : bdx + 1, :, : int(key_states.shape[2]), :]
        full_scores = torch.matmul(cur_query, cur_key.transpose(2, 3)) / math.sqrt(query_states.shape[-1])
        head_scores = full_scores[:, :, 0, :][0].to(torch.float32)
        probs = F.softmax(head_scores, dim=-1, dtype=torch.float32)
        algo_scores = algorithm_scores[bdx, :, 0, : int(key_states.shape[2])].to(torch.float32)
        forced_set = {int(x) for x in forced_indices}
        token_ids = [int(x) for x in idx.detach().cpu().tolist()]
        token_types = [_signexp_token_type(x, prompt_len, forced_set) for x in token_ids]
        selected_mask = torch.zeros(probs.shape[-1], device=probs.device, dtype=torch.bool)
        selected_mask.index_fill_(0, idx, True)
        prompt_len_clamped = max(0, min(int(prompt_len), int(probs.shape[-1])))
        prompt_selected = selected_mask[:prompt_len_clamped]
        prompt_k = int(prompt_selected.sum().item())
        gen_selected_count = int(selected_mask[prompt_len_clamped:].sum().item())
        for head_idx in range(probs.shape[0]):
            weights = probs[head_idx].index_select(0, idx)
            selected_algo_scores = algo_scores[head_idx].index_select(0, idx)
            selected_algo_share = F.softmax(selected_algo_scores, dim=0, dtype=torch.float32)
            hit_prompt = 0.0
            hit_prompt_rate = None
            exact_topk_prompt_mass = 0.0
            if prompt_k > 0 and prompt_len_clamped > 0:
                topk_idx = torch.topk(
                    head_scores[head_idx, :prompt_len_clamped],
                    k=min(prompt_k, prompt_len_clamped),
                    dim=-1,
                ).indices
                hits = prompt_selected.index_select(0, topk_idx)
                hit_prompt = float(hits.to(torch.float32).sum().item())
                hit_prompt_rate = float(hit_prompt) / float(prompt_k)
                exact_topk_prompt_mass = float(
                    probs[head_idx, :prompt_len_clamped].index_select(0, topk_idx).sum().item()
                )
            selected_softmax_mass = float(weights.sum().item())
            gen_softmax_mass = float(probs[head_idx, prompt_len_clamped:].sum().item())
            denom_with_gen = prompt_k + gen_selected_count
            hit_rate_with_gen = (
                float(hit_prompt + gen_selected_count) / float(denom_with_gen)
                if denom_with_gen > 0
                else 0.0
            )
            recorder.record(
                method_family="signexpglobal_shared_perhead",
                decode_step=step_idx,
                layer_idx=layer_idx,
                group_idx=int(head_idx),
                kv_head_idx=int(head_idx),
                head_start=int(head_idx),
                visible_tokens=len(token_ids),
                selected_token_ids=token_ids,
                selected_token_types=token_types,
                selected_token_weights_mean=weights.detach().cpu().tolist(),
                generated_count=generated_count,
                retrieval_clusters=[],
                score_note=score_note,
                extra_metrics={
                    "selected_softmax_mass": selected_softmax_mass,
                    "exact_topk_prompt_softmax_mass": exact_topk_prompt_mass,
                    "exact_topk_with_gen_softmax_mass": exact_topk_prompt_mass + gen_softmax_mass,
                    "gen_softmax_mass": gen_softmax_mass,
                    "hit_rate_prompt_only": hit_prompt_rate,
                    "hit_rate_with_gen": hit_rate_with_gen,
                    "prompt_visible_count": prompt_k,
                    "gen_visible_count": gen_selected_count,
                    "selected_token_algorithm_scores_mean": selected_algo_scores.detach().cpu().tolist(),
                    "selected_token_algorithm_score_share": selected_algo_share.detach().cpu().tolist(),
                    "algorithm_score_note": "per-head SignExp approximate attention logit; selected token set is shared across heads",
                },
            )


def _record_signexp_perhead_visible_audit(
    *,
    full_attn_cache,
    attn_scores: torch.Tensor,
    algorithm_scores: torch.Tensor,
    selected_mask: torch.Tensor,
    layer_idx: int,
    prompt_len: int,
    generated_count: int,
    forced_indices: list[int],
    score_note: str,
) -> None:
    recorder = getattr(full_attn_cache, "visible_audit_recorder", None)
    step_idx = max(0, int(generated_count) - 1)
    if recorder is None or not recorder.wants_step(step_idx):
        return

    with torch.no_grad():
        probs = F.softmax(attn_scores[0, :, 0].to(torch.float32), dim=-1)
        algo_scores = algorithm_scores[0, :, 0].to(torch.float32)
        prompt_len = max(0, min(int(prompt_len), int(probs.shape[-1])))
        forced_set = {int(x) for x in forced_indices}
        num_heads = probs.shape[0]
        for head_idx in range(num_heads):
            mask = selected_mask[head_idx].to(torch.bool)
            token_ids = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            if token_ids.numel() == 0:
                continue
            token_ids, _ = torch.sort(token_ids)
            weights = probs[head_idx].index_select(0, token_ids)
            selected_algo_scores = algo_scores[head_idx].index_select(0, token_ids)
            token_list = [int(x) for x in token_ids.detach().cpu().tolist()]
            token_types = [_signexp_token_type(x, prompt_len, forced_set) for x in token_list]
            prompt_visible_count = int((token_ids < prompt_len).sum().item())
            gen_count = int((token_ids >= prompt_len).sum().item())
            selected_softmax_mass = float(weights.sum().item())
            gen_softmax_mass = float(probs[head_idx, prompt_len:].sum().item())
            exact_topk_prompt_mass = 0.0
            hit_prompt_rate = None
            if prompt_visible_count > 0 and prompt_len > 0:
                prompt_selected = mask[:prompt_len]
                topk_idx = torch.topk(
                    attn_scores[0, head_idx, 0, :prompt_len],
                    k=min(prompt_visible_count, prompt_len),
                    dim=-1,
                ).indices
                hits = prompt_selected.index_select(0, topk_idx)
                hit_prompt_rate = float(hits.to(torch.float32).sum().item()) / float(prompt_visible_count)
                exact_topk_prompt_mass = float(probs[head_idx, :prompt_len].index_select(0, topk_idx).sum().item())
            denom_with_gen = prompt_visible_count + gen_count
            hit_rate_with_gen = (
                ((hit_prompt_rate or 0.0) * prompt_visible_count + gen_count) / denom_with_gen
                if denom_with_gen > 0
                else 0.0
            )
            recorder.record(
                method_family="signexpglobal_perhead",
                decode_step=step_idx,
                layer_idx=layer_idx,
                group_idx=head_idx,
                kv_head_idx=head_idx,
                head_start=head_idx,
                visible_tokens=int(token_ids.numel()),
                selected_token_ids=token_list,
                selected_token_types=token_types,
                selected_token_weights_mean=weights.detach().cpu().tolist(),
                generated_count=generated_count,
                retrieval_clusters=[],
                score_note=score_note,
                extra_metrics={
                    "selected_softmax_mass": selected_softmax_mass,
                    "exact_topk_prompt_softmax_mass": exact_topk_prompt_mass,
                    "exact_topk_with_gen_softmax_mass": exact_topk_prompt_mass + gen_softmax_mass,
                    "gen_softmax_mass": gen_softmax_mass,
                    "hit_rate_prompt_only": hit_prompt_rate,
                    "hit_rate_with_gen": hit_rate_with_gen,
                    "prompt_visible_count": prompt_visible_count,
                    "gen_visible_count": gen_count,
                    "selected_token_algorithm_scores_mean": selected_algo_scores.detach().cpu().tolist(),
                    "algorithm_score_note": "per-head SignExp approximate attention logit",
                },
            )


def signexpglobal_no_static_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    signexpglobal_config,
):
    valid_len = (
        full_attn_cache.valid_length
        if layer_idx == full_attn_cache.layer_num - 1
        else full_attn_cache.valid_length + 1
    )
    max_valid_len = int(valid_len.max().item()) if torch.is_tensor(valid_len) else int(valid_len)

    query_states = query_states.transpose(1, 2).contiguous()
    key_states = key_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()
    value_states = value_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()

    num_heads = query_states.shape[1]
    num_kv_heads = key_states.shape[1]
    key_states = _repeat_kv(key_states, num_heads // num_kv_heads)
    value_states = _repeat_kv(value_states, num_heads // num_kv_heads)

    head_dim = query_states.shape[-1]
    attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(head_dim)
    key_states_trunc = _project_key_for_selector_score(
        key_states,
        int(signexpglobal_config.get("signexp_keep_bits", 2)),
        str(signexpglobal_config.get("signexp_score_mode", "signexp")),
    )
    signexp_scores = torch.matmul(
        query_states, key_states_trunc.transpose(2, 3)
    ) / math.sqrt(head_dim)

    bsz, _, _, kv_seq_len = attn_weights.shape
    prompt_lengths = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths is None:
        prompt_lengths = torch.full(
            (bsz,), kv_seq_len, dtype=torch.int32, device=attn_weights.device
        )
    prompt_lengths = prompt_lengths.to(attn_weights.device)
    valid_len = valid_len.to(attn_weights.device) if torch.is_tensor(valid_len) else torch.full(
        (bsz,), int(valid_len), dtype=torch.int32, device=attn_weights.device
    )

    output_rows = []
    min_value = torch.tensor(
        torch.finfo(attn_weights.dtype).min,
        dtype=attn_weights.dtype,
        device=attn_weights.device,
    )
    retrieval_ratio = float(signexpglobal_config.get("retrieval_budget", 0.018))
    gen_keep = int(signexpglobal_config.get("gen_keep", 1024))

    for bdx in range(bsz):
        cur_len = int(valid_len[bdx].item())
        prompt_len = int(prompt_lengths[bdx].item())
        prompt_len = max(0, min(prompt_len, cur_len))

        gen_count = max(0, cur_len - prompt_len)
        keep_gen = min(gen_keep, gen_count)
        gen_ids = list(range(cur_len - keep_gen, cur_len)) if keep_gen > 0 else []

        retrieval_tokens = _retro_retrieval_budget_tokens(prompt_len, retrieval_ratio)
        static_compensation = _retro_steady_prompt_static_count(prompt_len)
        effective_budget = min(cur_len, retrieval_tokens + static_compensation + len(gen_ids))
        sample_ids = signexpglobal_config.get("sample_ids")
        sample_id = sample_ids[bdx] if isinstance(sample_ids, list) and bdx < len(sample_ids) else signexpglobal_config.get("sample_id", 0)
        _append_native_layer_step_log(
            config=signexpglobal_config,
            sample_id=int(sample_id),
            batch_idx=bdx,
            layer_idx=layer_idx,
            step_idx=max(0, gen_count - 1),
            prompt_len=prompt_len,
            kv_len=cur_len,
            retrieval_tokens=retrieval_tokens,
            static_compensation=static_compensation,
            gen_visible_tokens=len(gen_ids),
            visible_tokens=effective_budget,
        )

        cur_scores = signexp_scores[bdx : bdx + 1, :, :, :cur_len]
        cur_mask = _build_shared_topk_mask(cur_scores, effective_budget, gen_ids)

        cur_attn = attn_weights[bdx : bdx + 1, :, :, :cur_len].clone()
        cur_attn[~cur_mask] = min_value
        cur_probs = F.softmax(cur_attn, dim=-1, dtype=torch.float32).to(query_states.dtype)
        cur_value = value_states[bdx : bdx + 1, :, :cur_len, :]
        output_rows.append(torch.matmul(cur_probs, cur_value))

    attn_output = torch.cat(output_rows, dim=0)
    return attn_output.transpose(1, 2).contiguous()


def _signexpglobal_optimized_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    signexpglobal_config,
    preserve_mode: str,
):
    """
    Algorithm-preserving optimized path for native SignExpGlobal variants.

    - uses a precomputed SignExp key cache when available;
    - never builds a full bool mask;
    - computes exact attention only on compact selected K/V.
    """
    valid_len = (
        full_attn_cache.valid_length
        if layer_idx == full_attn_cache.layer_num - 1
        else full_attn_cache.valid_length + 1
    )
    max_valid_len = int(valid_len.max().item()) if torch.is_tensor(valid_len) else int(valid_len)
    retrieval_ratio = float(signexpglobal_config.get("retrieval_budget", 0.018))
    prompt_lengths_for_fallback = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths_for_fallback is not None and bool(signexpglobal_config.get("retro_default_budget_match", False)):
        prompt_lengths_for_fallback = prompt_lengths_for_fallback.to(
            valid_len.device if torch.is_tensor(valid_len) else query_states.device
        )
        valid_len_for_fallback = valid_len if torch.is_tensor(valid_len) else torch.full(
            (prompt_lengths_for_fallback.numel(),),
            int(valid_len),
            dtype=torch.int32,
            device=prompt_lengths_for_fallback.device,
        )
        if _all_rows_retro_default_full_fallback(
            prompt_lengths=prompt_lengths_for_fallback,
            valid_len=valid_len_for_fallback,
            retrieval_budget=retrieval_ratio,
        ):
            return full_decode_attn(query_states, key_states, value_states, layer_idx, full_attn_cache)

    query_states = query_states.transpose(1, 2).contiguous()
    key_states = key_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()
    value_states = value_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()

    signexp_key_cache = getattr(full_attn_cache, "signexp_key_cache", None)
    if signexp_key_cache is not None:
        signexp_key_states = signexp_key_cache[layer_idx][:, :max_valid_len, :, :].transpose(1, 2).contiguous()
    else:
        signexp_key_states = _project_key_for_selector_score(
            key_states,
            int(signexpglobal_config.get("signexp_keep_bits", 2)),
            str(signexpglobal_config.get("signexp_score_mode", "signexp")),
        )

    num_heads = query_states.shape[1]
    num_kv_heads = key_states.shape[1]
    n_rep = num_heads // num_kv_heads
    key_states = _repeat_kv(key_states, n_rep)
    value_states = _repeat_kv(value_states, n_rep)
    signexp_key_states = _repeat_kv(signexp_key_states, n_rep)

    head_dim = query_states.shape[-1]
    signexp_scores = torch.matmul(
        query_states, signexp_key_states.transpose(2, 3)
    ) / math.sqrt(head_dim)

    bsz = query_states.shape[0]
    prompt_lengths = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths is None:
        prompt_lengths = torch.full(
            (bsz,), max_valid_len, dtype=torch.int32, device=query_states.device
        )
    prompt_lengths = prompt_lengths.to(query_states.device)
    valid_len = valid_len.to(query_states.device) if torch.is_tensor(valid_len) else torch.full(
        (bsz,), int(valid_len), dtype=torch.int32, device=query_states.device
    )

    output_rows = []
    gen_keep = int(signexpglobal_config.get("gen_keep", 1024))
    retro_default_budget_match = bool(signexpglobal_config.get("retro_default_budget_match", False))

    for bdx in range(bsz):
        cur_len = int(valid_len[bdx].item())
        prompt_len = int(prompt_lengths[bdx].item())
        prompt_len = max(0, min(prompt_len, cur_len))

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

        selector_rule = str(signexpglobal_config.get("shared_selection_rule", "rank_major_union"))
        selector_alpha = float(signexpglobal_config.get("selector_alpha", 0.75))
        selector_beta = float(signexpglobal_config.get("selector_beta", 0.5))
        selector_gamma = float(signexpglobal_config.get("selector_gamma", 0.0))
        selector_anchor_frac = float(signexpglobal_config.get("selector_anchor_frac", 0.5))
        selector_halo_width = int(signexpglobal_config.get("selector_halo_width", 0))
        selector_use_idf = bool(signexpglobal_config.get("selector_use_idf", False))
        noise_prior_by_sample = signexpglobal_config.get("selector_noise_prior_by_sample")
        generic_prior_by_sample = signexpglobal_config.get("selector_generic_prior_by_sample")
        noise_prior = None
        generic_prior = None
        if isinstance(noise_prior_by_sample, list) and bdx < len(noise_prior_by_sample):
            noise_prior = noise_prior_by_sample[bdx]
        if isinstance(generic_prior_by_sample, list) and bdx < len(generic_prior_by_sample):
            generic_prior = generic_prior_by_sample[bdx]

        if selector_use_idf:
            cur_scores = _build_idf_weighted_signexp_scores(
                query_states[bdx : bdx + 1],
                signexp_key_states[bdx : bdx + 1, :, :cur_len, :],
                prompt_len,
                head_dim,
            )
        else:
            cur_scores = signexp_scores[bdx : bdx + 1, :, :, :cur_len]

        if effective_budget >= cur_len:
            selected_idx = torch.arange(cur_len, dtype=torch.long, device=query_states.device)
        else:
            selected_idx = _build_ansmass_sweep_topk_indices(
                cur_scores,
                effective_budget,
                forced_indices,
                selector_rule,
                alpha=selector_alpha,
                beta=selector_beta,
                gamma=selector_gamma,
                anchor_frac=selector_anchor_frac,
                halo_width=selector_halo_width,
                noise_prior=noise_prior,
                generic_prior=generic_prior,
                sort_indices=True,
            )[0]

        gen_count = max(0, cur_len - prompt_len)
        sample_ids = signexpglobal_config.get("sample_ids")
        sample_id = sample_ids[bdx] if isinstance(sample_ids, list) and bdx < len(sample_ids) else signexpglobal_config.get("sample_id", 0)
        _append_native_layer_step_log(
            config=signexpglobal_config,
            sample_id=int(sample_id),
            batch_idx=bdx,
            layer_idx=layer_idx,
            step_idx=max(0, gen_count - 1),
            prompt_len=prompt_len,
            kv_len=cur_len,
            retrieval_tokens=retrieval_tokens,
            static_compensation=static_compensation,
            gen_visible_tokens=gen_visible_tokens,
            visible_tokens=effective_budget,
        )

        if selector_rule == "layermax":
            score_note = (
                "weights are exact full softmax over the current kv sequence for the "
                "per-layer max-over-head SignExpGlobal shared token set"
            )
        elif selector_rule in {
            "hybrid",
            "support",
            "noise",
            "generic",
            "anchor_halo",
            "support_halo",
            "noise_halo",
            "support_noise_halo",
            "idf_shared",
            "idf_support",
            "idf_support_halo",
        }:
            score_note = (
                "weights are exact full softmax over the current kv sequence for the "
                f"C10 SignExp selector rule={selector_rule} alpha={selector_alpha} "
                f"beta={selector_beta} gamma={selector_gamma} anchor={selector_anchor_frac} "
                f"halo={selector_halo_width} idf={selector_use_idf}"
            )
        else:
            score_note = "weights are exact full softmax over the current kv sequence for the shared SignExpGlobal token set"
        if budget_components is not None:
            score_note += (
                "; retro_default_budget_match "
                f"extra={int(budget_components['extra_unindexed_tokens'])} "
                f"retrieval={int(budget_components['retrieval_tokens'])}"
            )
        _record_signexp_visible_audit(
            full_attn_cache=full_attn_cache,
            query_states=query_states,
            key_states=key_states[:, :, :cur_len, :],
            algorithm_scores=cur_scores,
            selected_idx=selected_idx,
            layer_idx=layer_idx,
            bdx=bdx,
            sample_id=int(sample_id),
            step_idx=max(0, gen_count - 1),
            prompt_len=prompt_len,
            generated_count=gen_count,
            forced_indices=forced_indices,
            score_note=score_note,
        )

        cur_key = key_states[bdx : bdx + 1, :, :cur_len, :].index_select(2, selected_idx)
        cur_value = value_states[bdx : bdx + 1, :, :cur_len, :].index_select(2, selected_idx)
        cur_attn = torch.matmul(
            query_states[bdx : bdx + 1], cur_key.transpose(2, 3)
        ) / math.sqrt(head_dim)
        cur_probs = F.softmax(cur_attn, dim=-1, dtype=torch.float32).to(query_states.dtype)
        output_rows.append(torch.matmul(cur_probs, cur_value))

    attn_output = torch.cat(output_rows, dim=0)
    return attn_output.transpose(1, 2).contiguous()


def _unused_legacy_signexpglobal_optimized_decode_attn_body_marker():
    pass


def signexpglobal_no_static_optimized_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    signexpglobal_config,
):
    return _signexpglobal_optimized_decode_attn(
        query_states,
        key_states,
        value_states,
        layer_idx,
        full_attn_cache,
        signexpglobal_config,
        preserve_mode="retro_no_static_gen",
    )


def signexpglobal_steady_optimized_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    signexpglobal_config,
):
    return _signexpglobal_optimized_decode_attn(
        query_states,
        key_states,
        value_states,
        layer_idx,
        full_attn_cache,
        signexpglobal_config,
        preserve_mode="retro_steady_gen",
    )


def signexpglobal_sink4_comp_optimized_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    signexpglobal_config,
):
    return _signexpglobal_optimized_decode_attn(
        query_states,
        key_states,
        value_states,
        layer_idx,
        full_attn_cache,
        signexpglobal_config,
        preserve_mode="retro_sink4_comp_gen",
    )


def signexpglobal_sink4_comp_layermax_shared_optimized_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    signexpglobal_config,
):
    patched_config = dict(signexpglobal_config)
    patched_config["shared_selection_rule"] = "layermax"
    return _signexpglobal_optimized_decode_attn(
        query_states,
        key_states,
        value_states,
        layer_idx,
        full_attn_cache,
        patched_config,
        preserve_mode="retro_sink4_comp_gen",
    )


def signexpglobal_sink4_comp_ansmass_sweep_optimized_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    signexpglobal_config,
):
    return _signexpglobal_optimized_decode_attn(
        query_states,
        key_states,
        value_states,
        layer_idx,
        full_attn_cache,
        signexpglobal_config,
        preserve_mode="retro_sink4_comp_gen",
    )


def signexpglobal_steady64_extra_to_retrieval_optimized_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    signexpglobal_config,
):
    return _signexpglobal_optimized_decode_attn(
        query_states,
        key_states,
        value_states,
        layer_idx,
        full_attn_cache,
        signexpglobal_config,
        preserve_mode="retro_steady64_extra_retrieval",
    )


def signexpglobal_sink4_comp_extra_to_retrieval_optimized_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    signexpglobal_config,
):
    return _signexpglobal_optimized_decode_attn(
        query_states,
        key_states,
        value_states,
        layer_idx,
        full_attn_cache,
        signexpglobal_config,
        preserve_mode="retro_sink4_comp_extra_retrieval",
    )


def signexpglobal_sink4_comp_perhead_optimized_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    signexpglobal_config,
):
    valid_len = (
        full_attn_cache.valid_length
        if layer_idx == full_attn_cache.layer_num - 1
        else full_attn_cache.valid_length + 1
    )
    max_valid_len = int(valid_len.max().item()) if torch.is_tensor(valid_len) else int(valid_len)
    retrieval_ratio = float(signexpglobal_config.get("retrieval_budget", 0.018))
    prompt_lengths_for_fallback = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths_for_fallback is not None and bool(signexpglobal_config.get("retro_default_budget_match", False)):
        prompt_lengths_for_fallback = prompt_lengths_for_fallback.to(
            valid_len.device if torch.is_tensor(valid_len) else query_states.device
        )
        valid_len_for_fallback = valid_len if torch.is_tensor(valid_len) else torch.full(
            (prompt_lengths_for_fallback.numel(),),
            int(valid_len),
            dtype=torch.int32,
            device=prompt_lengths_for_fallback.device,
        )
        if _all_rows_retro_default_full_fallback(
            prompt_lengths=prompt_lengths_for_fallback,
            valid_len=valid_len_for_fallback,
            retrieval_budget=retrieval_ratio,
        ):
            return full_decode_attn(query_states, key_states, value_states, layer_idx, full_attn_cache)

    query_states = query_states.transpose(1, 2).contiguous()
    key_states = key_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()
    value_states = value_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()

    signexp_key_cache = getattr(full_attn_cache, "signexp_key_cache", None)
    if signexp_key_cache is not None:
        signexp_key_states = signexp_key_cache[layer_idx][:, :max_valid_len, :, :].transpose(1, 2).contiguous()
    else:
        signexp_key_states = _project_key_for_selector_score(
            key_states,
            int(signexpglobal_config.get("signexp_keep_bits", 2)),
            str(signexpglobal_config.get("signexp_score_mode", "signexp")),
        )

    num_heads = query_states.shape[1]
    num_kv_heads = key_states.shape[1]
    n_rep = num_heads // num_kv_heads
    key_states = _repeat_kv(key_states, n_rep)
    value_states = _repeat_kv(value_states, n_rep)
    signexp_key_states = _repeat_kv(signexp_key_states, n_rep)

    head_dim = query_states.shape[-1]
    attn_scores = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(head_dim)
    signexp_scores = torch.matmul(
        query_states, signexp_key_states.transpose(2, 3)
    ) / math.sqrt(head_dim)

    bsz = query_states.shape[0]
    prompt_lengths = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths is None:
        prompt_lengths = torch.full(
            (bsz,), max_valid_len, dtype=torch.int32, device=query_states.device
        )
    prompt_lengths = prompt_lengths.to(query_states.device)
    valid_len = valid_len.to(query_states.device) if torch.is_tensor(valid_len) else torch.full(
        (bsz,), int(valid_len), dtype=torch.int32, device=query_states.device
    )

    gen_keep = int(signexpglobal_config.get("gen_keep", 1024))
    retro_default_budget_match = bool(signexpglobal_config.get("retro_default_budget_match", False))
    preserve_mode = str(signexpglobal_config.get("preserve_mode", "retro_sink4_comp_gen"))
    min_value = torch.tensor(
        torch.finfo(attn_scores.dtype).min,
        dtype=attn_scores.dtype,
        device=attn_scores.device,
    )
    output_rows = []

    for bdx in range(bsz):
        cur_len = int(valid_len[bdx].item())
        prompt_len = int(prompt_lengths[bdx].item())
        prompt_len = max(0, min(prompt_len, cur_len))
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
        gen_count = max(0, cur_len - prompt_len)
        sample_ids = signexpglobal_config.get("sample_ids")
        sample_id = sample_ids[bdx] if isinstance(sample_ids, list) and bdx < len(sample_ids) else signexpglobal_config.get("sample_id", 0)
        _append_native_layer_step_log(
            config=signexpglobal_config,
            sample_id=int(sample_id),
            batch_idx=bdx,
            layer_idx=layer_idx,
            step_idx=max(0, gen_count - 1),
            prompt_len=prompt_len,
            kv_len=cur_len,
            retrieval_tokens=retrieval_tokens,
            static_compensation=static_compensation,
            gen_visible_tokens=gen_visible_tokens,
            visible_tokens=effective_budget,
        )

        cur_scores = signexp_scores[bdx, :, 0, :cur_len]
        selected_mask = torch.zeros((num_heads, cur_len), dtype=torch.bool, device=query_states.device)
        forced = [int(x) for x in forced_indices if 0 <= int(x) < cur_len]
        if forced:
            selected_mask[:, forced] = True
        remaining_k = max(0, min(int(effective_budget), cur_len) - len(forced))
        if remaining_k > 0:
            scores_for_topk = cur_scores.clone()
            if forced:
                forced_tensor = torch.tensor(forced, dtype=torch.long, device=query_states.device)
                scores_for_topk[:, forced_tensor] = torch.finfo(scores_for_topk.dtype).min
            top_idx = torch.topk(scores_for_topk, k=remaining_k, dim=-1).indices
            selected_mask.scatter_(1, top_idx, True)

        _record_signexp_perhead_visible_audit(
            full_attn_cache=full_attn_cache,
            attn_scores=attn_scores[bdx : bdx + 1, :, :, :cur_len],
            algorithm_scores=signexp_scores[bdx : bdx + 1, :, :, :cur_len],
            selected_mask=selected_mask,
            layer_idx=layer_idx,
            prompt_len=prompt_len,
            generated_count=gen_count,
            forced_indices=forced_indices,
            score_note=(
                "per-head SignExp top-k with sink4-comp budget"
                + (
                    f"; retro_default_budget_match extra={int(budget_components['extra_unindexed_tokens'])} "
                    f"retrieval={int(budget_components['retrieval_tokens'])}"
                    if budget_components is not None
                    else ""
                )
            ),
        )

        cur_attn = attn_scores[bdx : bdx + 1, :, :, :cur_len].clone()
        cur_attn[~selected_mask.unsqueeze(0).unsqueeze(2)] = min_value
        cur_probs = F.softmax(cur_attn, dim=-1, dtype=torch.float32).to(query_states.dtype)
        cur_value = value_states[bdx : bdx + 1, :, :cur_len, :]
        output_rows.append(torch.matmul(cur_probs, cur_value))

    return torch.cat(output_rows, dim=0).transpose(1, 2).contiguous()


def signexpglobal_sink4_comp_perhead_extra_to_retrieval_optimized_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    signexpglobal_config,
):
    patched_config = dict(signexpglobal_config)
    patched_config["preserve_mode"] = "retro_sink4_comp_perhead_extra_retrieval"
    return signexpglobal_sink4_comp_perhead_optimized_decode_attn(
        query_states,
        key_states,
        value_states,
        layer_idx,
        full_attn_cache,
        patched_config,
    )
