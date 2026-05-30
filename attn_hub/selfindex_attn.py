import math

import torch
import torch.nn.functional as F

from .full_attn import full_decode_attn
from .signexpglobal_attn import (
    _all_rows_retro_default_full_fallback,
    _repeat_kv,
    _retro_retrieval_budget_tokens,
    _signexpglobal_forced_indices_and_budget,
    _signexpglobal_retro_default_forced_indices_and_budget,
)


SELFINDEX_GROUP_SIZE = 4
SELFINDEX_CODEBOOK_SIZE = 16
SELFINDEX_SOURCE_FULL_TOKENS = 64


def _cache_for(full_attn_cache):
    cache = getattr(full_attn_cache, "selfindex_selector_cache", None)
    if cache is None:
        cache = {}
        full_attn_cache.selfindex_selector_cache = cache
    return cache


def _budget_components(config: dict, prompt_len: int, cur_len: int) -> tuple[int, int, int, int, dict | None]:
    retrieval_ratio = float(config.get("retrieval_budget", 0.018))
    gen_keep = int(config.get("gen_keep", 1024))
    preserve_mode = str(config.get("budget_preserve_mode", "retro_sink4_comp_gen"))
    if bool(config.get("retro_default_budget_match", False)):
        (
            _forced_indices,
            effective_budget,
            static_compensation,
            gen_visible_tokens,
            _prompt_forced_tokens,
            components,
        ) = _signexpglobal_retro_default_forced_indices_and_budget(
            prompt_len=prompt_len,
            cur_len=cur_len,
            retrieval_budget=retrieval_ratio,
            preserve_mode=preserve_mode,
        )
        retrieval_tokens = int(components["retrieval_tokens"])
        return retrieval_tokens, effective_budget, static_compensation, gen_visible_tokens, components

    retrieval_tokens = _retro_retrieval_budget_tokens(prompt_len, retrieval_ratio)
    (
        _forced_indices,
        effective_budget,
        static_compensation,
        gen_visible_tokens,
        _prompt_forced_tokens,
    ) = _signexpglobal_forced_indices_and_budget(
        prompt_len=prompt_len,
        cur_len=cur_len,
        retrieval_tokens=retrieval_tokens,
        gen_keep=gen_keep,
        preserve_mode=preserve_mode,
    )
    return retrieval_tokens, effective_budget, static_compensation, gen_visible_tokens, None


def _selfindex_sign_code(subvectors: torch.Tensor) -> torch.Tensor:
    powers = torch.tensor([1, 2, 4, 8], dtype=torch.long, device=subvectors.device)
    sign_bits = (subvectors >= 0).to(torch.long)
    return (sign_bits * powers).sum(dim=-1)


def _codebook_stats(counts: torch.Tensor, codebook: torch.Tensor, candidate_mask: torch.Tensor) -> dict[str, torch.Tensor]:
    empty = counts <= 0
    counts_sum = counts.sum(dim=-1, keepdim=True).clamp_min(1.0)
    probs = counts / counts_sum
    log_probs = torch.where(probs > 0, probs.clamp_min(1e-12).log2(), torch.zeros_like(probs))
    entropy = -(probs * log_probs).sum(dim=-1)
    centroid_norm = torch.linalg.vector_norm(codebook, dim=-1)
    return {
        "candidate_tokens": candidate_mask.to(torch.float32).sum(dim=1),
        "empty_code_count": empty.to(torch.float32).sum(dim=(1, 2)),
        "empty_code_ratio": empty.to(torch.float32).mean(dim=(1, 2)),
        "mean_group_entropy_bits": entropy.mean(dim=1),
        "centroid_norm_mean": centroid_norm.mean(dim=(1, 2)),
        "centroid_norm_std": centroid_norm.std(dim=(1, 2), unbiased=False),
    }


def _build_codebook_entry(
    key_kv_row: torch.Tensor,
    prompt_len: int,
    candidate_mask: torch.Tensor,
    normalize: str,
) -> dict:
    kv_heads, _cur_len, head_dim = key_kv_row.shape
    if head_dim % SELFINDEX_GROUP_SIZE != 0:
        raise ValueError(
            f"SelfIndex requires head_dim divisible by {SELFINDEX_GROUP_SIZE}, got {head_dim}"
        )
    prompt_keys = key_kv_row[:, :prompt_len, :].to(torch.float32)
    if normalize == "mean":
        center = prompt_keys.mean(dim=1, keepdim=True)
    elif normalize == "none":
        center = torch.zeros(
            (kv_heads, 1, head_dim),
            dtype=torch.float32,
            device=prompt_keys.device,
        )
    else:
        center = prompt_keys.median(dim=1, keepdim=True).values

    normalized = prompt_keys - center
    groups = head_dim // SELFINDEX_GROUP_SIZE
    subvectors = normalized.reshape(kv_heads, prompt_len, groups, SELFINDEX_GROUP_SIZE)
    codes = _selfindex_sign_code(subvectors)
    subvectors_by_group = subvectors.permute(0, 2, 1, 3).contiguous()
    codes_by_group = codes.permute(0, 2, 1).contiguous()
    mask_by_group = candidate_mask[:, None, :].expand(-1, groups, -1).to(torch.float32)

    codebook = torch.zeros(
        (kv_heads, groups, SELFINDEX_CODEBOOK_SIZE, SELFINDEX_GROUP_SIZE),
        dtype=torch.float32,
        device=key_kv_row.device,
    )
    counts = torch.zeros(
        (kv_heads, groups, SELFINDEX_CODEBOOK_SIZE),
        dtype=torch.float32,
        device=key_kv_row.device,
    )
    scatter_index = codes_by_group.unsqueeze(-1).expand(-1, -1, -1, SELFINDEX_GROUP_SIZE)
    codebook.scatter_add_(2, scatter_index, subvectors_by_group * mask_by_group.unsqueeze(-1))
    counts.scatter_add_(2, codes_by_group, mask_by_group)
    codebook = codebook / counts.clamp_min(1.0).unsqueeze(-1)

    return {
        "codes_by_group": codes_by_group.to(torch.uint8),
        "codebook": codebook,
        "candidate_mask": candidate_mask,
        "stats": _codebook_stats(counts, codebook, candidate_mask),
        "normalize": normalize,
    }


def _score_from_codebook(entry: dict, query_kv_row: torch.Tensor, cur_len: int, prompt_len: int) -> torch.Tensor:
    kv_heads, head_dim = query_kv_row.shape
    groups = head_dim // SELFINDEX_GROUP_SIZE
    query_groups = query_kv_row.to(torch.float32).reshape(kv_heads, groups, SELFINDEX_GROUP_SIZE)
    codebook = entry["codebook"]
    lut = (codebook * query_groups[:, :, None, :]).sum(dim=-1)
    codes_by_group = entry["codes_by_group"].to(torch.long)
    prompt_scores = torch.gather(lut, 2, codes_by_group).sum(dim=1) / math.sqrt(head_dim)
    scores = torch.zeros(
        (kv_heads, cur_len),
        dtype=torch.float32,
        device=query_kv_row.device,
    )
    scores[:, :prompt_len] = prompt_scores
    return scores


def _true_fixed_prompt_mask(
    key_kv_row: torch.Tensor,
    query_kv_row: torch.Tensor,
    prompt_len: int,
    normalize: str,
    full_tokens: int,
) -> torch.Tensor:
    kv_heads, _cur_len, head_dim = key_kv_row.shape
    if prompt_len <= 0 or full_tokens <= 0:
        return torch.zeros((kv_heads, prompt_len), dtype=torch.bool, device=key_kv_row.device)

    prompt_keys = key_kv_row[:, :prompt_len, :].to(torch.float32)
    if normalize == "mean":
        center = prompt_keys.mean(dim=1, keepdim=True)
    elif normalize == "none":
        center = torch.zeros(
            (kv_heads, 1, head_dim),
            dtype=torch.float32,
            device=prompt_keys.device,
        )
    else:
        center = prompt_keys.median(dim=1, keepdim=True).values

    centered = prompt_keys - center
    scores = (centered * query_kv_row[:, None, :].to(torch.float32)).sum(dim=-1) / math.sqrt(head_dim)
    top_count = min(int(full_tokens), int(prompt_len))
    top_idx = torch.topk(scores, k=top_count, dim=-1).indices
    fixed = torch.zeros((kv_heads, prompt_len), dtype=torch.bool, device=key_kv_row.device)
    fixed.scatter_(1, top_idx, True)
    return fixed


def _signexp_fixed_prompt_mask(kv_heads: int, prompt_len: int, device: torch.device) -> torch.Tensor:
    fixed = torch.zeros((kv_heads, prompt_len), dtype=torch.bool, device=device)
    sink = min(4, int(prompt_len))
    if sink > 0:
        fixed[:, :sink] = True
    return fixed


def _get_or_build_entry(
    *,
    full_attn_cache,
    policy: str,
    layer_idx: int,
    bdx: int,
    key_kv_row: torch.Tensor,
    query_kv_row: torch.Tensor,
    prompt_len: int,
    config: dict,
) -> dict:
    normalize = str(config.get("selfindex_normalize", "median")).lower()
    full_tokens = int(config.get("selfindex_full_precision_tokens", SELFINDEX_SOURCE_FULL_TOKENS))
    key = (
        str(policy),
        int(layer_idx),
        int(bdx),
        int(prompt_len),
        int(key_kv_row.shape[0]),
        int(key_kv_row.shape[-1]),
        str(key_kv_row.device),
    )
    cache = _cache_for(full_attn_cache)
    entry = cache.get(key)
    if entry is not None:
        return entry

    kv_heads = int(key_kv_row.shape[0])
    if policy == "true_fixed":
        fixed_prompt_mask = _true_fixed_prompt_mask(
            key_kv_row=key_kv_row,
            query_kv_row=query_kv_row,
            prompt_len=prompt_len,
            normalize=normalize,
            full_tokens=full_tokens,
        )
        fixed_rule = "selfindex_source_top64_by_centered_exact_score"
    elif policy == "signexp_fixed":
        fixed_prompt_mask = _signexp_fixed_prompt_mask(kv_heads, prompt_len, key_kv_row.device)
        fixed_rule = "signexp_sink4_fixed"
    else:
        raise ValueError(f"Unsupported SelfIndex fixed policy: {policy}")

    candidate_mask = torch.ones((kv_heads, prompt_len), dtype=torch.bool, device=key_kv_row.device)
    candidate_mask &= ~fixed_prompt_mask
    codebook_entry = _build_codebook_entry(
        key_kv_row=key_kv_row,
        prompt_len=prompt_len,
        candidate_mask=candidate_mask,
        normalize=normalize,
    )
    entry = {
        **codebook_entry,
        "fixed_prompt_mask": fixed_prompt_mask,
        "fixed_rule": fixed_rule,
        "full_precision_tokens": int(full_tokens if policy == "true_fixed" else 0),
        "policy": policy,
    }
    cache[key] = entry
    return entry


def _expand_kv_mask_to_heads(mask_kv: torch.Tensor, n_rep: int) -> torch.Tensor:
    kv_heads, cur_len = mask_kv.shape
    return mask_kv[:, None, :].expand(kv_heads, n_rep, cur_len).reshape(kv_heads * n_rep, cur_len)


def _record_selfindex_visible_audit(
    *,
    full_attn_cache,
    attn_scores: torch.Tensor,
    algorithm_scores_kv: torch.Tensor,
    selected_mask_kv: torch.Tensor,
    fixed_mask_kv: torch.Tensor,
    entry: dict,
    layer_idx: int,
    prompt_len: int,
    generated_count: int,
    retrieval_tokens: int,
    static_compensation: int,
    target_visible_count: int,
    n_rep: int,
    score_note: str,
) -> None:
    recorder = getattr(full_attn_cache, "visible_audit_recorder", None)
    step_idx = max(0, int(generated_count) - 1)
    if recorder is None or not recorder.wants_step(step_idx):
        return

    with torch.no_grad():
        probs = F.softmax(attn_scores[0, :, 0].to(torch.float32), dim=-1)
        num_heads = probs.shape[0]
        cur_len = probs.shape[-1]
        prompt_len = max(0, min(int(prompt_len), int(cur_len)))
        stats = entry["stats"]
        fixed_prompt_mask = entry["fixed_prompt_mask"]
        candidate_mask = entry["candidate_mask"]
        for head_idx in range(num_heads):
            kv_head_idx = int(head_idx // n_rep)
            token_ids = torch.nonzero(selected_mask_kv[kv_head_idx], as_tuple=False).squeeze(-1)
            if token_ids.numel() == 0:
                continue
            token_ids, _ = torch.sort(token_ids)
            token_list = [int(x) for x in token_ids.detach().cpu().tolist()]
            token_types = []
            for token_id in token_list:
                if token_id >= prompt_len:
                    token_types.append("generated")
                elif bool(fixed_prompt_mask[kv_head_idx, token_id].item()):
                    if entry["policy"] == "true_fixed":
                        token_types.append("selfindex_full64")
                    elif token_id < 4:
                        token_types.append("sink")
                    else:
                        token_types.append("fixed")
                else:
                    token_types.append("selfindex_lut")

            weights = probs[head_idx].index_select(0, token_ids)
            selected_algo_scores = algorithm_scores_kv[kv_head_idx].index_select(0, token_ids)
            selected_algo_share = F.softmax(selected_algo_scores, dim=0, dtype=torch.float32)
            selected_softmax_mass = float(weights.sum().item())
            prompt_visible_count = int((token_ids < prompt_len).sum().item())
            gen_visible_count = int((token_ids >= prompt_len).sum().item())
            fixed_keep_count = int(fixed_mask_kv[kv_head_idx].sum().item())
            dynamic_count = int(token_ids.numel()) - fixed_keep_count
            gen_softmax_mass = float(probs[head_idx, prompt_len:].sum().item())

            exact_topk_prompt_mass = 0.0
            hit_prompt_rate = None
            if prompt_visible_count > 0 and prompt_len > 0:
                prompt_selected = selected_mask_kv[kv_head_idx, :prompt_len]
                topk_idx = torch.topk(
                    attn_scores[0, head_idx, 0, :prompt_len],
                    k=min(prompt_visible_count, prompt_len),
                    dim=-1,
                ).indices
                hits = prompt_selected.index_select(0, topk_idx)
                hit_prompt_rate = float(hits.to(torch.float32).sum().item()) / float(prompt_visible_count)
                exact_topk_prompt_mass = float(
                    probs[head_idx, :prompt_len].index_select(0, topk_idx).sum().item()
                )
            denom_with_gen = prompt_visible_count + gen_visible_count
            hit_rate_with_gen = (
                ((hit_prompt_rate or 0.0) * prompt_visible_count + gen_visible_count) / denom_with_gen
                if denom_with_gen > 0
                else 0.0
            )

            recorder.record(
                method_family="selfindex_fullkv_selector",
                decode_step=step_idx,
                layer_idx=layer_idx,
                group_idx=int(head_idx),
                kv_head_idx=kv_head_idx,
                head_start=int(kv_head_idx * n_rep),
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
                    "gen_visible_count": gen_visible_count,
                    "fixed_keep_count": fixed_keep_count,
                    "dynamic_retrieval_count": dynamic_count,
                    "candidate_pool_tokens": int(candidate_mask[kv_head_idx].sum().item()),
                    "target_visible_count": int(target_visible_count),
                    "retrieval_tokens": int(retrieval_tokens),
                    "static_compensation": int(static_compensation),
                    "selection_granularity": "kv_head_after_query_head_mean",
                    "selfindex_policy": entry["policy"],
                    "selfindex_fixed_rule": entry["fixed_rule"],
                    "selfindex_group_size": SELFINDEX_GROUP_SIZE,
                    "selfindex_codebook_size": SELFINDEX_CODEBOOK_SIZE,
                    "selfindex_normalize": entry["normalize"],
                    "selfindex_attention_uses_full_kv": True,
                    "codebook_candidate_tokens": float(stats["candidate_tokens"][kv_head_idx].item()),
                    "codebook_empty_code_count": float(stats["empty_code_count"][kv_head_idx].item()),
                    "codebook_empty_code_ratio": float(stats["empty_code_ratio"][kv_head_idx].item()),
                    "codebook_mean_group_entropy_bits": float(stats["mean_group_entropy_bits"][kv_head_idx].item()),
                    "codebook_centroid_norm_mean": float(stats["centroid_norm_mean"][kv_head_idx].item()),
                    "codebook_centroid_norm_std": float(stats["centroid_norm_std"][kv_head_idx].item()),
                    "selected_token_algorithm_scores_mean": selected_algo_scores.detach().cpu().tolist(),
                    "selected_token_algorithm_score_share": selected_algo_share.detach().cpu().tolist(),
                    "algorithm_score_note": (
                        "Self-Indexing sign-code VQ LUT score; selected K/V are gathered "
                        "from original full-precision cache, not from compressed K/V."
                    ),
                },
            )


def _selfindex_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    config,
    policy: str,
):
    valid_len = (
        full_attn_cache.valid_length
        if layer_idx == full_attn_cache.layer_num - 1
        else full_attn_cache.valid_length + 1
    )
    max_valid_len = int(valid_len.max().item()) if torch.is_tensor(valid_len) else int(valid_len)
    retrieval_ratio = float(config.get("retrieval_budget", 0.018))
    prompt_lengths_for_fallback = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths_for_fallback is not None and bool(config.get("retro_default_budget_match", False)):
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

    query_heads = query_states.transpose(1, 2).contiguous()
    key_kv = key_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()
    value_kv = value_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()

    bsz, num_heads, _seq_len, head_dim = query_heads.shape
    num_kv_heads = key_kv.shape[1]
    n_rep = num_heads // num_kv_heads
    query_kv = query_heads.reshape(bsz, num_kv_heads, n_rep, 1, head_dim).mean(dim=2)
    key_heads = _repeat_kv(key_kv, n_rep)
    value_heads = _repeat_kv(value_kv, n_rep)
    attn_scores = torch.matmul(query_heads, key_heads.transpose(2, 3)) / math.sqrt(head_dim)

    prompt_lengths = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths is None:
        prompt_lengths = torch.full(
            (bsz,), max_valid_len, dtype=torch.int32, device=query_heads.device
        )
    prompt_lengths = prompt_lengths.to(query_heads.device)
    valid_len = valid_len.to(query_heads.device) if torch.is_tensor(valid_len) else torch.full(
        (bsz,), int(valid_len), dtype=torch.int32, device=query_heads.device
    )

    min_value = torch.tensor(
        torch.finfo(attn_scores.dtype).min,
        dtype=attn_scores.dtype,
        device=attn_scores.device,
    )
    output_rows = []
    gen_keep = int(config.get("gen_keep", 1024))

    for bdx in range(bsz):
        cur_len = int(valid_len[bdx].item())
        prompt_len = max(0, min(int(prompt_lengths[bdx].item()), cur_len))
        gen_count = max(0, cur_len - prompt_len)
        retrieval_tokens, effective_budget, static_compensation, gen_visible_tokens, budget_components = (
            _budget_components(config, prompt_len, cur_len)
        )
        target_visible = min(int(effective_budget), cur_len)
        if target_visible >= cur_len:
            cur_probs = F.softmax(
                attn_scores[bdx : bdx + 1, :, :, :cur_len],
                dim=-1,
                dtype=torch.float32,
            ).to(query_heads.dtype)
            output_rows.append(torch.matmul(cur_probs, value_heads[bdx : bdx + 1, :, :cur_len, :]))
            continue

        entry = _get_or_build_entry(
            full_attn_cache=full_attn_cache,
            policy=policy,
            layer_idx=layer_idx,
            bdx=bdx,
            key_kv_row=key_kv[bdx, :, :cur_len, :],
            query_kv_row=query_kv[bdx, :, 0, :],
            prompt_len=prompt_len,
            config=config,
        )
        raw_scores_kv = _score_from_codebook(
            entry=entry,
            query_kv_row=query_kv[bdx, :, 0, :],
            cur_len=cur_len,
            prompt_len=prompt_len,
        )
        selection_scores_kv = raw_scores_kv.clone()
        selection_scores_kv[:, :prompt_len] = selection_scores_kv[:, :prompt_len].masked_fill(
            ~entry["candidate_mask"],
            torch.finfo(selection_scores_kv.dtype).min,
        )
        if cur_len > prompt_len:
            selection_scores_kv[:, prompt_len:cur_len] = torch.finfo(selection_scores_kv.dtype).min

        selected_mask_kv = torch.zeros(
            (num_kv_heads, cur_len),
            dtype=torch.bool,
            device=query_heads.device,
        )
        fixed_mask_kv = torch.zeros_like(selected_mask_kv)
        fixed_mask_kv[:, :prompt_len] = entry["fixed_prompt_mask"]
        keep_gen = min(gen_keep, gen_count)
        if keep_gen > 0:
            gen_start = cur_len - keep_gen
            fixed_mask_kv[:, gen_start:cur_len] = True
        selected_mask_kv |= fixed_mask_kv

        for kv_head_idx in range(num_kv_heads):
            fixed_count = int(fixed_mask_kv[kv_head_idx].sum().item())
            remaining_k = max(0, target_visible - fixed_count)
            if remaining_k <= 0:
                continue
            scores_for_topk = selection_scores_kv[kv_head_idx]
            valid_candidates = int(entry["candidate_mask"][kv_head_idx].sum().item())
            remaining_k = min(remaining_k, valid_candidates)
            if remaining_k > 0:
                top_idx = torch.topk(scores_for_topk, k=remaining_k, dim=-1).indices
                selected_mask_kv[kv_head_idx].scatter_(0, top_idx, True)

        selected_mask_heads = _expand_kv_mask_to_heads(selected_mask_kv, n_rep)
        _record_selfindex_visible_audit(
            full_attn_cache=full_attn_cache,
            attn_scores=attn_scores[bdx : bdx + 1, :, :, :cur_len],
            algorithm_scores_kv=raw_scores_kv,
            selected_mask_kv=selected_mask_kv,
            fixed_mask_kv=fixed_mask_kv,
            entry=entry,
            layer_idx=layer_idx,
            prompt_len=prompt_len,
            generated_count=gen_count,
            retrieval_tokens=retrieval_tokens,
            static_compensation=static_compensation,
            target_visible_count=target_visible,
            n_rep=n_rep,
            score_note=(
                "SelfIndex codebook/LUT selector with original full K/V attention; "
                f"policy={policy}; visible budget matched to SignExp sink4-comp reference"
                + (
                    f"; retro_default extra={int(budget_components['extra_unindexed_tokens'])} "
                    f"retrieval={int(budget_components['retrieval_tokens'])}"
                    if budget_components is not None
                    else ""
                )
            ),
        )

        cur_attn = attn_scores[bdx : bdx + 1, :, :, :cur_len].clone()
        cur_attn[~selected_mask_heads.unsqueeze(0).unsqueeze(2)] = min_value
        cur_probs = F.softmax(cur_attn, dim=-1, dtype=torch.float32).to(query_heads.dtype)
        output_rows.append(torch.matmul(cur_probs, value_heads[bdx : bdx + 1, :, :cur_len, :]))

    return torch.cat(output_rows, dim=0).transpose(1, 2).contiguous()


def selfindex_longbench_true_fixed_fullkv_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    config,
):
    return _selfindex_decode_attn(
        query_states,
        key_states,
        value_states,
        layer_idx,
        full_attn_cache,
        config,
        policy="true_fixed",
    )


def selfindex_signexp_fixed_fullkv_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    config,
):
    return _selfindex_decode_attn(
        query_states,
        key_states,
        value_states,
        layer_idx,
        full_attn_cache,
        config,
        policy="signexp_fixed",
    )
