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


def _pm1_sign(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


def _budget_components(config: dict, prompt_len: int, cur_len: int) -> tuple[list[int], int, int, int, int, dict | None]:
    retrieval_ratio = float(config.get("retrieval_budget", 0.018))
    gen_keep = int(config.get("gen_keep", 1024))
    preserve_mode = str(config.get("preserve_mode", "retro_sink4_comp_gen"))
    if bool(config.get("retro_default_budget_match", False)):
        (
            forced_indices,
            effective_budget,
            static_compensation,
            gen_visible_tokens,
            prompt_forced_tokens,
            components,
        ) = _signexpglobal_retro_default_forced_indices_and_budget(
            prompt_len=prompt_len,
            cur_len=cur_len,
            retrieval_budget=retrieval_ratio,
            preserve_mode=preserve_mode,
        )
        return (
            forced_indices,
            effective_budget,
            static_compensation,
            gen_visible_tokens,
            prompt_forced_tokens,
            components,
        )

    retrieval_tokens = _retro_retrieval_budget_tokens(prompt_len, retrieval_ratio)
    (
        forced_indices,
        effective_budget,
        static_compensation,
        gen_visible_tokens,
        prompt_forced_tokens,
    ) = _signexpglobal_forced_indices_and_budget(
        prompt_len=prompt_len,
        cur_len=cur_len,
        retrieval_tokens=retrieval_tokens,
        gen_keep=gen_keep,
        preserve_mode=preserve_mode,
    )
    return (
        forced_indices,
        effective_budget,
        static_compensation,
        gen_visible_tokens,
        prompt_forced_tokens,
        None,
    )


def _center_for_keys(key_row: torch.Tensor, prompt_len: int, centering: str) -> torch.Tensor:
    prompt_keys = key_row[:, :prompt_len, :].to(torch.float32)
    if centering == "mean":
        return prompt_keys.mean(dim=1, keepdim=True)
    if centering == "median":
        return prompt_keys.median(dim=1, keepdim=True).values
    return torch.zeros(
        (key_row.shape[0], 1, key_row.shape[-1]),
        dtype=torch.float32,
        device=key_row.device,
    )


def _center_for_keys_cached(
    *,
    full_attn_cache,
    key_row: torch.Tensor,
    prompt_len: int,
    centering: str,
    layer_idx: int,
    batch_idx: int,
    force_refresh: bool,
) -> torch.Tensor:
    if centering == "none":
        return _center_for_keys(key_row, prompt_len, centering)

    cache = getattr(full_attn_cache, "_phase2c24_centered_signonly_center_cache", None)
    if cache is None:
        cache = {}
        setattr(full_attn_cache, "_phase2c24_centered_signonly_center_cache", cache)

    cache_key = (str(centering), int(layer_idx), int(batch_idx))
    expected_meta = (
        int(prompt_len),
        int(key_row.shape[0]),
        int(key_row.shape[-1]),
        str(key_row.device),
    )
    if not force_refresh:
        cached = cache.get(cache_key)
        if cached is not None:
            cached_meta, cached_center = cached
            if cached_meta == expected_meta:
                return cached_center

    center = _center_for_keys(key_row, prompt_len, centering)
    cache[cache_key] = (expected_meta, center)
    return center


def _token_type(token_id: int, prompt_len: int, forced_set: set[int], centering: str) -> str:
    token_id = int(token_id)
    if token_id >= int(prompt_len):
        return "generated"
    if token_id in forced_set:
        if token_id < 4:
            return "sink"
        return "fixed"
    if centering == "mean":
        return "signonly_mean_centered"
    if centering == "median":
        return "signonly_median_centered"
    return "signonly"


def _record_centered_signonly_visible_audit(
    *,
    full_attn_cache,
    attn_scores: torch.Tensor,
    algorithm_scores: torch.Tensor,
    selected_mask: torch.Tensor,
    layer_idx: int,
    prompt_len: int,
    generated_count: int,
    forced_indices: list[int],
    centering: str,
    fixed_keep_count: int,
    dynamic_retrieval_count: int,
    target_visible_count: int,
    score_note: str,
) -> None:
    recorder = getattr(full_attn_cache, "visible_audit_recorder", None)
    step_idx = max(0, int(generated_count) - 1)
    if recorder is None or not recorder.wants_step(step_idx):
        return

    with torch.no_grad():
        probs = F.softmax(attn_scores[0, :, 0].to(torch.float32), dim=-1)
        algo_scores = algorithm_scores.to(torch.float32)
        prompt_len = max(0, min(int(prompt_len), int(probs.shape[-1])))
        forced_set = {int(x) for x in forced_indices}
        for head_idx in range(probs.shape[0]):
            mask = selected_mask[head_idx].to(torch.bool)
            token_ids = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            if token_ids.numel() == 0:
                continue
            token_ids, _ = torch.sort(token_ids)
            token_list = [int(x) for x in token_ids.detach().cpu().tolist()]
            token_types = [_token_type(x, prompt_len, forced_set, centering) for x in token_list]
            weights = probs[head_idx].index_select(0, token_ids)
            selected_algo_scores = algo_scores[head_idx].index_select(0, token_ids)
            selected_algo_share = F.softmax(selected_algo_scores, dim=0, dtype=torch.float32)
            prompt_visible_count = int((token_ids < prompt_len).sum().item())
            gen_visible_count = int((token_ids >= prompt_len).sum().item())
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
            denom_with_gen = prompt_visible_count + gen_visible_count
            hit_rate_with_gen = (
                ((hit_prompt_rate or 0.0) * prompt_visible_count + gen_visible_count) / denom_with_gen
                if denom_with_gen > 0
                else 0.0
            )
            recorder.record(
                method_family="centered_signonly",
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
                    "gen_visible_count": gen_visible_count,
                    "fixed_keep_count": int(fixed_keep_count),
                    "dynamic_retrieval_count": int(dynamic_retrieval_count),
                    "target_visible_count": int(target_visible_count),
                    "key_centering": "none" if centering == "none" else "selfindex",
                    "centering_statistic": centering,
                    "centering_scope": "per_layer_per_head_prompt_tokens_channelwise",
                    "query_transformed": "pm1_sign(query)",
                    "key_transformed": f"pm1_sign(key - {centering}_center)" if centering != "none" else "pm1_sign(key)",
                    "attention_uses_full_kv": True,
                    "selected_token_algorithm_scores_mean": selected_algo_scores.detach().cpu().tolist(),
                    "selected_token_algorithm_score_share": selected_algo_share.detach().cpu().tolist(),
                    "algorithm_score_note": "sign(query) dot sign(centered key); final attention gathers original full K/V",
                },
            )


def _centered_signonly_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    config,
    centering: str,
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

    query_states = query_states.transpose(1, 2).contiguous()
    key_states = key_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()
    value_states = value_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()

    num_heads = query_states.shape[1]
    num_kv_heads = key_states.shape[1]
    n_rep = num_heads // num_kv_heads
    key_states = _repeat_kv(key_states, n_rep)
    value_states = _repeat_kv(value_states, n_rep)
    head_dim = query_states.shape[-1]
    attn_scores = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(head_dim)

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

    min_value = torch.tensor(
        torch.finfo(attn_scores.dtype).min,
        dtype=attn_scores.dtype,
        device=attn_scores.device,
    )
    output_rows = []

    for bdx in range(bsz):
        cur_len = int(valid_len[bdx].item())
        prompt_len = max(0, min(int(prompt_lengths[bdx].item()), cur_len))
        gen_count = max(0, cur_len - prompt_len)
        (
            forced_indices,
            effective_budget,
            static_compensation,
            gen_visible_tokens,
            _prompt_forced_tokens,
            budget_components,
        ) = _budget_components(config, prompt_len, cur_len)
        target_visible = min(int(effective_budget), cur_len)
        if target_visible >= cur_len:
            cur_probs = F.softmax(
                attn_scores[bdx : bdx + 1, :, :, :cur_len],
                dim=-1,
                dtype=torch.float32,
            ).to(query_states.dtype)
            output_rows.append(torch.matmul(cur_probs, value_states[bdx : bdx + 1, :, :cur_len, :]))
            continue

        key_row = key_states[bdx, :, :cur_len, :]
        center = _center_for_keys_cached(
            full_attn_cache=full_attn_cache,
            key_row=key_row,
            prompt_len=prompt_len,
            centering=centering,
            layer_idx=layer_idx,
            batch_idx=bdx,
            force_refresh=(gen_count <= 1),
        )
        key_prompt_sign = _pm1_sign(key_row[:, :prompt_len, :].to(torch.float32) - center).to(query_states.dtype)
        query_sign = _pm1_sign(query_states[bdx, :, 0, :].to(torch.float32)).to(query_states.dtype)
        prompt_scores = torch.matmul(
            query_sign.unsqueeze(1),
            key_prompt_sign.transpose(1, 2),
        ).squeeze(1) / math.sqrt(head_dim)
        algorithm_scores = torch.full(
            (num_heads, cur_len),
            torch.finfo(torch.float32).min,
            dtype=torch.float32,
            device=query_states.device,
        )
        algorithm_scores[:, :prompt_len] = prompt_scores.to(torch.float32)

        selected_mask = torch.zeros((num_heads, cur_len), dtype=torch.bool, device=query_states.device)
        forced = [int(x) for x in forced_indices if 0 <= int(x) < cur_len]
        if forced:
            selected_mask[:, forced] = True
            forced_tensor = torch.tensor(forced, dtype=torch.long, device=query_states.device)
            algorithm_scores[:, forced_tensor] = torch.finfo(torch.float32).min

        remaining_k = max(0, target_visible - len(forced))
        dynamic_count = remaining_k
        if remaining_k > 0 and prompt_len > len(forced):
            remaining_k = min(remaining_k, prompt_len - len([x for x in forced if x < prompt_len]))
            top_idx = torch.topk(algorithm_scores[:, :prompt_len], k=remaining_k, dim=-1).indices
            selected_mask.scatter_(1, top_idx, True)

        raw_algorithm_scores = torch.full(
            (num_heads, cur_len),
            0.0,
            dtype=torch.float32,
            device=query_states.device,
        )
        raw_algorithm_scores[:, :prompt_len] = prompt_scores.to(torch.float32)
        _record_centered_signonly_visible_audit(
            full_attn_cache=full_attn_cache,
            attn_scores=attn_scores[bdx : bdx + 1, :, :, :cur_len],
            algorithm_scores=raw_algorithm_scores,
            selected_mask=selected_mask,
            layer_idx=layer_idx,
            prompt_len=prompt_len,
            generated_count=gen_count,
            forced_indices=forced_indices,
            centering=centering,
            fixed_keep_count=len(forced),
            dynamic_retrieval_count=dynamic_count,
            target_visible_count=target_visible,
            score_note=(
                f"centered sign-only selector centering={centering}; "
                "sign(query) dot sign(centered key); full K/V attention"
                + (
                    f"; retro_default extra={int(budget_components['extra_unindexed_tokens'])} "
                    f"retrieval={int(budget_components['retrieval_tokens'])}"
                    if budget_components is not None
                    else f"; retrieval_tokens={_retro_retrieval_budget_tokens(prompt_len, retrieval_ratio)} "
                    f"static_compensation={static_compensation} gen_visible={gen_visible_tokens}"
                )
            ),
        )

        cur_attn = attn_scores[bdx : bdx + 1, :, :, :cur_len].clone()
        cur_attn[~selected_mask.unsqueeze(0).unsqueeze(2)] = min_value
        cur_probs = F.softmax(cur_attn, dim=-1, dtype=torch.float32).to(query_states.dtype)
        output_rows.append(torch.matmul(cur_probs, value_states[bdx : bdx + 1, :, :cur_len, :]))

    return torch.cat(output_rows, dim=0).transpose(1, 2).contiguous()


def signonly_fullkv_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    config,
):
    return _centered_signonly_decode_attn(
        query_states,
        key_states,
        value_states,
        layer_idx,
        full_attn_cache,
        config,
        centering="none",
    )


def signonly_selfindex_paper_mean_centered_fullkv_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    config,
):
    return _centered_signonly_decode_attn(
        query_states,
        key_states,
        value_states,
        layer_idx,
        full_attn_cache,
        config,
        centering="mean",
    )


def signonly_selfindex_source_median_centered_fullkv_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    config,
):
    return _centered_signonly_decode_attn(
        query_states,
        key_states,
        value_states,
        layer_idx,
        full_attn_cache,
        config,
        centering="median",
    )
