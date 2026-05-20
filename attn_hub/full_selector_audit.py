from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def _truncate_fp16_keep_topn(x: torch.Tensor, keep_bits: int) -> torch.Tensor:
    if keep_bits < 1 or keep_bits > 6:
        raise ValueError(f"signexp keep_bits must be in [1, 6], got {keep_bits}")
    x16 = x.to(torch.float16)
    bits = x16.view(torch.int16).to(torch.int32) & 0xFFFF
    mask = ((1 << keep_bits) - 1) << (16 - keep_bits)
    masked = bits & mask
    return masked.to(torch.int16).view(torch.float16).to(x.dtype)


def _page_scores(query: torch.Tensor, key: torch.Tensor, prompt_len: int, chunk_size: int) -> torch.Tensor:
    if prompt_len <= 0:
        return torch.empty(
            (query.shape[0], query.shape[1], query.shape[2], 0),
            device=query.device,
            dtype=torch.float32,
        )
    prompt_key = key[:, :, :prompt_len, :]
    sign = torch.where(query > 0, 1.0, -1.0).to(query.dtype)
    max_key = prompt_key * sign
    positive_query = query * sign

    seq_length = max_key.shape[-2]
    padding_length = chunk_size - ((seq_length - 1) % chunk_size + 1)
    if padding_length > 0:
        pad = torch.full(
            (max_key.shape[0], max_key.shape[1], padding_length, max_key.shape[3]),
            torch.finfo(max_key.dtype).min,
            device=max_key.device,
            dtype=max_key.dtype,
        )
        max_key = torch.cat([max_key, pad], dim=-2)

    page_key = max_key.reshape(
        max_key.shape[0],
        max_key.shape[1],
        max_key.shape[2] // chunk_size,
        chunk_size,
        max_key.shape[3],
    ).amax(dim=-2)
    return torch.matmul(positive_query.float(), page_key.transpose(2, 3).float())


def _record_selected_mask(
    *,
    recorder,
    method_family: str,
    decode_step: int,
    layer_idx: int,
    probs: torch.Tensor,
    selected_mask: torch.Tensor,
    prompt_len: int,
    generated_count: int,
    score_note: str,
    full_scores: torch.Tensor | None = None,
    extra_metrics: dict | None = None,
) -> None:
    if recorder is None or not recorder.wants_step(decode_step):
        return
    prompt_len = max(0, min(int(prompt_len), int(probs.shape[-1])))
    cur_len = int(probs.shape[-1])
    sink_end = min(4, prompt_len)
    non_sink_start = min(4, prompt_len)
    for head_idx in range(probs.shape[0]):
        mask = selected_mask[head_idx].to(torch.bool)
        weights = probs[head_idx]
        sink_mask = mask[:sink_end]
        non_sink_mask = mask[non_sink_start:prompt_len] if prompt_len > non_sink_start else mask[:0]
        gen_mask = mask[prompt_len:cur_len] if cur_len > prompt_len else mask[:0]
        sink4_mass = float(weights[:sink_end][sink_mask].sum().item()) if sink_end > 0 else 0.0
        selected_non_sink_prompt_mass = (
            float(weights[non_sink_start:prompt_len][non_sink_mask].sum().item())
            if prompt_len > non_sink_start
            else 0.0
        )
        gen_mass = float(weights[prompt_len:cur_len][gen_mask].sum().item()) if cur_len > prompt_len else 0.0
        sink4_count = int(sink_mask.sum().item()) if sink_end > 0 else 0
        selected_non_sink_prompt_count = int(non_sink_mask.sum().item()) if prompt_len > non_sink_start else 0
        gen_visible_count = int(gen_mask.sum().item()) if cur_len > prompt_len else 0
        prompt_visible_count = sink4_count + selected_non_sink_prompt_count
        prompt_visible_mass = sink4_mass + selected_non_sink_prompt_mass
        total_visible_mass = prompt_visible_mass + gen_mass
        metrics = {} if extra_metrics is None else dict(extra_metrics)
        if full_scores is not None:
            ref_k = min(int(prompt_visible_count), prompt_len)
            fixed_sink_k = min(sink_end, ref_k)
            dynamic_indices = torch.arange(
                non_sink_start,
                prompt_len,
                dtype=torch.long,
                device=probs.device,
            )
            dynamic_ref_k = min(
                max(0, ref_k - fixed_sink_k),
                int(dynamic_indices.numel()),
            )
            fixed_sink_idx = torch.arange(
                fixed_sink_k,
                dtype=torch.long,
                device=probs.device,
            )
            if dynamic_ref_k > 0:
                dynamic_scores = full_scores[head_idx].index_select(0, dynamic_indices)
                dynamic_local = torch.topk(dynamic_scores, k=dynamic_ref_k, dim=-1).indices
                exact_dynamic_idx = dynamic_indices.index_select(0, dynamic_local)
                exact_idx = torch.cat([fixed_sink_idx, exact_dynamic_idx], dim=0)
            else:
                exact_dynamic_idx = dynamic_indices.new_empty((0,))
                exact_idx = fixed_sink_idx

            if ref_k > 0 and exact_idx.numel() > 0:
                exact_set_mask = torch.zeros(cur_len, dtype=torch.bool, device=probs.device)
                exact_set_mask.index_fill_(0, exact_idx, True)
                candidate_prompt_mask = torch.zeros(cur_len, dtype=torch.bool, device=probs.device)
                if prompt_len > 0:
                    candidate_prompt_mask[:prompt_len] = mask[:prompt_len]
                hit_mask = candidate_prompt_mask & exact_set_mask
                hits = int(hit_mask.sum().item())
                exact_topk_mass = float(weights.index_select(0, exact_idx).sum().item())
                recovered_exact_topk_mass = float(weights[hit_mask].sum().item()) if hits > 0 else 0.0
                exact_top1 = exact_dynamic_idx[:1]
                exact_top8 = exact_dynamic_idx[: min(8, exact_dynamic_idx.numel())]
                exact_top32 = exact_dynamic_idx[: min(32, exact_dynamic_idx.numel())]
                metrics.update(
                    {
                        "ref_k": float(ref_k),
                        "candidate_k": float(prompt_visible_count),
                        "hits": float(hits),
                        "precision": float(hits) / float(prompt_visible_count)
                        if prompt_visible_count > 0
                        else 0.0,
                        "recall": float(hits) / float(ref_k) if ref_k > 0 else 0.0,
                        "exact_topk_mass": exact_topk_mass,
                        "recovered_exact_topk_mass": recovered_exact_topk_mass,
                        "missed_exact_topk_mass": max(
                            0.0,
                            exact_topk_mass - recovered_exact_topk_mass,
                        ),
                        "fixed_sink_k": float(fixed_sink_k),
                        "dynamic_ref_k": float(dynamic_ref_k),
                        "has_top1": 1.0 if exact_top1.numel() > 0 else 0.0,
                        "top1_missed": (
                            0.0
                            if exact_top1.numel() == 0
                            or bool(candidate_prompt_mask.index_select(0, exact_top1).all().item())
                            else 1.0
                        ),
                        "has_top8": 1.0 if exact_top8.numel() == 8 else 0.0,
                        "top8_any_missed": (
                            1.0
                            if exact_top8.numel() == 8
                            and not bool(candidate_prompt_mask.index_select(0, exact_top8).all().item())
                            else 0.0
                        ),
                        "has_top32": 1.0 if exact_top32.numel() == 32 else 0.0,
                        "top32_any_missed": (
                            1.0
                            if exact_top32.numel() == 32
                            and not bool(candidate_prompt_mask.index_select(0, exact_top32).all().item())
                            else 0.0
                        ),
                    }
                )
            else:
                metrics.update(
                    {
                        "ref_k": float(ref_k),
                        "candidate_k": float(prompt_visible_count),
                        "hits": 0.0,
                        "precision": 0.0,
                        "recall": 0.0,
                        "exact_topk_mass": 0.0,
                        "recovered_exact_topk_mass": 0.0,
                        "missed_exact_topk_mass": 0.0,
                        "fixed_sink_k": float(fixed_sink_k),
                        "dynamic_ref_k": float(dynamic_ref_k),
                        "has_top1": 0.0,
                        "top1_missed": 0.0,
                        "has_top8": 0.0,
                        "top8_any_missed": 0.0,
                        "has_top32": 0.0,
                        "top32_any_missed": 0.0,
                    }
                )
        metrics.update(
            {
                "visible_count": int(mask.sum().item()),
                "sink4_count": sink4_count,
                "gen_visible_count": gen_visible_count,
                "selected_non_sink_prompt_count": selected_non_sink_prompt_count,
                "prompt_visible_count": prompt_visible_count,
                "sink4_mass": sink4_mass,
                "gen_mass": gen_mass,
                "selected_non_sink_prompt_mass": selected_non_sink_prompt_mass,
                "prompt_visible_mass": prompt_visible_mass,
                "total_visible_mass": total_visible_mass,
                "selected_softmax_mass": total_visible_mass,
                "_precomputed_visible_split": True,
            }
        )
        recorder.record(
            method_family=method_family,
            decode_step=decode_step,
            layer_idx=layer_idx,
            group_idx=int(head_idx),
            kv_head_idx=int(head_idx),
            head_start=int(head_idx),
            visible_tokens=int(mask.sum().item()),
            selected_token_ids=[],
            selected_token_types=[],
            selected_token_weights_mean=[],
            generated_count=generated_count,
            retrieval_clusters=[],
            score_note=score_note,
            extra_metrics=metrics,
        )


def _topk_mask(
    scores: torch.Tensor,
    *,
    budget: int,
    forced_indices: list[int],
    score_limit: int,
    shared: bool,
) -> torch.Tensor:
    num_heads, cur_len = scores.shape
    budget = min(max(int(budget), 0), int(cur_len))
    selected_mask = torch.zeros((num_heads, cur_len), dtype=torch.bool, device=scores.device)
    forced = [int(x) for x in forced_indices if 0 <= int(x) < cur_len]
    if forced:
        selected_mask[:, torch.tensor(forced, dtype=torch.long, device=scores.device)] = True
    remaining_k = max(0, budget - len(forced))
    score_limit = max(0, min(int(score_limit), int(cur_len)))
    if remaining_k <= 0 or score_limit <= 0:
        return selected_mask
    scores_for_topk = scores[:, :score_limit].clone()
    forced_in_limit = [x for x in forced if x < score_limit]
    if forced_in_limit:
        scores_for_topk[:, torch.tensor(forced_in_limit, dtype=torch.long, device=scores.device)] = torch.finfo(scores_for_topk.dtype).min
    if shared:
        mean_scores = scores_for_topk.mean(dim=0)
        top_idx = torch.topk(mean_scores, k=min(remaining_k, score_limit), dim=-1).indices
        selected_mask[:, top_idx] = True
    else:
        top_idx = torch.topk(scores_for_topk, k=min(remaining_k, score_limit), dim=-1).indices
        selected_mask[:, :score_limit].scatter_(1, top_idx, True)
    return selected_mask


def _retro_approx_mask(
    *,
    full_scores: torch.Tensor,
    prompt_len: int,
    cur_len: int,
    retrieval_budget: float,
) -> tuple[torch.Tensor, dict]:
    from .signexpglobal_attn import _retro_default_budget_components, _tail_and_extra_indices

    components = _retro_default_budget_components(
        prompt_len=prompt_len,
        cur_len=cur_len,
        retrieval_budget=retrieval_budget,
    )
    if bool(components["is_full_fallback"]):
        return torch.ones_like(full_scores, dtype=torch.bool), dict(components)
    sink_ids = list(range(min(4, cur_len)))
    tail_ids, extra_ids = _tail_and_extra_indices(
        cur_len=cur_len,
        extra_unindexed_tokens=int(components["extra_unindexed_tokens"]),
    )
    forced = list(dict.fromkeys(sink_ids + tail_ids + extra_ids))
    selected_mask = _topk_mask(
        full_scores,
        budget=int(components["target_visible_count"]),
        forced_indices=forced,
        score_limit=cur_len,
        shared=False,
    )
    out = dict(components)
    out["approx_selector"] = "forced sink4/tail64/extra plus per-head exact-topk for Retro retrieval budget"
    return selected_mask, out


def _exact_topk_mask(
    *,
    full_scores: torch.Tensor,
    prompt_len: int,
    cur_len: int,
    config: dict,
) -> tuple[torch.Tensor, dict]:
    from .signexpglobal_attn import (
        _retro_retrieval_budget_tokens,
        _retro_steady_prompt_static_count,
        _signexpglobal_retro_default_forced_indices_and_budget,
    )

    retrieval_ratio = float(config.get("retrieval_budget", 0.018))
    retro_default_budget_match = bool(config.get("retro_default_budget_match", False))
    generated_count = max(0, cur_len - prompt_len)
    if retro_default_budget_match:
        forced, effective_budget, _static, gen_visible_tokens, _, components = (
            _signexpglobal_retro_default_forced_indices_and_budget(
                prompt_len=prompt_len,
                cur_len=cur_len,
                retrieval_budget=retrieval_ratio,
                preserve_mode=str(config.get("preserve_mode", "retro_no_static_gen")),
            )
        )
        return _topk_mask(
            full_scores,
            budget=int(effective_budget),
            forced_indices=forced,
            score_limit=cur_len,
            shared=False,
        ), {
            "token_budget": int(effective_budget),
            "configured_gen_keep": int(gen_visible_tokens),
            "retro_default_budget_match": True,
            **dict(components),
        }

    gen_keep = int(config.get("gen_keep", 1024))
    keep_gen = min(gen_keep, generated_count)
    prompt_budget = _retro_retrieval_budget_tokens(prompt_len, retrieval_ratio)
    prompt_budget += _retro_steady_prompt_static_count(prompt_len)
    selected_mask = _topk_mask(
        full_scores,
        budget=min(prompt_len, int(prompt_budget)),
        forced_indices=[],
        score_limit=prompt_len,
        shared=False,
    )
    if keep_gen > 0:
        selected_mask[:, cur_len - keep_gen : cur_len] = True
    return selected_mask, {
        "token_budget": int(prompt_budget),
        "configured_gen_keep": int(keep_gen),
        "retro_default_budget_match": False,
    }


def _signexp_mask(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    prompt_len: int,
    cur_len: int,
    config: dict,
    per_head: bool,
) -> tuple[torch.Tensor, dict]:
    from .signexpglobal_attn import (
        _retro_retrieval_budget_tokens,
        _signexpglobal_forced_indices_and_budget,
        _signexpglobal_retro_default_forced_indices_and_budget,
    )

    retrieval_ratio = float(config.get("retrieval_budget", 0.018))
    preserve_mode = str(config.get("preserve_mode", "retro_sink4_comp_gen"))
    retro_default_budget_match = bool(config.get("retro_default_budget_match", False))
    gen_keep = int(config.get("gen_keep", 1024))
    signexp_key = _truncate_fp16_keep_topn(
        key[:, :cur_len, :],
        int(config.get("signexp_keep_bits", 2)),
    )
    signexp_scores = torch.matmul(
        query[:, 0, :].unsqueeze(1),
        signexp_key.transpose(1, 2),
    ).squeeze(1) / math.sqrt(query.shape[-1])
    if retro_default_budget_match:
        forced, effective_budget, _static, gen_visible_tokens, _, components = (
            _signexpglobal_retro_default_forced_indices_and_budget(
                prompt_len=prompt_len,
                cur_len=cur_len,
                retrieval_budget=retrieval_ratio,
                preserve_mode=preserve_mode,
            )
        )
        budget_extra = {
            "token_budget": int(effective_budget),
            "configured_gen_keep": int(gen_visible_tokens),
            "retro_default_budget_match": True,
            **dict(components),
        }
    else:
        retrieval_tokens = _retro_retrieval_budget_tokens(prompt_len, retrieval_ratio)
        forced, effective_budget, _static, gen_visible_tokens, _ = _signexpglobal_forced_indices_and_budget(
            prompt_len=prompt_len,
            cur_len=cur_len,
            retrieval_tokens=retrieval_tokens,
            gen_keep=gen_keep,
            preserve_mode=preserve_mode,
        )
        budget_extra = {
            "token_budget": int(effective_budget),
            "configured_gen_keep": int(gen_visible_tokens),
            "retro_default_budget_match": False,
        }
    return _topk_mask(
        signexp_scores,
        budget=int(effective_budget),
        forced_indices=forced,
        score_limit=cur_len,
        shared=not per_head,
    ), budget_extra


def _quest_mask(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    prompt_len: int,
    cur_len: int,
    layer_idx: int,
    config: dict,
) -> tuple[torch.Tensor, dict]:
    from .signexpglobal_attn import _retro_default_budget_components

    num_heads = query.shape[0]
    chunk_size = int(config.get("chunk_size", 16))
    full_layers = int(config.get("full_layers", 2))
    if int(layer_idx) < full_layers:
        return torch.ones((num_heads, cur_len), dtype=torch.bool, device=query.device), {
            "is_full_attention_layer": True,
            "chunk_size": chunk_size,
            "token_budget": int(cur_len),
        }
    retrieval_ratio = float(config.get("retrieval_budget", 0.018))
    retro_default_budget_match = bool(config.get("retro_default_budget_match", False))
    generated_count = max(0, cur_len - prompt_len)
    if retro_default_budget_match:
        components = _retro_default_budget_components(prompt_len, cur_len, retrieval_ratio)
        if bool(components["is_full_fallback"]):
            return torch.ones((num_heads, cur_len), dtype=torch.bool, device=query.device), {
                "is_full_fallback": True,
                "chunk_size": chunk_size,
                **dict(components),
            }
        keep_gen = min(generated_count, int(components["extra_unindexed_tokens"]))
        token_budget = int(components["target_visible_count"])
        prompt_token_budget = max(0, token_budget - keep_gen)
    else:
        gen_keep = int(config.get("gen_keep", 1024))
        keep_gen = min(gen_keep, generated_count)
        steady_equivalent = 64
        clustered_prompt = max(prompt_len - steady_equivalent, 0)
        if clustered_prompt <= 0:
            prompt_token_budget = min(prompt_len, steady_equivalent)
        else:
            n_centroids = clustered_prompt / float(chunk_size)
            nprobe = max(round(n_centroids * retrieval_ratio), 1)
            prompt_token_budget = min(prompt_len, int(steady_equivalent + nprobe * chunk_size))
        token_budget = prompt_token_budget + keep_gen
    num_pages = math.ceil(prompt_len / chunk_size) if prompt_len > 0 else 0
    if retro_default_budget_match:
        page_budget = (
            min(max(1, math.ceil(prompt_token_budget / chunk_size)), num_pages)
            if num_pages > 0 and prompt_token_budget > 0
            else 0
        )
    else:
        page_budget = min(max(3, token_budget // chunk_size), num_pages) if num_pages > 0 else 0
    last_page = ((prompt_len - 1) // chunk_size) if prompt_len > 0 else None
    page_scores = _page_scores(
        query.unsqueeze(0),
        key[:, :cur_len, :].unsqueeze(0),
        prompt_len,
        chunk_size,
    )[0, :, 0, :num_pages]
    selected_mask = torch.zeros((num_heads, cur_len), dtype=torch.bool, device=query.device)
    if token_budget >= cur_len:
        selected_mask[:, :cur_len] = True
    elif page_budget > 0:
        _, selected_pages = torch.topk(page_scores, k=page_budget, dim=-1)
        for head_idx in range(num_heads):
            for page_id in selected_pages[head_idx].detach().cpu().tolist():
                start = int(page_id) * chunk_size
                end = min(prompt_len, start + chunk_size)
                selected_mask[head_idx, start:end] = True
            if last_page is not None:
                selected_mask[head_idx, int(last_page) * chunk_size : prompt_len] = True
    if keep_gen > 0:
        selected_mask[:, cur_len - keep_gen : cur_len] = True
    return selected_mask, {
        "chunk_size": chunk_size,
        "token_budget": int(token_budget),
        "prompt_token_budget": int(prompt_token_budget),
        "keep_gen": int(keep_gen),
    }


def _full_probe_reference_mask(
    *,
    exact_scores: torch.Tensor,
    prompt_len: int,
    cur_len: int,
    config: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    from .signexpglobal_attn import _retro_default_budget_components

    num_heads = int(exact_scores.shape[0])
    prompt_len = max(0, min(int(prompt_len), int(cur_len)))
    cur_len = max(0, int(cur_len))
    fixed_sink_keep = max(0, int(config.get("fixed_sink_keep", 4)))
    gen_keep = max(0, int(config.get("gen_keep", 1024)))
    retrieval_ratio = float(config.get("retrieval_budget", 0.018))
    components = _retro_default_budget_components(
        prompt_len=prompt_len,
        cur_len=cur_len,
        retrieval_budget=retrieval_ratio,
    )

    generated_count = max(0, cur_len - prompt_len)
    keep_gen = min(gen_keep, generated_count)
    target_visible_count = int(components["target_visible_count"])
    prompt_ref_k = min(prompt_len, max(0, target_visible_count - keep_gen))
    sink_k = min(fixed_sink_keep, prompt_len, prompt_ref_k)
    dynamic_start = min(fixed_sink_keep, prompt_len)
    dynamic_ref_k = min(
        max(0, prompt_ref_k - sink_k),
        max(0, prompt_len - dynamic_start),
    )

    reference_mask = torch.zeros(
        (num_heads, cur_len),
        dtype=torch.bool,
        device=exact_scores.device,
    )
    if sink_k > 0:
        reference_mask[:, :sink_k] = True
    if dynamic_ref_k > 0:
        dynamic_scores = exact_scores[:, dynamic_start:prompt_len]
        top_local = torch.topk(dynamic_scores, k=dynamic_ref_k, dim=-1).indices
        reference_mask.scatter_(1, top_local + dynamic_start, True)

    prompt_candidate_mask = torch.zeros(cur_len, dtype=torch.bool, device=exact_scores.device)
    if prompt_len > 0:
        prompt_candidate_mask[:prompt_len] = True
    gen_mask = torch.zeros(cur_len, dtype=torch.bool, device=exact_scores.device)
    if keep_gen > 0:
        gen_mask[cur_len - keep_gen : cur_len] = True

    return reference_mask, prompt_candidate_mask, gen_mask, {
        "retrieval_budget": retrieval_ratio,
        "target_visible_count": target_visible_count,
        "prompt_ref_k": int(prompt_ref_k),
        "fixed_sink_keep": int(fixed_sink_keep),
        "fixed_sink_k": int(sink_k),
        "dynamic_ref_k": int(dynamic_ref_k),
        "configured_gen_keep": int(gen_keep),
        "kept_gen_tokens": int(keep_gen),
        **dict(components),
    }


def record_full_selector_probe(
    *,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    layer_idx: int,
    full_attn_cache,
    valid_len: torch.Tensor,
) -> None:
    recorder = getattr(full_attn_cache, "full_selector_probe_recorder", None)
    if recorder is None:
        return
    config = dict(getattr(full_attn_cache, "full_selector_probe_config", {}) or {})
    with torch.no_grad():
        max_valid_len = int(valid_len.max().item()) if torch.is_tensor(valid_len) else int(valid_len)
        query = query_states.transpose(1, 2).contiguous()
        key = key_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()
        num_heads = int(query.shape[1])
        num_kv_heads = int(key.shape[1])
        if num_kv_heads <= 0 or num_heads % num_kv_heads != 0:
            return
        heads_per_kv = num_heads // num_kv_heads
        head_dim = int(query.shape[-1])
        scale = 1.0 / math.sqrt(float(head_dim))
        valid_len = valid_len.to(query.device) if torch.is_tensor(valid_len) else torch.full(
            (query.shape[0],), int(valid_len), dtype=torch.int32, device=query.device
        )
        prompt_lengths = getattr(full_attn_cache, "prompt_length", None)
        if prompt_lengths is None:
            prompt_lengths = torch.full((query.shape[0],), max_valid_len, dtype=torch.int32, device=query.device)
        prompt_lengths = prompt_lengths.to(query.device)
        for bdx in range(query.shape[0]):
            cur_len = int(valid_len[bdx].item())
            prompt_len = max(0, min(int(prompt_lengths[bdx].item()), cur_len))
            generated_count = max(0, cur_len - prompt_len)
            step_idx = max(0, generated_count - 1)
            for kv_head_idx in range(num_kv_heads):
                head_start = int(kv_head_idx) * heads_per_kv
                head_end = head_start + heads_per_kv
                q_group = query[bdx, head_start:head_end, 0, :].to(torch.float32)
                k_group = key[bdx, kv_head_idx, :cur_len, :].to(torch.float32)
                if q_group.numel() == 0 or k_group.numel() == 0:
                    continue
                exact_scores = torch.matmul(q_group, k_group.transpose(0, 1)) * scale
                reference_mask, prompt_candidate_mask, gen_mask, _ = _full_probe_reference_mask(
                    exact_scores=exact_scores,
                    prompt_len=prompt_len,
                    cur_len=cur_len,
                    config=config,
                )
                recorder.record_scores(
                    decode_step=step_idx,
                    layer_idx=layer_idx,
                    exact_scores=exact_scores,
                    query=q_group,
                    candidate_keys=k_group,
                    reference_mask=reference_mask,
                    prompt_candidate_mask=prompt_candidate_mask,
                    gen_mask=gen_mask,
                    head_offset=head_start,
                )


def record_full_selector_audit(
    *,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    layer_idx: int,
    full_attn_cache,
    valid_len: torch.Tensor,
) -> None:
    recorders = getattr(full_attn_cache, "full_selector_audit_recorders", None)
    configs = getattr(full_attn_cache, "full_selector_audit_configs", None)
    if not recorders or not configs:
        return
    with torch.no_grad():
        max_valid_len = int(valid_len.max().item()) if torch.is_tensor(valid_len) else int(valid_len)
        query = query_states.transpose(1, 2).contiguous()
        key = key_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()
        num_heads = query.shape[1]
        num_kv_heads = key.shape[1]
        key = _repeat_kv(key, num_heads // num_kv_heads)
        head_dim = query.shape[-1]
        valid_len = valid_len.to(query.device) if torch.is_tensor(valid_len) else torch.full(
            (query.shape[0],), int(valid_len), dtype=torch.int32, device=query.device
        )
        prompt_lengths = getattr(full_attn_cache, "prompt_length", None)
        if prompt_lengths is None:
            prompt_lengths = torch.full((query.shape[0],), max_valid_len, dtype=torch.int32, device=query.device)
        prompt_lengths = prompt_lengths.to(query.device)
        for bdx in range(query.shape[0]):
            cur_len = int(valid_len[bdx].item())
            prompt_len = max(0, min(int(prompt_lengths[bdx].item()), cur_len))
            generated_count = max(0, cur_len - prompt_len)
            step_idx = max(0, generated_count - 1)
            if not any(recorder.wants_step(step_idx) for recorder in recorders.values()):
                continue
            cur_query = query[bdx, :, :, :]
            cur_key = key[bdx, :, :cur_len, :]
            full_scores = torch.matmul(
                cur_query,
                cur_key.transpose(1, 2),
            ).squeeze(1) / math.sqrt(head_dim)
            probs = F.softmax(full_scores.to(torch.float32), dim=-1)
            for method_name, recorder in recorders.items():
                method_config = configs.get(method_name, {})
                source_method = method_config.get("source_method", method_name)
                config = dict(method_config.get("config", {}))
                if source_method == "retro_no_est":
                    selected_mask, extra = _retro_approx_mask(
                        full_scores=full_scores,
                        prompt_len=prompt_len,
                        cur_len=cur_len,
                        retrieval_budget=float(config.get("retrieval_budget", 0.018)),
                    )
                    method_family = "full_trajectory_retro_no_est_approx"
                    note = "Full trajectory audit; Retro(no-est) approximated as static tokens plus per-head exact-topk for retrieval budget."
                elif source_method == "quest_optimized":
                    selected_mask, extra = _quest_mask(
                        query=cur_query,
                        key=cur_key,
                        prompt_len=prompt_len,
                        cur_len=cur_len,
                        layer_idx=layer_idx,
                        config=config,
                    )
                    method_family = "full_trajectory_quest"
                    note = "Full trajectory audit; Quest selector only, Full attention output is unchanged."
                elif source_method == "exact_topk_optimized":
                    selected_mask, extra = _exact_topk_mask(
                        full_scores=full_scores,
                        prompt_len=prompt_len,
                        cur_len=cur_len,
                        config=config,
                    )
                    method_family = "full_trajectory_exact_topk"
                    note = "Full trajectory audit; ExactTopK selector only, Full attention output is unchanged."
                elif source_method in {
                    "signexp_global_steady",
                    "signexp_global_sink4comp",
                    "signexp_perhead_sink4comp",
                }:
                    selected_mask, extra = _signexp_mask(
                        query=cur_query,
                        key=cur_key,
                        prompt_len=prompt_len,
                        cur_len=cur_len,
                        config=config,
                        per_head=source_method == "signexp_perhead_sink4comp",
                    )
                    method_family = f"full_trajectory_{source_method}"
                    note = "Full trajectory audit; SignExp selector only, Full attention output is unchanged."
                else:
                    continue
                _record_selected_mask(
                    recorder=recorder,
                    method_family=method_family,
                    decode_step=step_idx,
                    layer_idx=layer_idx,
                    probs=probs,
                    selected_mask=selected_mask,
                    prompt_len=prompt_len,
                    generated_count=generated_count,
                    score_note=note,
                    full_scores=full_scores,
                    extra_metrics=extra,
                )
