import math

import torch
import torch.nn.functional as F

from .full_attn import full_decode_attn
from .signexpglobal_attn import (
    _repeat_kv,
    _build_shared_topk_indices,
    _all_rows_retro_default_full_fallback,
    _signexpglobal_retro_default_forced_indices_and_budget,
    _retro_retrieval_budget_tokens,
    _retro_steady_prompt_static_count,
    _signexpglobal_forced_indices_and_budget,
    _build_layermax_topk_indices,
)


def _record_exact_topk_visible_audit(
    *,
    full_attn_cache,
    attn_scores: torch.Tensor,
    selected_mask: torch.Tensor,
    layer_idx: int,
    prompt_len: int,
    generated_count: int,
    token_budget: int,
    gen_visible_tokens: int,
) -> None:
    recorder = getattr(full_attn_cache, "visible_audit_recorder", None)
    step_idx = max(0, int(generated_count) - 1)
    if recorder is None or not recorder.wants_step(step_idx):
        return

    with torch.no_grad():
        probs = F.softmax(attn_scores[0, :, 0].to(torch.float32), dim=-1)
        prompt_len = max(0, min(int(prompt_len), int(probs.shape[-1])))
        num_heads = probs.shape[0]
        for head_idx in range(num_heads):
            mask = selected_mask[head_idx].to(torch.bool)
            token_ids = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            if token_ids.numel() == 0:
                continue
            token_ids, _ = torch.sort(token_ids)
            weights = probs[head_idx].index_select(0, token_ids)
            token_types = [
                "generated" if int(tid) >= prompt_len else "exact_topk"
                for tid in token_ids.detach().cpu().tolist()
            ]
            prompt_visible_count = int((token_ids < prompt_len).sum().item())
            gen_count = int((token_ids >= prompt_len).sum().item())
            selected_softmax_mass = float(weights.sum().item())
            gen_softmax_mass = float(probs[head_idx, prompt_len:].sum().item())

            recorder.record(
                method_family="exact_topk",
                decode_step=step_idx,
                layer_idx=layer_idx,
                group_idx=head_idx,
                kv_head_idx=head_idx,
                head_start=head_idx,
                visible_tokens=int(token_ids.numel()),
                selected_token_ids=[int(x) for x in token_ids.detach().cpu().tolist()],
                selected_token_types=token_types,
                selected_token_weights_mean=weights.detach().cpu().tolist(),
                generated_count=generated_count,
                retrieval_clusters=[],
                score_note=(
                    "ExactTopKOptimized selects per-head exact QK top-k prompt tokens; "
                    "generated tokens are forced visible and do not consume prompt budget."
                ),
                extra_metrics={
                    "selected_softmax_mass": selected_softmax_mass,
                    "exact_topk_prompt_softmax_mass": selected_softmax_mass - gen_softmax_mass,
                    "exact_topk_with_gen_softmax_mass": selected_softmax_mass,
                    "gen_softmax_mass": gen_softmax_mass,
                    "hit_rate_prompt_only": 1.0 if prompt_visible_count > 0 else None,
                    "hit_rate_with_gen": 1.0,
                    "prompt_visible_count": prompt_visible_count,
                    "gen_visible_count": gen_count,
                    "token_budget": int(token_budget),
                    "configured_gen_keep": int(gen_visible_tokens),
                },
            )


def exact_topk_optimized_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    exact_topk_config,
):
    valid_len = (
        full_attn_cache.valid_length
        if layer_idx == full_attn_cache.layer_num - 1
        else full_attn_cache.valid_length + 1
    )
    max_valid_len = int(valid_len.max().item()) if torch.is_tensor(valid_len) else int(valid_len)
    retrieval_ratio = float(exact_topk_config.get("retrieval_budget", 0.018))
    retro_default_budget_match = bool(exact_topk_config.get("retro_default_budget_match", False))
    prompt_lengths_for_fallback = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths_for_fallback is not None and retro_default_budget_match:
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
    key_states = _repeat_kv(key_states, num_heads // num_kv_heads)
    value_states = _repeat_kv(value_states, num_heads // num_kv_heads)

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

    gen_keep = int(exact_topk_config.get("gen_keep", 1024))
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
        generated_count = max(0, cur_len - prompt_len)
        if retro_default_budget_match:
            (
                forced_indices,
                effective_budget,
                _static_compensation,
                gen_visible_tokens,
                _,
                _budget_components,
            ) = _signexpglobal_retro_default_forced_indices_and_budget(
                prompt_len=prompt_len,
                cur_len=cur_len,
                retrieval_budget=retrieval_ratio,
                preserve_mode=str(exact_topk_config.get("preserve_mode", "retro_no_static_gen")),
            )
            prompt_budget = min(cur_len, int(effective_budget))
            keep_gen = 0
        else:
            forced_indices = []
            keep_gen = min(gen_keep, generated_count)
            prompt_budget = _retro_retrieval_budget_tokens(prompt_len, retrieval_ratio)
            prompt_budget += _retro_steady_prompt_static_count(prompt_len)
            prompt_budget = min(prompt_len, int(prompt_budget))
            gen_visible_tokens = keep_gen

        selected_mask = torch.zeros((num_heads, cur_len), dtype=torch.bool, device=query_states.device)
        forced = [int(x) for x in forced_indices if 0 <= int(x) < cur_len]
        if forced:
            selected_mask[:, forced] = True
        remaining_k = max(0, min(int(prompt_budget), cur_len) - len(forced))
        if retro_default_budget_match:
            score_limit = cur_len
        else:
            score_limit = prompt_len
        if remaining_k > 0 and score_limit > 0:
            scores_for_topk = attn_scores[bdx, :, 0, :score_limit].clone()
            if forced:
                forced_tensor = torch.tensor(
                    [x for x in forced if x < score_limit],
                    dtype=torch.long,
                    device=query_states.device,
                )
                if forced_tensor.numel() > 0:
                    scores_for_topk[:, forced_tensor] = torch.finfo(scores_for_topk.dtype).min
            top_idx = torch.topk(scores_for_topk, k=min(remaining_k, score_limit), dim=-1).indices
            selected_mask[:, :score_limit].scatter_(1, top_idx, True)
        if keep_gen > 0 and not retro_default_budget_match:
            selected_mask[:, cur_len - keep_gen : cur_len] = True

        _record_exact_topk_visible_audit(
            full_attn_cache=full_attn_cache,
            attn_scores=attn_scores[bdx : bdx + 1, :, :, :cur_len],
            selected_mask=selected_mask,
            layer_idx=layer_idx,
            prompt_len=prompt_len,
            generated_count=generated_count,
            token_budget=prompt_budget,
            gen_visible_tokens=gen_visible_tokens,
        )

        cur_attn = attn_scores[bdx : bdx + 1, :, :, :cur_len].clone()
        cur_mask = selected_mask.unsqueeze(0).unsqueeze(2)
        cur_attn[~cur_mask] = min_value
        cur_probs = F.softmax(cur_attn, dim=-1, dtype=torch.float32).to(query_states.dtype)
        cur_value = value_states[bdx : bdx + 1, :, :cur_len, :]
        output_rows.append(torch.matmul(cur_probs, cur_value))

    return torch.cat(output_rows, dim=0).transpose(1, 2).contiguous()


def _exact_token_type(idx: int, prompt_len: int, forced_indices: set[int]) -> str:
    idx = int(idx)
    prompt_len = int(prompt_len)
    if idx >= prompt_len:
        return "generated"
    if idx in forced_indices:
        if idx < 4:
            return "sink"
        return "forced"
    return "exact_topk"


def _record_shared_exact_topk_visible_audit(
    *,
    full_attn_cache,
    attn_scores: torch.Tensor,
    selected_idx: torch.Tensor,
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
        idx = selected_idx.to(torch.long)
        head_scores = attn_scores[0, :, 0].to(torch.float32)
        probs = F.softmax(head_scores, dim=-1, dtype=torch.float32)
        selected_weights = probs.index_select(1, idx).mean(dim=0)
        forced_set = {int(x) for x in forced_indices}
        token_ids = [int(x) for x in idx.detach().cpu().tolist()]
        token_types = [_exact_token_type(x, prompt_len, forced_set) for x in token_ids]
        selected_mask = torch.zeros(probs.shape[-1], device=probs.device, dtype=torch.bool)
        selected_mask.index_fill_(0, idx, True)
        prompt_len_clamped = max(0, min(int(prompt_len), int(probs.shape[-1])))
        prompt_selected = selected_mask[:prompt_len_clamped]
        prompt_k = int(prompt_selected.sum().item())
        gen_selected_count = int(selected_mask[prompt_len_clamped:].sum().item())
        hit_prompt = 0.0
        hit_prompt_rate = None
        exact_topk_prompt_mass = 0.0
        if prompt_k > 0 and prompt_len_clamped > 0:
            topk_idx = torch.topk(
                head_scores[:, :prompt_len_clamped],
                k=min(prompt_k, prompt_len_clamped),
                dim=-1,
            ).indices
            hits = prompt_selected.index_select(0, topk_idx.reshape(-1)).reshape(topk_idx.shape)
            hit_prompt = float(hits.to(torch.float32).sum(dim=-1).mean().item())
            hit_prompt_rate = hit_prompt / float(prompt_k)
            exact_topk_prompt_mass = float(
                probs[:, :prompt_len_clamped].gather(1, topk_idx).sum(dim=-1).mean().item()
            )
        selected_softmax_mass = float(probs[:, selected_mask].sum(dim=-1).mean().item())
        gen_softmax_mass = float(probs[:, prompt_len_clamped:].sum(dim=-1).mean().item())
        denom_with_gen = prompt_k + gen_selected_count
        hit_rate_with_gen = (
            float(hit_prompt + gen_selected_count) / float(denom_with_gen)
            if denom_with_gen > 0
            else 0.0
        )
        recorder.record(
            method_family="exact_topk_shared",
            decode_step=step_idx,
            layer_idx=layer_idx,
            group_idx=0,
            kv_head_idx=0,
            head_start=0,
            visible_tokens=len(token_ids),
            selected_token_ids=token_ids,
            selected_token_types=token_types,
            selected_token_weights_mean=selected_weights.detach().cpu().tolist(),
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
            },
        )


def exact_topk_sink4_comp_optimized_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    exact_topk_config,
):
    valid_len = (
        full_attn_cache.valid_length
        if layer_idx == full_attn_cache.layer_num - 1
        else full_attn_cache.valid_length + 1
    )
    max_valid_len = int(valid_len.max().item()) if torch.is_tensor(valid_len) else int(valid_len)
    retrieval_ratio = float(exact_topk_config.get("retrieval_budget", 0.018))
    retro_default_budget_match = bool(exact_topk_config.get("retro_default_budget_match", False))
    prompt_lengths_for_fallback = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths_for_fallback is not None and retro_default_budget_match:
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
    key_states = _repeat_kv(key_states, num_heads // num_kv_heads)
    value_states = _repeat_kv(value_states, num_heads // num_kv_heads)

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

    gen_keep = int(exact_topk_config.get("gen_keep", 1024))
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
        generated_count = max(0, cur_len - prompt_len)
        if retro_default_budget_match:
            (
                forced_indices,
                effective_budget,
                _static_compensation,
                gen_visible_tokens,
                _,
                _budget_components,
            ) = _signexpglobal_retro_default_forced_indices_and_budget(
                prompt_len=prompt_len,
                cur_len=cur_len,
                retrieval_budget=retrieval_ratio,
                preserve_mode=str(exact_topk_config.get("preserve_mode", "retro_sink4_comp_gen")),
            )
        else:
            retrieval_tokens = _retro_retrieval_budget_tokens(prompt_len, retrieval_ratio)
            forced_indices, effective_budget, _static_compensation, gen_visible_tokens, _ = (
                _signexpglobal_forced_indices_and_budget(
                    prompt_len=prompt_len,
                    cur_len=cur_len,
                    retrieval_tokens=retrieval_tokens,
                    gen_keep=gen_keep,
                    preserve_mode="retro_sink4_comp_gen",
                )
            )
        forced = [int(x) for x in forced_indices if 0 <= int(x) < cur_len]
        selected_mask = torch.zeros((num_heads, cur_len), dtype=torch.bool, device=query_states.device)
        if forced:
            selected_mask[:, forced] = True
        remaining_k = max(0, min(int(effective_budget), cur_len) - len(forced))
        if remaining_k > 0:
            scores_for_topk = attn_scores[bdx, :, 0, :cur_len].clone()
            if forced:
                forced_tensor = torch.tensor(forced, dtype=torch.long, device=query_states.device)
                scores_for_topk[:, forced_tensor] = torch.finfo(scores_for_topk.dtype).min
            top_idx = torch.topk(scores_for_topk, k=remaining_k, dim=-1).indices
            selected_mask.scatter_(1, top_idx, True)

        _record_exact_topk_visible_audit(
            full_attn_cache=full_attn_cache,
            attn_scores=attn_scores[bdx : bdx + 1, :, :, :cur_len],
            selected_mask=selected_mask,
            layer_idx=layer_idx,
            prompt_len=prompt_len,
            generated_count=generated_count,
            token_budget=int(effective_budget),
            gen_visible_tokens=gen_visible_tokens,
        )

        cur_attn = attn_scores[bdx : bdx + 1, :, :, :cur_len].clone()
        cur_attn[~selected_mask.unsqueeze(0).unsqueeze(2)] = min_value
        cur_probs = F.softmax(cur_attn, dim=-1, dtype=torch.float32).to(query_states.dtype)
        cur_value = value_states[bdx : bdx + 1, :, :cur_len, :]
        output_rows.append(torch.matmul(cur_probs, cur_value))

    return torch.cat(output_rows, dim=0).transpose(1, 2).contiguous()


def shared_exact_topk_sink4_comp_optimized_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    exact_topk_config,
):
    valid_len = (
        full_attn_cache.valid_length
        if layer_idx == full_attn_cache.layer_num - 1
        else full_attn_cache.valid_length + 1
    )
    max_valid_len = int(valid_len.max().item()) if torch.is_tensor(valid_len) else int(valid_len)
    retrieval_ratio = float(exact_topk_config.get("retrieval_budget", 0.018))
    retro_default_budget_match = bool(exact_topk_config.get("retro_default_budget_match", False))
    prompt_lengths_for_fallback = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths_for_fallback is not None and retro_default_budget_match:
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
    key_states = _repeat_kv(key_states, num_heads // num_kv_heads)
    value_states = _repeat_kv(value_states, num_heads // num_kv_heads)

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

    gen_keep = int(exact_topk_config.get("gen_keep", 1024))
    output_rows = []

    for bdx in range(bsz):
        cur_len = int(valid_len[bdx].item())
        prompt_len = int(prompt_lengths[bdx].item())
        prompt_len = max(0, min(prompt_len, cur_len))
        generated_count = max(0, cur_len - prompt_len)
        if retro_default_budget_match:
            (
                forced_indices,
                effective_budget,
                _static_compensation,
                _gen_visible_tokens,
                _,
                _budget_components,
            ) = _signexpglobal_retro_default_forced_indices_and_budget(
                prompt_len=prompt_len,
                cur_len=cur_len,
                retrieval_budget=retrieval_ratio,
                preserve_mode=str(exact_topk_config.get("preserve_mode", "retro_sink4_comp_gen")),
            )
        else:
            retrieval_tokens = _retro_retrieval_budget_tokens(prompt_len, retrieval_ratio)
            forced_indices, effective_budget, _static_compensation, _gen_visible_tokens, _ = (
                _signexpglobal_forced_indices_and_budget(
                    prompt_len=prompt_len,
                    cur_len=cur_len,
                    retrieval_tokens=retrieval_tokens,
                    gen_keep=gen_keep,
                    preserve_mode="retro_sink4_comp_gen",
                )
            )
        cur_scores = attn_scores[bdx : bdx + 1, :, :, :cur_len]
        selected_idx = _build_shared_topk_indices(
            cur_scores,
            effective_budget,
            forced_indices,
            sort_indices=True,
        )[0]

        _record_shared_exact_topk_visible_audit(
            full_attn_cache=full_attn_cache,
            attn_scores=cur_scores,
            selected_idx=selected_idx,
            layer_idx=layer_idx,
            prompt_len=prompt_len,
            generated_count=generated_count,
            forced_indices=forced_indices,
            score_note=(
                "shared exact-QK top-k with the same sink4-comp budget as "
                "SignExpGlobalSink4CompOptimized"
            ),
        )

        cur_key = key_states[bdx : bdx + 1, :, :cur_len, :].index_select(2, selected_idx)
        cur_value = value_states[bdx : bdx + 1, :, :cur_len, :].index_select(2, selected_idx)
        cur_attn = torch.matmul(
            query_states[bdx : bdx + 1], cur_key.transpose(2, 3)
        ) / math.sqrt(head_dim)
        cur_probs = F.softmax(cur_attn, dim=-1, dtype=torch.float32).to(query_states.dtype)
        output_rows.append(torch.matmul(cur_probs, cur_value))

    return torch.cat(output_rows, dim=0).transpose(1, 2).contiguous()


def exact_topk_layermax_shared_sink4_comp_optimized_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    exact_topk_config,
):
    valid_len = (
        full_attn_cache.valid_length
        if layer_idx == full_attn_cache.layer_num - 1
        else full_attn_cache.valid_length + 1
    )
    max_valid_len = int(valid_len.max().item()) if torch.is_tensor(valid_len) else int(valid_len)
    retrieval_ratio = float(exact_topk_config.get("retrieval_budget", 0.018))
    retro_default_budget_match = bool(exact_topk_config.get("retro_default_budget_match", False))
    prompt_lengths_for_fallback = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths_for_fallback is not None and retro_default_budget_match:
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
    key_states = _repeat_kv(key_states, num_heads // num_kv_heads)
    value_states = _repeat_kv(value_states, num_heads // num_kv_heads)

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

    gen_keep = int(exact_topk_config.get("gen_keep", 1024))
    output_rows = []

    for bdx in range(bsz):
        cur_len = int(valid_len[bdx].item())
        prompt_len = int(prompt_lengths[bdx].item())
        prompt_len = max(0, min(prompt_len, cur_len))
        generated_count = max(0, cur_len - prompt_len)
        if retro_default_budget_match:
            (
                forced_indices,
                effective_budget,
                _static_compensation,
                _gen_visible_tokens,
                _,
                _budget_components,
            ) = _signexpglobal_retro_default_forced_indices_and_budget(
                prompt_len=prompt_len,
                cur_len=cur_len,
                retrieval_budget=retrieval_ratio,
                preserve_mode=str(exact_topk_config.get("preserve_mode", "retro_sink4_comp_gen")),
            )
        else:
            retrieval_tokens = _retro_retrieval_budget_tokens(prompt_len, retrieval_ratio)
            forced_indices, effective_budget, _static_compensation, _gen_visible_tokens, _ = (
                _signexpglobal_forced_indices_and_budget(
                    prompt_len=prompt_len,
                    cur_len=cur_len,
                    retrieval_tokens=retrieval_tokens,
                    gen_keep=gen_keep,
                    preserve_mode="retro_sink4_comp_gen",
                )
            )
        cur_scores = attn_scores[bdx : bdx + 1, :, :, :cur_len]
        selected_idx = _build_layermax_topk_indices(
            cur_scores,
            effective_budget,
            forced_indices,
            sort_indices=True,
        )[0]

        _record_shared_exact_topk_visible_audit(
            full_attn_cache=full_attn_cache,
            attn_scores=cur_scores,
            selected_idx=selected_idx,
            layer_idx=layer_idx,
            prompt_len=prompt_len,
            generated_count=generated_count,
            forced_indices=forced_indices,
            score_note=(
                "per-layer max-over-head exact-QK top-k with the same sink4-comp "
                "budget as SignExpGlobalSink4CompOptimized"
            ),
        )

        cur_key = key_states[bdx : bdx + 1, :, :cur_len, :].index_select(2, selected_idx)
        cur_value = value_states[bdx : bdx + 1, :, :cur_len, :].index_select(2, selected_idx)
        cur_attn = torch.matmul(
            query_states[bdx : bdx + 1], cur_key.transpose(2, 3)
        ) / math.sqrt(head_dim)
        cur_probs = F.softmax(cur_attn, dim=-1, dtype=torch.float32).to(query_states.dtype)
        output_rows.append(torch.matmul(cur_probs, cur_value))

    return torch.cat(output_rows, dim=0).transpose(1, 2).contiguous()
