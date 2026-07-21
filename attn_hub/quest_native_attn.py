import math

import torch
import torch.nn.functional as F

from .full_attn import full_decode_attn
from .signexpglobal_attn import (
    _all_rows_retro_default_full_fallback,
    _retro_default_budget_components,
)


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def _quest_budget_tokens(prompt_len: int, retrieval_ratio: float, chunk_size: int) -> int:
    prompt_len = max(int(prompt_len), 0)
    chunk_size = max(int(chunk_size), 1)
    steady_equivalent = 64
    clustered_prompt = max(prompt_len - steady_equivalent, 0)
    if clustered_prompt <= 0:
        return min(prompt_len, steady_equivalent)
    n_centroids = clustered_prompt / float(chunk_size)
    nprobe = max(round(n_centroids * float(retrieval_ratio)), 1)
    return min(prompt_len, int(steady_equivalent + nprobe * chunk_size))


def _page_scores(query: torch.Tensor, key: torch.Tensor, prompt_len: int, chunk_size: int) -> torch.Tensor:
    """Quest page score: sign-aware per-page max key dotted with positive query."""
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


def _record_full_visible_audit(
    *,
    full_attn_cache,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    layer_idx: int,
    prompt_lengths: torch.Tensor,
    valid_len: torch.Tensor,
    score_note: str,
) -> None:
    recorder = getattr(full_attn_cache, "visible_audit_recorder", None)
    if recorder is None:
        return
    with torch.no_grad():
        query = query_states.transpose(1, 2).contiguous()
        key = key_states[:, : int(valid_len.max().item()), :, :].transpose(1, 2).contiguous()
        num_heads = query.shape[1]
        num_kv_heads = key.shape[1]
        key = _repeat_kv(key, num_heads // num_kv_heads)
        scores = torch.matmul(query, key.transpose(2, 3)) / math.sqrt(query.shape[-1])
        for bdx in range(query.shape[0]):
            cur_len = int(valid_len[bdx].item())
            prompt_len = max(0, min(int(prompt_lengths[bdx].item()), cur_len))
            generated_count = max(0, cur_len - prompt_len)
            step_idx = max(0, int(generated_count) - 1)
            if not recorder.wants_step(step_idx):
                continue
            probs = F.softmax(scores[bdx, :, 0, :cur_len].to(torch.float32), dim=-1)
            sink_end = min(4, cur_len)
            non_sink_start = min(4, prompt_len)
            gen_start = max(prompt_len, 4)
            token_ids = list(range(cur_len)) if recorder.store_token_details else []
            token_types = (
                [
                    "sink" if tid < 4 else "generated" if tid >= prompt_len else "full_prompt"
                    for tid in token_ids
                ]
                if recorder.store_token_details
                else []
            )
            for head_idx in range(num_heads):
                weights = probs[head_idx]
                sink4_mass = float(weights[:sink_end].sum().item()) if sink_end > 0 else 0.0
                selected_non_sink_prompt_mass = (
                    float(weights[non_sink_start:prompt_len].sum().item())
                    if prompt_len > non_sink_start
                    else 0.0
                )
                gen_mass = float(weights[gen_start:cur_len].sum().item()) if cur_len > gen_start else 0.0
                prompt_visible_mass = sink4_mass + selected_non_sink_prompt_mass
                total_visible_mass = prompt_visible_mass + gen_mass
                recorder.record(
                    method_family="quest_full_layer",
                    decode_step=step_idx,
                    layer_idx=layer_idx,
                    group_idx=head_idx,
                    kv_head_idx=head_idx,
                    head_start=head_idx,
                    visible_tokens=cur_len,
                    selected_token_ids=token_ids,
                    selected_token_types=token_types,
                    selected_token_weights_mean=(
                        weights.detach().cpu().tolist() if recorder.store_token_details else []
                    ),
                    generated_count=generated_count,
                    retrieval_clusters=[],
                    score_note=score_note,
                    extra_metrics={
                        "selected_softmax_mass": float(weights.sum().item()),
                        "gen_softmax_mass": gen_mass,
                        "visible_count": int(cur_len),
                        "sink4_count": int(sink_end),
                        "gen_visible_count": int(max(0, cur_len - gen_start)),
                        "selected_non_sink_prompt_count": int(max(0, prompt_len - non_sink_start)),
                        "prompt_visible_count": int(sink_end + max(0, prompt_len - non_sink_start)),
                        "sink4_mass": sink4_mass,
                        "gen_mass": gen_mass,
                        "selected_non_sink_prompt_mass": selected_non_sink_prompt_mass,
                        "prompt_visible_mass": prompt_visible_mass,
                        "total_visible_mass": total_visible_mass,
                        "_precomputed_visible_split": True,
                        "is_full_attention_layer": True,
                    },
                )


def _record_quest_visible_audit(
    *,
    full_attn_cache,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    attn_scores: torch.Tensor,
    page_scores: torch.Tensor,
    selected_mask: torch.Tensor,
    selected_pages: torch.Tensor,
    layer_idx: int,
    bdx: int,
    prompt_len: int,
    cur_len: int,
    generated_count: int,
    chunk_size: int,
    token_budget: int,
    last_page: int | None,
    score_note: str,
) -> None:
    recorder = getattr(full_attn_cache, "visible_audit_recorder", None)
    step_idx = max(0, int(generated_count) - 1)
    if recorder is None or not recorder.wants_step(step_idx):
        return
    with torch.no_grad():
        probs = F.softmax(attn_scores[bdx, :, 0, :cur_len].to(torch.float32), dim=-1)
        num_heads = probs.shape[0]
        prompt_len = max(0, min(int(prompt_len), int(cur_len)))
        for head_idx in range(num_heads):
            mask = selected_mask[head_idx, :cur_len].to(torch.bool)
            token_ids = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            if token_ids.numel() == 0:
                continue
            token_ids, _ = torch.sort(token_ids)
            weights = probs[head_idx].index_select(0, token_ids)
            token_types = []
            for tid in token_ids.detach().cpu().tolist():
                if int(tid) >= prompt_len:
                    token_types.append("generated")
                elif last_page is not None and (int(tid) // chunk_size) == int(last_page):
                    token_types.append("last_page")
                else:
                    token_types.append("quest_page")

            head_page_scores = page_scores[bdx, head_idx, 0].to(torch.float32)
            page_rows = []
            page_ids = selected_pages[head_idx].detach().cpu().tolist()
            valid_page_ids = []
            for page_id in page_ids:
                page_id = int(page_id)
                if page_id < 0 or page_id >= head_page_scores.numel():
                    continue
                valid_page_ids.append(page_id)
            if last_page is not None:
                valid_page_ids.append(int(last_page))
            valid_page_ids = sorted(set(valid_page_ids))
            page_share = (
                F.softmax(head_page_scores.index_select(0, torch.tensor(valid_page_ids, device=head_page_scores.device)), dim=0)
                if valid_page_ids
                else torch.empty((0,), device=head_page_scores.device)
            )
            for rank, page_id in enumerate(
                sorted(valid_page_ids, key=lambda x: float(head_page_scores[x].item()), reverse=True),
                start=1,
            ):
                start = page_id * chunk_size
                end = min(prompt_len, start + chunk_size)
                if end <= start:
                    continue
                page_token_ids = list(range(start, end))
                page_mass = float(probs[head_idx, start:end].sum().item())
                share_idx = valid_page_ids.index(page_id) if page_id in valid_page_ids else -1
                page_rows.append(
                    {
                        "rank": int(rank),
                        "page_id": int(page_id),
                        "page_score": float(head_page_scores[page_id].item()),
                        "page_algorithm_share": float(page_share[share_idx].item()) if share_idx >= 0 else 0.0,
                        "page_softmax_mass": page_mass,
                        "is_topk_page": int(page_id) in {int(x) for x in page_ids},
                        "is_last_page": last_page is not None and int(page_id) == int(last_page),
                        "token_ids": page_token_ids,
                    }
                )

            recorder.record(
                method_family="quest_native_like_lastpage",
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
                retrieval_clusters=page_rows,
                score_note=score_note,
                extra_metrics={
                    "chunk_size": int(chunk_size),
                    "token_budget": int(token_budget),
                    "prompt_visible_count": int((token_ids < prompt_len).sum().item()),
                    "gen_visible_count": int((token_ids >= prompt_len).sum().item()),
                    "selected_softmax_mass": float(weights.sum().item()),
                    "page_score_note": "Quest sign-aware page max score; exact softmax mass is computed from full attention scores.",
                },
            )


def quest_native_like_lastpage_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    quest_config,
):
    valid_len = (
        full_attn_cache.valid_length
        if layer_idx == full_attn_cache.layer_num - 1
        else full_attn_cache.valid_length + 1
    )
    max_valid_len = int(valid_len.max().item()) if torch.is_tensor(valid_len) else int(valid_len)
    prompt_lengths_for_full = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths_for_full is None:
        prompt_lengths_for_full = torch.full(
            (query_states.shape[0],), max_valid_len, dtype=torch.int32, device=query_states.device
        )
    prompt_lengths_for_full = prompt_lengths_for_full.to(query_states.device)
    valid_len_tensor = valid_len.to(query_states.device) if torch.is_tensor(valid_len) else torch.full(
        (query_states.shape[0],), int(valid_len), dtype=torch.int32, device=query_states.device
    )
    if int(layer_idx) < int(quest_config.get("full_layers", 2)):
        _record_full_visible_audit(
            full_attn_cache=full_attn_cache,
            query_states=query_states,
            key_states=key_states,
            layer_idx=layer_idx,
            prompt_lengths=prompt_lengths_for_full,
            valid_len=valid_len_tensor,
            score_note="QuestNativeLikeLastPage configured this layer as full attention.",
        )
        return full_decode_attn(query_states, key_states, value_states, layer_idx, full_attn_cache)

    retrieval_ratio = float(quest_config.get("retrieval_budget", 0.018))
    retro_default_budget_match = bool(quest_config.get("retro_default_budget_match", False))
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

    bsz = query_states.shape[0]
    prompt_lengths = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths is None:
        prompt_lengths = torch.full((bsz,), max_valid_len, dtype=torch.int32, device=query_states.device)
    prompt_lengths = prompt_lengths.to(query_states.device)
    valid_len = valid_len.to(query_states.device) if torch.is_tensor(valid_len) else torch.full(
        (bsz,), int(valid_len), dtype=torch.int32, device=query_states.device
    )

    head_dim = query_states.shape[-1]
    chunk_size = int(quest_config.get("chunk_size", 16))
    gen_keep = int(quest_config.get("gen_keep", 1024))

    output_rows = []
    for bdx in range(bsz):
        cur_len = int(valid_len[bdx].item())
        prompt_len = int(prompt_lengths[bdx].item())
        prompt_len = max(0, min(prompt_len, cur_len))
        generated_count = max(0, cur_len - prompt_len)
        if retro_default_budget_match:
            budget_components = _retro_default_budget_components(
                prompt_len=prompt_len,
                cur_len=cur_len,
                retrieval_budget=retrieval_ratio,
            )
            if bool(budget_components["is_full_fallback"]):
                keep_gen = generated_count
                token_budget = cur_len
                prompt_token_budget = prompt_len
            else:
                keep_gen = min(
                    generated_count,
                    int(budget_components["extra_unindexed_tokens"]),
                )
                token_budget = int(budget_components["target_visible_count"])
                prompt_token_budget = max(0, token_budget - keep_gen)
        else:
            keep_gen = min(gen_keep, generated_count)
            token_budget = _quest_budget_tokens(prompt_len, retrieval_ratio, chunk_size)
            prompt_token_budget = token_budget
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
        cur_page_scores = _page_scores(
            query_states[bdx : bdx + 1],
            key_states[bdx : bdx + 1, :, :cur_len, :],
            prompt_len,
            chunk_size,
        )

        selected_mask = torch.zeros((num_heads, cur_len), dtype=torch.bool, device=query_states.device)
        selected_pages = torch.empty((num_heads, 0), dtype=torch.long, device=query_states.device)
        if retro_default_budget_match and token_budget >= cur_len:
            selected_mask[:, :cur_len] = True
        elif page_budget > 0:
            head_page_scores = cur_page_scores[0, :, 0, :num_pages]
            _, selected_pages = torch.topk(head_page_scores, k=page_budget, dim=-1)
            for head_idx in range(num_heads):
                for page_id in selected_pages[head_idx].detach().cpu().tolist():
                    start = int(page_id) * chunk_size
                    end = min(prompt_len, start + chunk_size)
                    selected_mask[head_idx, start:end] = True
                if last_page is not None:
                    start = int(last_page) * chunk_size
                    selected_mask[head_idx, start:prompt_len] = True
        if keep_gen > 0:
            selected_mask[:, cur_len - keep_gen : cur_len] = True

        recorder = getattr(full_attn_cache, "visible_audit_recorder", None)
        step_idx = max(0, int(generated_count) - 1)
        if recorder is not None and recorder.wants_step(step_idx):
            full_scores = torch.matmul(
                query_states[bdx : bdx + 1],
                key_states[bdx : bdx + 1, :, :cur_len, :].transpose(2, 3),
            ) / math.sqrt(head_dim)
            _record_quest_visible_audit(
                full_attn_cache=full_attn_cache,
                query_states=query_states,
                key_states=key_states,
                attn_scores=full_scores,
                page_scores=cur_page_scores,
                selected_mask=selected_mask,
                selected_pages=selected_pages,
                layer_idx=layer_idx,
                bdx=0,
                prompt_len=prompt_len,
                cur_len=cur_len,
                generated_count=generated_count,
                chunk_size=chunk_size,
                token_budget=token_budget,
                last_page=last_page,
                score_note="Quest optimized compact selected-token attention; exact weights are full-attention softmax references.",
            )

        selected_rows = [
            torch.nonzero(selected_mask[head_idx], as_tuple=False).squeeze(-1)
            for head_idx in range(num_heads)
        ]
        max_selected = max(int(row.numel()) for row in selected_rows)
        selected_idx = torch.zeros((num_heads, max_selected), dtype=torch.long, device=query_states.device)
        selected_valid = torch.zeros((num_heads, max_selected), dtype=torch.bool, device=query_states.device)
        for head_idx, row in enumerate(selected_rows):
            row, _ = torch.sort(row)
            selected_idx[head_idx, : row.numel()] = row
            selected_valid[head_idx, : row.numel()] = True

        cur_key_all = key_states[bdx, :, :cur_len, :]
        cur_value_all = value_states[bdx, :, :cur_len, :]
        gather_idx = selected_idx.unsqueeze(-1).expand(-1, -1, head_dim)
        cur_key = torch.gather(cur_key_all, 1, gather_idx)
        cur_value = torch.gather(cur_value_all, 1, gather_idx)
        cur_query = query_states[bdx, :, 0, :].unsqueeze(1)
        cur_attn = (cur_query * cur_key).sum(dim=-1) / math.sqrt(head_dim)
        cur_attn = cur_attn.masked_fill(~selected_valid, torch.finfo(cur_attn.dtype).min)
        probs = F.softmax(cur_attn, dim=-1, dtype=torch.float32).to(query_states.dtype)
        head_output = torch.sum(probs.unsqueeze(-1) * cur_value, dim=1)
        output_rows.append(head_output.unsqueeze(0).unsqueeze(2))

    return torch.cat(output_rows, dim=0).transpose(1, 2).contiguous()
