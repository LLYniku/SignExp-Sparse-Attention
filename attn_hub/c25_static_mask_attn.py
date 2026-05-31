import json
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


def _load_selection(full_attn_cache, config):
    path = str(config.get("selection_file", ""))
    if not path:
        raise RuntimeError("C25StaticMaskFullKV requires selection_file")
    cache = getattr(full_attn_cache, "_c25_static_selection_cache", None)
    if cache is None:
        cache = {}
        setattr(full_attn_cache, "_c25_static_selection_cache", cache)
    if path not in cache:
        with open(path, encoding="utf-8") as f:
            cache[path] = json.load(f)
    return cache[path]


def _budget_components(config: dict, prompt_len: int, cur_len: int):
    retrieval_ratio = float(config.get("retrieval_budget", 0.018))
    gen_keep = int(config.get("gen_keep", 1024))
    preserve_mode = str(config.get("preserve_mode", "retro_sink4_comp_gen"))
    if bool(config.get("retro_default_budget_match", False)):
        return _signexpglobal_retro_default_forced_indices_and_budget(
            prompt_len=prompt_len,
            cur_len=cur_len,
            retrieval_budget=retrieval_ratio,
            preserve_mode=preserve_mode,
        )
    retrieval_tokens = _retro_retrieval_budget_tokens(prompt_len, retrieval_ratio)
    forced_indices, effective_budget, static_comp, gen_visible, prompt_forced = (
        _signexpglobal_forced_indices_and_budget(
            prompt_len=prompt_len,
            cur_len=cur_len,
            retrieval_tokens=retrieval_tokens,
            gen_keep=gen_keep,
            preserve_mode=preserve_mode,
        )
    )
    return forced_indices, effective_budget, static_comp, gen_visible, prompt_forced, None


def _entries_from_raw(raw_entries) -> list[dict]:
    if isinstance(raw_entries, list):
        return raw_entries
    if not isinstance(raw_entries, dict):
        return []
    token_ids = raw_entries.get("token_ids", [])
    roles = raw_entries.get("token_types", [])
    scores = raw_entries.get("selector_scores", [])
    forced = raw_entries.get("is_forced_answer", [])
    dropped_replacement = raw_entries.get("is_dropped_tail_replacement", [])
    out = []
    for idx, token_id in enumerate(token_ids):
        out.append(
            {
                "token_id": int(token_id),
                "token_type": roles[idx] if idx < len(roles) else "other",
                "token_rank_in_selector": "fixed" if idx < len(roles) and roles[idx] in {"sink", "answer"} else idx + 1,
                "selector_score": scores[idx] if idx < len(scores) else "",
                "is_forced_answer": bool(forced[idx]) if idx < len(forced) else False,
                "is_dropped_tail_replacement": bool(dropped_replacement[idx]) if idx < len(dropped_replacement) else False,
            }
        )
    return out


def _record_c25_static_visible_audit(
    *,
    full_attn_cache,
    probs: torch.Tensor,
    selected_mask: torch.Tensor,
    layer_idx: int,
    prompt_len: int,
    generated_count: int,
    selection: dict,
    head_entries: list[list[dict]],
    forced_indices: list[int],
    effective_budget: int,
) -> None:
    recorder = getattr(full_attn_cache, "visible_audit_recorder", None)
    step_idx = max(0, int(generated_count) - 1)
    if recorder is None or not recorder.wants_step(step_idx):
        return
    answer = {int(x) for x in selection.get("answer_positions", [])}
    forced = {int(x) for x in forced_indices}
    method = str(selection.get("method", "c25_static"))
    meta = dict(selection.get("method_config", {}) or {})
    layer_meta = (selection.get("layer_meta", {}) or {}).get(str(layer_idx), {})
    with torch.no_grad():
        for head_idx in range(probs.shape[0]):
            entries = _entries_from_raw(head_entries[head_idx])
            role_by_pos = {int(e["token_id"]): str(e.get("token_type", "other")) for e in entries}
            rank_by_pos = {int(e["token_id"]): e.get("token_rank_in_selector", "") for e in entries}
            score_by_pos = {int(e["token_id"]): e.get("selector_score", "") for e in entries}
            mask = selected_mask[head_idx].to(torch.bool)
            token_ids = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            token_ids, _ = torch.sort(token_ids)
            token_list = [int(x) for x in token_ids.detach().cpu().tolist()]
            token_types = []
            ranks = []
            selector_scores = []
            for pos in token_list:
                if pos >= int(prompt_len):
                    token_types.append("generated")
                    ranks.append("fixed")
                    selector_scores.append("")
                elif pos in answer:
                    token_types.append("answer")
                    ranks.append(rank_by_pos.get(pos, "fixed"))
                    selector_scores.append(score_by_pos.get(pos, ""))
                elif pos in forced:
                    token_types.append("sink" if pos < 4 else "fixed")
                    ranks.append(rank_by_pos.get(pos, "fixed"))
                    selector_scores.append(score_by_pos.get(pos, ""))
                else:
                    token_types.append(role_by_pos.get(pos, "other"))
                    ranks.append(rank_by_pos.get(pos, ""))
                    selector_scores.append(score_by_pos.get(pos, ""))
            weights = probs[head_idx].index_select(0, token_ids)
            recorder.record(
                method_family=str(meta.get("method_family", "oracle")),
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
                score_note=(
                    "C25 step0-static selection; selected prompt tokens are loaded "
                    "from precomputed full-attention mass selection file."
                ),
                extra_metrics={
                    "method": method,
                    "share_scope": selection.get("share_scope", ""),
                    "target_visible_count": int(effective_budget),
                    "actual_visible_count": int(token_ids.numel()),
                    "budget_delta": int(token_ids.numel()) - int(effective_budget),
                    "fixed_count": int(sum(1 for t in token_types if t in {"sink", "fixed", "answer", "generated"})),
                    "retrieval_count": int(sum(1 for t in token_types if t not in {"sink", "fixed", "answer", "generated"})),
                    "selected_token_oracle_roles": token_types,
                    "selected_token_oracle_ranks": ranks,
                    "selected_token_selector_scores": selector_scores,
                    "selection_file": str(selection.get("selection_file", "")),
                    **meta,
                    **layer_meta,
                },
            )


def c25_static_mask_fullkv_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    config,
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

    selection = _load_selection(full_attn_cache, config)
    query_states = query_states.transpose(1, 2).contiguous()
    key_states = key_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()
    value_states = value_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()
    num_heads = int(query_states.shape[1])
    num_kv_heads = int(key_states.shape[1])
    key_states = _repeat_kv(key_states, num_heads // num_kv_heads)
    value_states = _repeat_kv(value_states, num_heads // num_kv_heads)
    head_dim = int(query_states.shape[-1])
    attn_scores = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(float(head_dim))

    bsz = query_states.shape[0]
    prompt_lengths = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths is None:
        prompt_lengths = torch.full((bsz,), max_valid_len, dtype=torch.int32, device=query_states.device)
    prompt_lengths = prompt_lengths.to(query_states.device)
    valid_len = valid_len.to(query_states.device) if torch.is_tensor(valid_len) else torch.full(
        (bsz,), int(valid_len), dtype=torch.int32, device=query_states.device
    )
    min_value = torch.tensor(torch.finfo(attn_scores.dtype).min, dtype=attn_scores.dtype, device=attn_scores.device)
    output_rows = []
    layer_key = str(int(layer_idx))
    layer_entries = selection.get("layer_heads", {}).get(layer_key)
    if layer_entries is None:
        raise RuntimeError(f"C25 selection file has no layer {layer_key}")

    for bdx in range(bsz):
        cur_len = int(valid_len[bdx].item())
        prompt_len = max(0, min(int(prompt_lengths[bdx].item()), cur_len))
        generated_count = max(0, cur_len - prompt_len)
        forced_indices, effective_budget, _static, _gen_visible, _prompt_forced, _components = _budget_components(
            config,
            prompt_len,
            cur_len,
        )
        selected_mask = torch.zeros((num_heads, cur_len), dtype=torch.bool, device=query_states.device)
        head_entries: list[list[dict]] = []
        for head_idx in range(num_heads):
            raw_entries = layer_entries.get(str(head_idx)) or layer_entries.get("shared") or []
            entries = _entries_from_raw(raw_entries)
            head_entries.append(entries)
            prompt_ids = [
                int(e["token_id"])
                for e in entries
                if 0 <= int(e["token_id"]) < prompt_len
            ]
            if prompt_ids:
                selected_mask[head_idx, torch.tensor(prompt_ids, dtype=torch.long, device=query_states.device)] = True
        gen_forced = [int(x) for x in forced_indices if prompt_len <= int(x) < cur_len]
        if gen_forced:
            selected_mask[:, torch.tensor(gen_forced, dtype=torch.long, device=query_states.device)] = True

        probs = F.softmax(attn_scores[bdx, :, 0, :cur_len].to(torch.float32), dim=-1)
        _record_c25_static_visible_audit(
            full_attn_cache=full_attn_cache,
            probs=probs,
            selected_mask=selected_mask,
            layer_idx=layer_idx,
            prompt_len=prompt_len,
            generated_count=generated_count,
            selection=selection,
            head_entries=head_entries,
            forced_indices=forced_indices,
            effective_budget=int(effective_budget),
        )

        cur_attn = attn_scores[bdx : bdx + 1, :, :, :cur_len].clone()
        cur_attn[~selected_mask.unsqueeze(0).unsqueeze(2)] = min_value
        cur_probs = F.softmax(cur_attn, dim=-1, dtype=torch.float32).to(query_states.dtype)
        cur_value = value_states[bdx : bdx + 1, :, :cur_len, :]
        output_rows.append(torch.matmul(cur_probs, cur_value))

    return torch.cat(output_rows, dim=0).transpose(1, 2).contiguous()
