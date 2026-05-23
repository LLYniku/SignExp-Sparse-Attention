import hashlib
import math

import torch
import torch.nn.functional as F

from .full_attn import full_decode_attn
from .signexpglobal_attn import (
    _all_rows_retro_default_full_fallback,
    _repeat_kv,
    _signexpglobal_retro_default_forced_indices_and_budget,
)


def _pack_simhash_bits(bits: torch.Tensor, k_bits: int) -> torch.Tensor:
    if k_bits > 15:
        raise ValueError("MagicPIG source port stores packed hash codes in int16, so K must be <= 15")
    weights = (2 ** torch.arange(k_bits, device=bits.device, dtype=torch.int16)).view(
        *([1] * (bits.dim() - 1)),
        k_bits,
    )
    return (bits.to(torch.int16) * weights).sum(dim=-1).to(torch.int16)


def _magicpig_hash_hyperplanes(
    full_attn_cache,
    *,
    device,
    dtype,
    head_dim: int,
    k_bits: int,
    num_tables: int,
    seed: int,
    scope: str = "system_global_shared",
    layer_idx: int = 0,
    num_kv_heads: int = 1,
    kv_head_idx: int = 0,
):
    scope = str(scope)
    shape = (int(head_dim), int(k_bits) * int(num_tables))
    cache = getattr(full_attn_cache, "magicpig_hash_hyperplanes", None)
    block_idx = int(layer_idx) // 16
    cache_key = (
        str(scope),
        str(device),
        str(dtype),
        int(head_dim),
        int(k_bits),
        int(num_tables),
        int(seed),
        int(num_kv_heads),
        int(kv_head_idx),
        int(block_idx),
    )
    if cache is not None and cache_key in cache:
        return cache[cache_key]
    if cache is None:
        cache = {}
        full_attn_cache.magicpig_hash_hyperplanes = cache
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    if scope in ("system_global_shared", "system", "global_shared"):
        # Official system path: one W matrix shared by layers and KV heads.
        hyperplanes = torch.randn(shape, generator=generator, dtype=torch.float32).to(device=device, dtype=dtype)
    elif scope in ("hfref_16layer_kvhead", "hf_reference_16layer_kvhead"):
        # HF reference path: one matrix per 16-layer block and KV head.
        hyperplanes_block = None
        for _ in range(block_idx + 1):
            hyperplanes_block = torch.randn(
                (1, int(num_kv_heads), int(head_dim), int(k_bits) * int(num_tables)),
                generator=generator,
                dtype=torch.float32,
            )
        hyperplanes = hyperplanes_block[0, int(kv_head_idx)].to(device=device, dtype=dtype)
    else:
        raise ValueError(f"Unsupported MagicPIG random projector scope: {scope}")
    cache[cache_key] = hyperplanes
    return hyperplanes


def magicpig_source_port_candidates(
    *,
    query_group: torch.Tensor,
    key_group: torch.Tensor,
    prompt_len: int,
    k_bits: int,
    num_tables: int,
    sink_keep: int,
    local_keep: int,
    hyperplanes: torch.Tensor,
    collision_threshold: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Return official MagicPIG LSH candidates for one KV-head group.

    query_group: [query_heads_per_kv, head_dim]
    key_group: [cur_len, head_dim], one KV head's key stream

    The candidate logic follows the official source path:
    - offloaded keys are prompt tokens excluding sink and local tail;
    - offloaded keys are mean-centered before hashing;
    - query is L2-normalized for hashing;
    - a prompt token is a candidate if it collides in at least two hash tables.
    """
    prompt_len = max(0, min(int(prompt_len), int(key_group.shape[0])))
    sink_keep = max(0, int(sink_keep))
    local_keep = max(0, int(local_keep))
    offload_start = min(sink_keep, prompt_len)
    offload_end = max(offload_start, prompt_len - local_keep)
    middle_len = max(0, offload_end - offload_start)
    num_query_heads = int(query_group.shape[0])
    if middle_len <= 0:
        empty_counts = torch.zeros((num_query_heads, 0), dtype=torch.int16, device=query_group.device)
        empty_ids = torch.empty((0,), dtype=torch.long, device=query_group.device)
        return empty_counts, empty_ids, offload_start, offload_end

    middle_key = key_group[offload_start:offload_end].to(hyperplanes.dtype)
    avg_key = middle_key.mean(dim=0, keepdim=True)
    centered_key = middle_key - avg_key

    key_bits = torch.matmul(centered_key, hyperplanes).reshape(middle_len, int(num_tables), int(k_bits)) > 0
    key_code = _pack_simhash_bits(key_bits, int(k_bits))

    q = query_group.to(hyperplanes.dtype)
    q = q / q.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-6)
    q_bits = torch.matmul(q, hyperplanes).reshape(num_query_heads, int(num_tables), int(k_bits)) > 0
    q_code = _pack_simhash_bits(q_bits, int(k_bits))

    collision_counts = (q_code[:, None, :] == key_code[None, :, :]).sum(dim=-1).to(torch.int16)
    candidate_local = collision_counts >= int(collision_threshold)
    candidate_ids = torch.arange(offload_start, offload_end, dtype=torch.long, device=query_group.device)
    # `candidate_ids` is the index base for all heads. Per-head candidate masks are in collision_counts.
    return collision_counts, candidate_ids, offload_start, offload_end


def _get_magicpig_prompt_key_hash_cache(
    *,
    full_attn_cache,
    key_group: torch.Tensor,
    layer_idx: int,
    batch_idx: int,
    kv_head_idx: int,
    prompt_len: int,
    k_bits: int,
    num_tables: int,
    sink_keep: int,
    local_keep: int,
    hyperplanes: torch.Tensor,
    hash_scope_tag: str = "",
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Cache the prompt-middle key hash codes.

    The official MagicPIG path builds the key hash table during prefill and
    reuses it during decode. This cache keeps the source-port semantics while
    avoiding repeated prompt key hashing at every generated token.
    """
    prompt_len = max(0, min(int(prompt_len), int(key_group.shape[0])))
    sink_keep = max(0, int(sink_keep))
    local_keep = max(0, int(local_keep))
    offload_start = min(sink_keep, prompt_len)
    offload_end = max(offload_start, prompt_len - local_keep)
    middle_len = max(0, offload_end - offload_start)
    cache_key = (
        str(key_group.device),
        str(hyperplanes.dtype),
        int(layer_idx),
        int(batch_idx),
        int(kv_head_idx),
        int(prompt_len),
        int(key_group.shape[-1]),
        int(k_bits),
        int(num_tables),
        int(sink_keep),
        int(local_keep),
        str(hash_scope_tag),
    )
    cache = getattr(full_attn_cache, "magicpig_prompt_key_hash_cache", None)
    if cache is None:
        cache = {}
        full_attn_cache.magicpig_prompt_key_hash_cache = cache
    if cache_key in cache:
        return cache[cache_key]

    if middle_len <= 0:
        key_code = torch.empty((0, int(num_tables)), dtype=torch.int16, device=key_group.device)
        candidate_ids = torch.empty((0,), dtype=torch.long, device=key_group.device)
        cache[cache_key] = (key_code, candidate_ids, int(offload_start), int(offload_end))
        return cache[cache_key]

    middle_key = key_group[offload_start:offload_end].to(hyperplanes.dtype)
    avg_key = middle_key.mean(dim=0, keepdim=True)
    centered_key = middle_key - avg_key
    key_bits = torch.matmul(centered_key, hyperplanes).reshape(middle_len, int(num_tables), int(k_bits)) > 0
    key_code = _pack_simhash_bits(key_bits, int(k_bits))
    candidate_ids = torch.arange(offload_start, offload_end, dtype=torch.long, device=key_group.device)
    cache[cache_key] = (key_code, candidate_ids, int(offload_start), int(offload_end))
    return cache[cache_key]


def _magicpig_collision_counts_from_key_code(
    *,
    query_group: torch.Tensor,
    key_code: torch.Tensor,
    hyperplanes: torch.Tensor,
    k_bits: int,
    num_tables: int,
) -> torch.Tensor:
    num_query_heads = int(query_group.shape[0])
    if key_code.numel() == 0:
        return torch.zeros((num_query_heads, 0), dtype=torch.int16, device=query_group.device)
    q = query_group.to(hyperplanes.dtype)
    q = q / q.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-6)
    q_bits = torch.matmul(q, hyperplanes).reshape(num_query_heads, int(num_tables), int(k_bits)) > 0
    q_code = _pack_simhash_bits(q_bits, int(k_bits))
    return (q_code[:, None, :] == key_code[None, :, :]).sum(dim=-1).to(torch.int16)


def _hash_indices(indices: torch.Tensor) -> str:
    if indices.numel() == 0:
        return hashlib.sha256(b"").hexdigest()[:16]
    arr = indices.detach().to(torch.int64).cpu().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def _magicpig_importance_selection_weight(
    *,
    raw_dot: torch.Tensor,
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    k_bits: int,
    num_tables: int,
) -> torch.Tensor:
    """MagicPIG source importance-correction selection probability.

    Official sparse_attention/test.py applies:
      cos = qk / (||q|| * ||k||)
      p = 1 - arccos(cos) / pi
      selected_prob = 1 - (1 - p**K)**L - L * (1 - p**K)**(L - 1) * p**K
    and subtracts log(selected_prob + 1e-4) from selected offloaded logits.
    """
    q_norm = query_states.to(torch.float32).norm(p=2, dim=-1, keepdim=True).clamp_min(1e-6)
    k_norm = key_states.to(torch.float32).norm(p=2, dim=-1).unsqueeze(2).clamp_min(1e-6)
    cosine = (raw_dot / (q_norm * k_norm)).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    collision_prob = (1.0 - torch.arccos(cosine) / math.pi).clamp(0.0, 1.0)
    table_hit_prob = collision_prob.pow(int(k_bits))
    miss_prob = (1.0 - table_hit_prob).clamp(0.0, 1.0)
    selected_prob = 1.0 - miss_prob.pow(int(num_tables))
    selected_prob = selected_prob - float(num_tables) * miss_prob.pow(max(int(num_tables) - 1, 0)) * table_hit_prob
    return selected_prob.clamp_min(0.0)


def _magicpig_prompt_middle_avg(
    key_group: torch.Tensor,
    *,
    prompt_len: int,
    sink_keep: int,
    local_keep: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    prompt_len = max(0, min(int(prompt_len), int(key_group.shape[0])))
    offload_start = min(max(0, int(sink_keep)), prompt_len)
    offload_end = max(offload_start, prompt_len - max(0, int(local_keep)))
    if offload_end <= offload_start:
        return torch.zeros((1, int(key_group.shape[-1])), dtype=dtype, device=key_group.device)
    return key_group[offload_start:offload_end].to(dtype).mean(dim=0, keepdim=True)


def _fixed_indices_source_faithful(cur_len: int, prompt_len: int, sink_keep: int, local_keep: int, gen_keep: int) -> list[int]:
    sink = list(range(min(int(sink_keep), int(cur_len))))
    local_start = max(int(sink_keep), int(prompt_len) - int(local_keep))
    local = list(range(local_start, int(prompt_len))) if int(prompt_len) > local_start else []
    generated_count = max(0, int(cur_len) - int(prompt_len))
    keep_gen = min(int(gen_keep), generated_count)
    gen = list(range(int(cur_len) - keep_gen, int(cur_len))) if keep_gen > 0 else []
    return list(dict.fromkeys([x for x in sink + local + gen if 0 <= x < int(cur_len)]))


def _fixed_keep_split_counts(cur_len: int, prompt_len: int, sink_keep: int, local_keep: int, gen_keep: int) -> dict:
    sink = list(range(min(int(sink_keep), int(cur_len))))
    local_start = max(int(sink_keep), int(prompt_len) - int(local_keep))
    local = list(range(local_start, int(prompt_len))) if int(prompt_len) > local_start else []
    generated_count = max(0, int(cur_len) - int(prompt_len))
    keep_gen = min(int(gen_keep), generated_count)
    gen = list(range(int(cur_len) - keep_gen, int(cur_len))) if keep_gen > 0 else []
    return {
        "fixed_sink_count": len([x for x in sink if 0 <= x < int(cur_len)]),
        "fixed_local_count": len([x for x in local if 0 <= x < int(cur_len)]),
        "fixed_generated_count": len([x for x in gen if 0 <= x < int(cur_len)]),
    }


def _append_unique(items: list, value) -> None:
    if value not in items:
        items.append(value)


def _magicpig_runtime_stats(full_attn_cache, magicpig_config: dict) -> dict:
    stats = getattr(full_attn_cache, "magicpig_runtime_stats", None)
    if stats is None:
        stats = {
            "method_name": str(magicpig_config.get("method_name", "magicpig_lsh")),
            "variant": str(magicpig_config.get("variant", "source_faithful")),
            "random_projector_scope": str(
                magicpig_config.get("random_projector_scope", "system_global_shared")
            ),
            "hash_table_scope": str(
                magicpig_config.get("hash_table_scope", "per_layer_request_kv_head_lsh_table")
            ),
            "per_kv_head_hash_table": bool(magicpig_config.get("per_kv_head_hash_table", True)),
            "query_head_to_kv_head_mapping": str(
                magicpig_config.get(
                    "query_head_to_kv_head_mapping",
                    "floor(query_head / (num_attention_heads / num_key_value_heads))",
                )
            ),
            "lsh_k": int(magicpig_config.get("lsh_k", 10)),
            "lsh_l": int(magicpig_config.get("lsh_l", 150)),
            "collision_threshold": int(magicpig_config.get("collision_threshold", 2)),
            "sink_keep": int(magicpig_config.get("sink_keep", 4)),
            "local_keep": int(magicpig_config.get("local_keep", 64)),
            "gen_keep": int(magicpig_config.get("gen_keep", 256)),
            "full_attention_layers_config": [
                int(x) for x in magicpig_config.get("full_attention_layers", [])
            ],
            "importance_correction": bool(magicpig_config.get("importance_correction", False)),
            "importance_correction_scope": str(
                magicpig_config.get(
                    "importance_correction_scope", "official_offloaded_lsh_candidates_only"
                )
            ),
            "implementation_generation": str(magicpig_config.get("implementation_generation", "mp3_old")),
            "source_path": str(magicpig_config.get("source_path", "")),
            "key_space_for_hash": str(
                magicpig_config.get("key_space_for_hash", "centered_prompt_middle_key")
            ),
            "key_space_for_attention_logits": str(
                magicpig_config.get("key_space_for_attention_logits", "raw_key")
            ),
            "key_space_for_correction_dot": str(
                magicpig_config.get("key_space_for_correction_dot", "raw_key")
            ),
            "key_space_for_correction_norm": str(
                magicpig_config.get("key_space_for_correction_norm", "raw_key")
            ),
            "query_space_for_hash": str(
                magicpig_config.get("query_space_for_hash", "raw_query_l2_normalized")
            ),
            "query_space_for_attention_logits": str(
                magicpig_config.get("query_space_for_attention_logits", "raw_query")
            ),
            "value_centering": str(magicpig_config.get("value_centering", "raw_value")),
            "fixed_tokens_corrected_or_not": str(
                magicpig_config.get("fixed_tokens_corrected_or_not", "not_corrected")
            ),
            "records": 0,
            "sparse_records": 0,
            "full_records": 0,
            "sum_total_visible_count": 0,
            "sum_sparse_visible_count": 0,
            "sum_full_visible_count": 0,
            "sum_lsh_candidate_count": 0,
            "sum_fixed_keep_count": 0,
            "sum_fixed_sink_count": 0,
            "sum_fixed_local_count": 0,
            "sum_fixed_generated_count": 0,
            "sum_correction_candidate_count": 0,
            "min_visible_count": None,
            "max_visible_count": None,
            "full_attention_layers_seen": [],
            "sparse_layers_seen": [],
            "projector_blocks_seen": [],
            "first_sparse_layer_idx": None,
            "first_sparse_layer_head_hashes": [],
            "first_sparse_layer_head_visible_counts": [],
        }
        full_attn_cache.magicpig_runtime_stats = stats
    return stats


def _update_magicpig_runtime_avgs(stats: dict) -> None:
    records = max(int(stats.get("records", 0)), 1)
    sparse_records = max(int(stats.get("sparse_records", 0)), 1)
    full_records = max(int(stats.get("full_records", 0)), 1)
    stats["avg_total_visible_count"] = float(stats["sum_total_visible_count"]) / float(records)
    stats["avg_sparse_visible_count"] = float(stats["sum_sparse_visible_count"]) / float(sparse_records)
    stats["avg_full_visible_count"] = float(stats["sum_full_visible_count"]) / float(full_records)
    stats["avg_lsh_candidate_count"] = float(stats["sum_lsh_candidate_count"]) / float(sparse_records)
    stats["avg_fixed_keep_count"] = float(stats["sum_fixed_keep_count"]) / float(sparse_records)
    stats["avg_fixed_sink_count"] = float(stats["sum_fixed_sink_count"]) / float(sparse_records)
    stats["avg_fixed_local_count"] = float(stats["sum_fixed_local_count"]) / float(sparse_records)
    stats["avg_fixed_generated_count"] = float(stats["sum_fixed_generated_count"]) / float(sparse_records)
    stats["avg_correction_candidate_count"] = (
        float(stats["sum_correction_candidate_count"]) / float(sparse_records)
    )


def _record_magicpig_full_runtime(
    *,
    full_attn_cache,
    magicpig_config: dict,
    layer_idx: int,
    valid_len: torch.Tensor,
    num_heads: int,
) -> None:
    stats = _magicpig_runtime_stats(full_attn_cache, magicpig_config)
    _append_unique(stats["full_attention_layers_seen"], int(layer_idx))
    records = int(valid_len.numel()) * int(num_heads)
    visible_sum = int(valid_len.to(torch.int64).sum().item()) * int(num_heads)
    stats["records"] += records
    stats["full_records"] += records
    stats["sum_total_visible_count"] += visible_sum
    stats["sum_full_visible_count"] += visible_sum
    for value in valid_len.detach().cpu().tolist():
        count = int(value)
        stats["min_visible_count"] = count if stats["min_visible_count"] is None else min(stats["min_visible_count"], count)
        stats["max_visible_count"] = count if stats["max_visible_count"] is None else max(stats["max_visible_count"], count)
    _update_magicpig_runtime_avgs(stats)


def _record_magicpig_sparse_runtime(
    *,
    full_attn_cache,
    magicpig_config: dict,
    layer_idx: int,
    head_metrics: list[dict],
) -> None:
    stats = _magicpig_runtime_stats(full_attn_cache, magicpig_config)
    _append_unique(stats["sparse_layers_seen"], int(layer_idx))
    _append_unique(stats["projector_blocks_seen"], int(layer_idx) // 16)
    for metrics in head_metrics:
        if metrics is None:
            continue
        visible = int(metrics.get("final_total_visible", 0))
        stats["records"] += 1
        stats["sparse_records"] += 1
        stats["sum_total_visible_count"] += visible
        stats["sum_sparse_visible_count"] += visible
        stats["sum_lsh_candidate_count"] += int(metrics.get("official_lsh_candidate_count", 0))
        stats["sum_fixed_keep_count"] += int(metrics.get("fixed_keep_count", 0))
        stats["sum_fixed_sink_count"] += int(metrics.get("fixed_sink_count", 0))
        stats["sum_fixed_local_count"] += int(metrics.get("fixed_local_count", 0))
        stats["sum_fixed_generated_count"] += int(metrics.get("fixed_generated_count", 0))
        stats["sum_correction_candidate_count"] += int(
            metrics.get("importance_correction_candidate_count", 0)
        )
        stats["min_visible_count"] = visible if stats["min_visible_count"] is None else min(stats["min_visible_count"], visible)
        stats["max_visible_count"] = visible if stats["max_visible_count"] is None else max(stats["max_visible_count"], visible)
    if stats.get("first_sparse_layer_idx") is None:
        stats["first_sparse_layer_idx"] = int(layer_idx)
        stats["first_sparse_layer_head_hashes"] = [
            str(metrics.get("selected_token_hash", ""))
            for metrics in head_metrics
            if metrics is not None
        ]
        stats["first_sparse_layer_head_visible_counts"] = [
            int(metrics.get("final_total_visible", 0))
            for metrics in head_metrics
            if metrics is not None
        ]
    _update_magicpig_runtime_avgs(stats)


def _select_magicpig_head(
    *,
    collision_counts: torch.Tensor,
    candidate_ids: torch.Tensor,
    fixed_indices: list[int],
    cur_len: int,
    target_total_visible: int | None,
    threshold: int,
    fill_policy: str,
    truncate_policy: str,
) -> tuple[torch.Tensor, dict]:
    selected = torch.zeros(int(cur_len), dtype=torch.bool, device=collision_counts.device)
    fixed_clean = [int(x) for x in fixed_indices if 0 <= int(x) < int(cur_len)]
    if fixed_clean:
        selected[torch.tensor(fixed_clean, dtype=torch.long, device=collision_counts.device)] = True

    if collision_counts.numel() > 0:
        official_mask = collision_counts >= int(threshold)
        if official_mask.any():
            selected[candidate_ids[official_mask]] = True

    official_lsh_count = int((collision_counts >= int(threshold)).sum().item()) if collision_counts.numel() > 0 else 0
    before_budget_count = int(selected.sum().item())
    after_truncate_count = before_budget_count
    after_fill_count = before_budget_count
    target = None if target_total_visible is None else max(len(fixed_clean), min(int(target_total_visible), int(cur_len)))

    if target is not None:
        fixed_mask = torch.zeros_like(selected)
        if fixed_clean:
            fixed_mask[torch.tensor(fixed_clean, dtype=torch.long, device=selected.device)] = True
        dynamic_mask = selected & (~fixed_mask)
        dynamic_ids = torch.nonzero(dynamic_mask, as_tuple=False).squeeze(-1)
        dynamic_target = max(0, int(target) - int(fixed_mask.sum().item()))
        if dynamic_ids.numel() > dynamic_target:
            # Official C++ emits a set, not a global score. For deterministic budget matching,
            # use collision evidence first, then token index.
            dynamic_counts = collision_counts[dynamic_ids - int(candidate_ids[0])] if candidate_ids.numel() > 0 else torch.zeros_like(dynamic_ids, dtype=torch.int16)
            order = sorted(
                zip(dynamic_ids.detach().cpu().tolist(), dynamic_counts.detach().cpu().tolist()),
                key=lambda item: (-int(item[1]), int(item[0])),
            )
            keep = [idx for idx, _count in order[:dynamic_target]]
            selected = fixed_mask.clone()
            if keep:
                selected[torch.tensor(keep, dtype=torch.long, device=selected.device)] = True
            after_truncate_count = int(selected.sum().item())
        elif dynamic_ids.numel() < dynamic_target and str(fill_policy) == "relaxed_collision_fill":
            selected_dynamic = set(int(x) for x in dynamic_ids.detach().cpu().tolist())
            needed = dynamic_target - int(dynamic_ids.numel())
            relaxed = []
            if candidate_ids.numel() > 0:
                for idx, count in zip(candidate_ids.detach().cpu().tolist(), collision_counts.detach().cpu().tolist()):
                    idx = int(idx)
                    count = int(count)
                    if idx in selected_dynamic or idx in fixed_clean:
                        continue
                    if count >= 1:
                        relaxed.append((idx, count))
            relaxed.sort(key=lambda item: (-int(item[1]), int(item[0])))
            fill_ids = [idx for idx, _count in relaxed[:needed]]
            if fill_ids:
                selected[torch.tensor(fill_ids, dtype=torch.long, device=selected.device)] = True
            after_fill_count = int(selected.sum().item())

    final_count = int(selected.sum().item())
    selected_ids = torch.nonzero(selected, as_tuple=False).squeeze(-1)
    return selected, {
        "fixed_keep_count": int(len(fixed_clean)),
        "official_lsh_candidate_count": official_lsh_count,
        "before_budget_count": before_budget_count,
        "after_truncate_count": int(after_truncate_count),
        "after_fill_count": int(after_fill_count),
        "final_total_visible": final_count,
        "target_total_visible": int(target) if target is not None else final_count,
        "budget_delta": final_count - (int(target) if target is not None else final_count),
        "fill_policy": str(fill_policy),
        "truncate_policy": str(truncate_policy),
        "selected_token_hash": _hash_indices(selected_ids),
    }


def _record_magicpig_visible_audit(
    *,
    full_attn_cache,
    attn_scores: torch.Tensor,
    selected_mask: torch.Tensor,
    layer_idx: int,
    prompt_len: int,
    generated_count: int,
    head_metrics: list[dict],
    method_family: str,
    score_note: str,
) -> None:
    recorder = getattr(full_attn_cache, "visible_audit_recorder", None)
    step_idx = max(0, int(generated_count) - 1)
    if recorder is None or not recorder.wants_step(step_idx):
        return
    with torch.no_grad():
        probs = F.softmax(attn_scores[0, :, 0].to(torch.float32), dim=-1)
        prompt_len = max(0, min(int(prompt_len), int(probs.shape[-1])))
        for head_idx in range(probs.shape[0]):
            mask = selected_mask[head_idx].to(torch.bool)
            token_ids = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            token_ids, _ = torch.sort(token_ids)
            weights = probs[head_idx].index_select(0, token_ids) if token_ids.numel() > 0 else torch.empty(0, device=probs.device)
            token_types = []
            for tid in token_ids.detach().cpu().tolist():
                tid = int(tid)
                if tid < 4:
                    token_types.append("sink")
                elif tid >= prompt_len:
                    token_types.append("generated")
                elif tid >= max(4, prompt_len - 64):
                    token_types.append("local")
                else:
                    token_types.append("lsh_candidate")
            metrics = dict(head_metrics[head_idx])
            metrics.update(
                {
                    "selected_token_hash": _hash_indices(token_ids),
                    "selected_softmax_mass": float(weights.sum().item()) if weights.numel() > 0 else 0.0,
                }
            )
            recorder.record(
                method_family=method_family,
                decode_step=step_idx,
                layer_idx=layer_idx,
                group_idx=head_idx,
                kv_head_idx=int(metrics.get("kv_head_idx", head_idx)),
                head_start=head_idx,
                visible_tokens=int(token_ids.numel()),
                selected_token_ids=[int(x) for x in token_ids.detach().cpu().tolist()],
                selected_token_types=token_types,
                selected_token_weights_mean=weights.detach().cpu().tolist(),
                generated_count=generated_count,
                retrieval_clusters=[],
                score_note=score_note,
                extra_metrics=metrics,
            )


def magicpig_lsh_decode_attn(
    query_states,
    key_states,
    value_states,
    layer_idx,
    full_attn_cache,
    magicpig_config,
):
    valid_len = (
        full_attn_cache.valid_length
        if layer_idx == full_attn_cache.layer_num - 1
        else full_attn_cache.valid_length + 1
    )
    max_valid_len = int(valid_len.max().item()) if torch.is_tensor(valid_len) else int(valid_len)
    bsz = int(query_states.shape[0])
    num_heads_before_transpose = int(query_states.shape[2])

    prompt_lengths = getattr(full_attn_cache, "prompt_length", None)
    if prompt_lengths is None:
        prompt_lengths = torch.full((bsz,), max_valid_len, dtype=torch.int32, device=query_states.device)
    prompt_lengths = prompt_lengths.to(query_states.device)
    valid_len = valid_len.to(query_states.device) if torch.is_tensor(valid_len) else torch.full(
        (bsz,), int(valid_len), dtype=torch.int32, device=query_states.device
    )

    full_attention_layers = [int(x) for x in magicpig_config.get("full_attention_layers", [])]
    if int(layer_idx) in full_attention_layers:
        _record_magicpig_full_runtime(
            full_attn_cache=full_attn_cache,
            magicpig_config=magicpig_config,
            layer_idx=layer_idx,
            valid_len=valid_len,
            num_heads=num_heads_before_transpose,
        )
        return full_decode_attn(query_states, key_states, value_states, layer_idx, full_attn_cache)

    variant = str(magicpig_config.get("variant", "source_faithful"))
    retrieval_ratio = float(magicpig_config.get("retrieval_budget", 0.018))
    prompt_lengths_for_fallback = prompt_lengths
    if variant != "source_faithful" and prompt_lengths_for_fallback is not None:
        valid_len_for_fallback = valid_len
        if _all_rows_retro_default_full_fallback(
            prompt_lengths=prompt_lengths_for_fallback,
            valid_len=valid_len_for_fallback,
            retrieval_budget=retrieval_ratio,
        ):
            return full_decode_attn(query_states, key_states, value_states, layer_idx, full_attn_cache)

    query_states = query_states.transpose(1, 2).contiguous()
    key_states = key_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()
    value_states = value_states[:, :max_valid_len, :, :].transpose(1, 2).contiguous()

    num_heads = int(query_states.shape[1])
    num_kv_heads = int(key_states.shape[1])
    heads_per_kv = num_heads // num_kv_heads
    value_states_rep = _repeat_kv(value_states, heads_per_kv)
    key_states_rep = _repeat_kv(key_states, heads_per_kv)
    head_dim = int(query_states.shape[-1])
    scale = 1.0 / math.sqrt(float(head_dim))

    k_bits = int(magicpig_config.get("lsh_k", 10))
    num_tables = int(magicpig_config.get("lsh_l", 150))
    seed = int(magicpig_config.get("seed", 42))
    sink_keep = int(magicpig_config.get("sink_keep", 4))
    local_keep = int(magicpig_config.get("local_keep", 64))
    gen_keep = int(magicpig_config.get("gen_keep", 1024))
    threshold = int(magicpig_config.get("collision_threshold", 2))
    fill_policy = str(magicpig_config.get("fill_policy", "no_fill"))
    truncate_policy = str(magicpig_config.get("truncate_policy", "collision_count_desc_token_asc"))
    importance_correction = bool(magicpig_config.get("importance_correction", False))
    importance_eps = float(magicpig_config.get("importance_correction_eps", 1e-4))
    projector_scope = str(magicpig_config.get("random_projector_scope", "system_global_shared"))

    output_rows = []
    for bdx in range(bsz):
        cur_len = int(valid_len[bdx].item())
        prompt_len = max(0, min(int(prompt_lengths[bdx].item()), cur_len))
        generated_count = max(0, cur_len - prompt_len)
        selected_mask = torch.zeros((num_heads, cur_len), dtype=torch.bool, device=query_states.device)
        correction_mask = torch.zeros((num_heads, cur_len), dtype=torch.bool, device=query_states.device)
        head_metrics = [None for _ in range(num_heads)]

        if variant == "source_faithful":
            forced_indices = _fixed_indices_source_faithful(cur_len, prompt_len, sink_keep, local_keep, gen_keep)
            target_total_visible = None
            budget_components = {}
        else:
            forced_indices, target_total_visible, _static, _gen_visible, _forced_count, budget_components = (
                _signexpglobal_retro_default_forced_indices_and_budget(
                    prompt_len=prompt_len,
                    cur_len=cur_len,
                    retrieval_budget=retrieval_ratio,
                    preserve_mode="retro_steady_gen",
                )
            )
        fixed_split_counts = _fixed_keep_split_counts(cur_len, prompt_len, sink_keep, local_keep, gen_keep)

        for kv_head_idx in range(num_kv_heads):
            head_start = kv_head_idx * heads_per_kv
            head_end = head_start + heads_per_kv
            q_group = query_states[bdx, head_start:head_end, 0, :]
            k_group = key_states[bdx, kv_head_idx, :cur_len, :]
            hyperplanes = _magicpig_hash_hyperplanes(
                full_attn_cache,
                device=query_states.device,
                dtype=query_states.dtype,
                head_dim=head_dim,
                k_bits=k_bits,
                num_tables=num_tables,
                seed=seed,
                scope=projector_scope,
                layer_idx=layer_idx,
                num_kv_heads=num_kv_heads,
                kv_head_idx=kv_head_idx,
            )
            hash_scope_tag = (
                f"{projector_scope}:layer{int(layer_idx)}:"
                f"block{int(layer_idx) // 16}:kv{int(kv_head_idx)}:seed{int(seed)}"
            )
            key_code, candidate_ids, offload_start, offload_end = _get_magicpig_prompt_key_hash_cache(
                full_attn_cache=full_attn_cache,
                key_group=k_group,
                layer_idx=layer_idx,
                batch_idx=bdx,
                kv_head_idx=kv_head_idx,
                prompt_len=prompt_len,
                k_bits=k_bits,
                num_tables=num_tables,
                sink_keep=sink_keep,
                local_keep=local_keep,
                hyperplanes=hyperplanes,
                hash_scope_tag=hash_scope_tag,
            )
            collision_counts = _magicpig_collision_counts_from_key_code(
                query_group=q_group,
                key_code=key_code,
                hyperplanes=hyperplanes,
                k_bits=k_bits,
                num_tables=num_tables,
            )
            for local_head, head_idx in enumerate(range(head_start, head_end)):
                selected, metrics = _select_magicpig_head(
                    collision_counts=collision_counts[local_head],
                    candidate_ids=candidate_ids,
                    fixed_indices=forced_indices,
                    cur_len=cur_len,
                    target_total_visible=target_total_visible,
                    threshold=threshold,
                    fill_policy=fill_policy,
                    truncate_policy=truncate_policy,
                )
                selected_mask[head_idx] = selected
                if importance_correction and candidate_ids.numel() > 0 and collision_counts.numel() > 0:
                    official_mask = collision_counts[local_head] >= int(threshold)
                    if official_mask.any():
                        correction_ids = candidate_ids[official_mask]
                        correction_ids = correction_ids[selected[correction_ids]]
                        if correction_ids.numel() > 0:
                            correction_mask[head_idx, correction_ids] = True
                metrics.update(
                    {
                        "lsh_k": k_bits,
                        "lsh_l": num_tables,
                        "collision_threshold": threshold,
                        "offload_start": int(offload_start),
                        "offload_end": int(offload_end),
                        "middle_token_count": int(max(0, offload_end - offload_start)),
                        "source_port_variant": variant,
                        "method_name": str(magicpig_config.get("method_name", "magicpig_lsh")),
                        "kv_head_idx": int(kv_head_idx),
                        "query_head_idx": int(head_idx),
                        "heads_per_kv": int(heads_per_kv),
                        "query_to_kv_head_rule": "floor(query_head / heads_per_kv)",
                        "random_projector_scope": projector_scope,
                        "hash_scope_tag": hash_scope_tag,
                        "hash_table_scope": str(
                            magicpig_config.get(
                                "hash_table_scope", "per_layer_request_kv_head_lsh_table"
                            )
                        ),
                        "per_kv_head_hash_table": bool(
                            magicpig_config.get("per_kv_head_hash_table", True)
                        ),
                        "full_attention_layers": full_attention_layers,
                        "importance_correction": bool(importance_correction),
                        "importance_correction_scope": "offloaded_lsh_candidates_only",
                        "implementation_generation": str(
                            magicpig_config.get("implementation_generation", "mp3_old")
                        ),
                        "key_space_for_hash": str(
                            magicpig_config.get("key_space_for_hash", "centered_prompt_middle_key")
                        ),
                        "key_space_for_attention_logits": str(
                            magicpig_config.get("key_space_for_attention_logits", "raw_key")
                        ),
                        "key_space_for_correction_dot": str(
                            magicpig_config.get("key_space_for_correction_dot", "raw_key")
                        ),
                        "key_space_for_correction_norm": str(
                            magicpig_config.get("key_space_for_correction_norm", "raw_key")
                        ),
                        "query_space_for_hash": str(
                            magicpig_config.get("query_space_for_hash", "raw_query_l2_normalized")
                        ),
                        "query_space_for_attention_logits": str(
                            magicpig_config.get("query_space_for_attention_logits", "raw_query")
                        ),
                        "value_centering": str(magicpig_config.get("value_centering", "raw_value")),
                        "fixed_tokens_corrected_or_not": str(
                            magicpig_config.get("fixed_tokens_corrected_or_not", "not_corrected")
                        ),
                        "importance_correction_candidate_count": (
                            int(correction_mask[head_idx].sum().item()) if importance_correction else 0
                        ),
                    }
                )
                metrics.update(fixed_split_counts)
                metrics.update({f"budget_{k}": v for k, v in dict(budget_components).items()})
                head_metrics[head_idx] = metrics

        _record_magicpig_sparse_runtime(
            full_attn_cache=full_attn_cache,
            magicpig_config=magicpig_config,
            layer_idx=layer_idx,
            head_metrics=head_metrics,
        )

        key_space_for_attention = str(
            magicpig_config.get("key_space_for_attention_logits", "raw_key")
        )
        key_space_for_correction_dot = str(
            magicpig_config.get("key_space_for_correction_dot", key_space_for_attention)
        )
        key_space_for_correction_norm = str(
            magicpig_config.get("key_space_for_correction_norm", key_space_for_correction_dot)
        )
        wants_centered_key = any(
            x in {
                "centered_key_all_sparse_tokens",
                "official_centered_key",
                "centered_by_prompt_middle_avg",
            }
            for x in (
                key_space_for_attention,
                key_space_for_correction_dot,
                key_space_for_correction_norm,
            )
        )

        centered_key_rep = None
        if wants_centered_key:
            centered_key = key_states[bdx : bdx + 1, :, :cur_len, :].clone()
            for kv_head_idx in range(num_kv_heads):
                avg_key = _magicpig_prompt_middle_avg(
                    key_states[bdx, kv_head_idx, :cur_len, :],
                    prompt_len=prompt_len,
                    sink_keep=sink_keep,
                    local_keep=local_keep,
                    dtype=centered_key.dtype,
                )
                centered_key[0, kv_head_idx, :, :] = centered_key[0, kv_head_idx, :, :] - avg_key
            centered_key_rep = _repeat_kv(centered_key, heads_per_kv)

        raw_key_rep = key_states_rep[bdx : bdx + 1, :, :cur_len, :]
        if key_space_for_attention in {
            "centered_key_all_sparse_tokens",
            "official_centered_key",
            "centered_by_prompt_middle_avg",
        }:
            key_for_attention = centered_key_rep
        elif key_space_for_attention == "raw_key":
            key_for_attention = raw_key_rep
        else:
            raise ValueError(f"Unsupported MagicPIG attention key space: {key_space_for_attention}")

        cur_attn = torch.matmul(
            query_states[bdx : bdx + 1, :, :, :],
            key_for_attention.transpose(2, 3),
        ) * scale

        _record_magicpig_visible_audit(
            full_attn_cache=full_attn_cache,
            attn_scores=cur_attn,
            selected_mask=selected_mask,
            layer_idx=layer_idx,
            prompt_len=prompt_len,
            generated_count=generated_count,
            head_metrics=head_metrics,
            method_family=str(magicpig_config.get("method_name", f"magicpig_official_lsh_{variant}")),
            score_note=(
                "MagicPIG official-source-port candidate generation: mean-centered prompt middle keys, "
                "SimHash bucket collision threshold, fixed keep, "
                f"attention key space={key_space_for_attention}, and "
                + (
                    "importance-corrected sparse softmax on offloaded LSH candidates."
                    if importance_correction
                    else "standard sparse softmax on selected tokens."
                )
            ),
        )

        if importance_correction and correction_mask.any():
            cur_attn = cur_attn.to(torch.float32)
            if key_space_for_correction_dot in {
                "centered_key_all_sparse_tokens",
                "official_centered_key",
                "centered_by_prompt_middle_avg",
            }:
                key_for_correction_dot = centered_key_rep
            elif key_space_for_correction_dot == "raw_key":
                key_for_correction_dot = raw_key_rep
            else:
                raise ValueError(
                    f"Unsupported MagicPIG correction-dot key space: {key_space_for_correction_dot}"
                )
            if key_space_for_correction_norm in {
                "centered_key_all_sparse_tokens",
                "official_centered_key",
                "centered_by_prompt_middle_avg",
            }:
                key_for_correction_norm = centered_key_rep
            elif key_space_for_correction_norm == "raw_key":
                key_for_correction_norm = raw_key_rep
            else:
                raise ValueError(
                    f"Unsupported MagicPIG correction-norm key space: {key_space_for_correction_norm}"
                )
            raw_dot = torch.matmul(
                query_states[bdx : bdx + 1, :, :, :],
                key_for_correction_dot.transpose(2, 3),
            )
            selection_weight = _magicpig_importance_selection_weight(
                raw_dot=raw_dot,
                query_states=query_states[bdx : bdx + 1, :, :, :],
                key_states=key_for_correction_norm,
                k_bits=k_bits,
                num_tables=num_tables,
            )
            correction_view = correction_mask.unsqueeze(0).unsqueeze(2)
            cur_attn[correction_view] = cur_attn[correction_view] - torch.log(
                selection_weight[correction_view] + importance_eps
            )
        cur_mask = selected_mask.unsqueeze(0).unsqueeze(2)
        min_value = torch.tensor(torch.finfo(cur_attn.dtype).min, dtype=cur_attn.dtype, device=cur_attn.device)
        cur_attn[~cur_mask] = min_value
        cur_probs = F.softmax(cur_attn, dim=-1, dtype=torch.float32).to(query_states.dtype)
        cur_value = value_states_rep[bdx : bdx + 1, :, :cur_len, :]
        output_rows.append(torch.matmul(cur_probs, cur_value))

    return torch.cat(output_rows, dim=0).transpose(1, 2).contiguous()
