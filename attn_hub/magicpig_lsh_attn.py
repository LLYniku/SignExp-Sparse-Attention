import hashlib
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


def _pack_simhash_bits(bits: torch.Tensor, k_bits: int) -> torch.Tensor:
    if k_bits > 15:
        raise ValueError("MagicPIG source port stores packed hash codes in int16, so K must be <= 15")
    weights = (2 ** torch.arange(k_bits, device=bits.device, dtype=torch.int16)).view(
        *([1] * (bits.dim() - 1)),
        k_bits,
    )
    return (bits.to(torch.int16) * weights).sum(dim=-1).to(torch.int16)


def _build_magicpig_bucket_index(key_code: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a per-table bucket index for exact MagicPIG LSH lookup.

    `key_code` is [middle_len, num_tables]. Sorting each table by code gives
    compact bucket ranges that can be queried with searchsorted. This preserves
    the same LSH collision rule while avoiding a dense query-vs-all-token
    comparison at every decode step.
    """
    if key_code.numel() == 0:
        num_tables = int(key_code.shape[1]) if key_code.dim() == 2 else 0
        empty_codes = torch.empty((num_tables, 0), dtype=torch.int16, device=key_code.device)
        empty_pos = torch.empty((num_tables, 0), dtype=torch.int32, device=key_code.device)
        return empty_codes, empty_pos
    codes_by_table = key_code.transpose(0, 1).contiguous()
    sorted_codes, sorted_local = torch.sort(codes_by_table, dim=1, stable=True)
    return sorted_codes.contiguous(), sorted_local.to(torch.int32).contiguous()


def _build_magicpig_bucket_index_all_kv(key_code: torch.Tensor, k_bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build bucket indices for all KV heads in one layer.

    `key_code` is [num_kv_heads, middle_len, num_tables]. The returned tensors are:
    - bucket_offsets: [num_kv_heads, num_tables, 2**K + 1]
    - flat_positions: [num_kv_heads, num_tables, middle_len]
    """
    num_codes = 1 << int(k_bits)
    if key_code.numel() == 0:
        num_kv_heads = int(key_code.shape[0]) if key_code.dim() == 3 else 0
        num_tables = int(key_code.shape[2]) if key_code.dim() == 3 else 0
        empty_offsets = torch.zeros((num_kv_heads, num_tables, num_codes + 1), dtype=torch.int32, device=key_code.device)
        empty_pos = torch.empty((num_kv_heads, num_tables, 0), dtype=torch.int32, device=key_code.device)
        return empty_offsets, empty_pos
    num_kv_heads = int(key_code.shape[0])
    middle_len = int(key_code.shape[1])
    num_tables = int(key_code.shape[2])
    pos_dtype = torch.int16 if middle_len <= 32767 else torch.int32
    bucket_offsets = torch.empty((num_kv_heads, num_tables, num_codes + 1), dtype=torch.int32, device=key_code.device)
    flat_positions = torch.empty((num_kv_heads, num_tables, middle_len), dtype=pos_dtype, device=key_code.device)
    table_chunk = 16
    for table_start in range(0, num_tables, table_chunk):
        table_end = min(num_tables, table_start + table_chunk)
        codes_by_table = key_code[:, :, table_start:table_end].transpose(1, 2).contiguous()
        sorted_codes, sorted_local = torch.sort(codes_by_table, dim=2, stable=True)
        flat_positions[:, table_start:table_end, :] = sorted_local.to(pos_dtype)
        flat_codes = sorted_codes.reshape(-1, middle_len).to(torch.long)
        counts = torch.zeros((flat_codes.shape[0], num_codes), dtype=torch.int32, device=key_code.device)
        counts.scatter_add_(1, flat_codes, torch.ones_like(flat_codes, dtype=torch.int32))
        offsets = torch.empty((flat_codes.shape[0], num_codes + 1), dtype=torch.int32, device=key_code.device)
        offsets[:, 0] = 0
        offsets[:, 1:] = counts.cumsum(dim=1)
        bucket_offsets[:, table_start:table_end, :] = offsets.reshape(num_kv_heads, table_end - table_start, num_codes + 1)
        del codes_by_table, sorted_codes, sorted_local, flat_codes, counts, offsets
    return bucket_offsets.contiguous(), flat_positions.contiguous()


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
    """Cache the prompt-middle key hash bucket index.

    The official MagicPIG path builds the key hash table during prefill and
    reuses it during decode. This cache keeps the source-port semantics while
    avoiding repeated prompt key hashing and dense token comparisons at every
    generated token.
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
        sorted_codes = torch.empty((int(num_tables), 0), dtype=torch.int16, device=key_group.device)
        sorted_local = torch.empty((int(num_tables), 0), dtype=torch.int32, device=key_group.device)
        cache[cache_key] = (sorted_codes, sorted_local, int(offload_start), int(offload_end))
        return cache[cache_key]

    middle_key = key_group[offload_start:offload_end].to(hyperplanes.dtype)
    avg_key = middle_key.mean(dim=0, keepdim=True)
    centered_key = middle_key - avg_key
    key_bits = torch.matmul(centered_key, hyperplanes).reshape(middle_len, int(num_tables), int(k_bits)) > 0
    key_code = _pack_simhash_bits(key_bits, int(k_bits))
    sorted_codes, sorted_local = _build_magicpig_bucket_index(key_code)
    cache[cache_key] = (sorted_codes, sorted_local, int(offload_start), int(offload_end))
    return cache[cache_key]


def _get_magicpig_prompt_key_hash_cache_all_kv(
    *,
    full_attn_cache,
    key_groups: torch.Tensor,
    layer_idx: int,
    batch_idx: int,
    prompt_len: int,
    k_bits: int,
    num_tables: int,
    sink_keep: int,
    local_keep: int,
    hyperplanes: torch.Tensor,
    hash_scope_tag: str = "",
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Cache source-faithful MagicPIG hash buckets for all KV heads in a layer."""
    num_kv_heads = int(key_groups.shape[0])
    prompt_len = max(0, min(int(prompt_len), int(key_groups.shape[1])))
    sink_keep = max(0, int(sink_keep))
    local_keep = max(0, int(local_keep))
    offload_start = min(sink_keep, prompt_len)
    offload_end = max(offload_start, prompt_len - local_keep)
    middle_len = max(0, offload_end - offload_start)
    cache_key = (
        "all_kv",
        str(key_groups.device),
        str(hyperplanes.dtype),
        int(layer_idx),
        int(batch_idx),
        int(num_kv_heads),
        int(prompt_len),
        int(key_groups.shape[-1]),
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
        sorted_codes = torch.empty(
            (num_kv_heads, int(num_tables), 0),
            dtype=torch.int16,
            device=key_groups.device,
        )
        sorted_local = torch.empty(
            (num_kv_heads, int(num_tables), 0),
            dtype=torch.int32,
            device=key_groups.device,
        )
        cache[cache_key] = (sorted_codes, sorted_local, int(offload_start), int(offload_end))
        return cache[cache_key]

    middle_key = key_groups[:, offload_start:offload_end, :].to(hyperplanes.dtype)
    avg_key = middle_key.mean(dim=1, keepdim=True)
    centered_key = middle_key - avg_key
    table_chunk = 16
    key_code = torch.empty(
        num_kv_heads,
        middle_len,
        int(num_tables),
        dtype=torch.int16,
        device=key_groups.device,
    )
    for table_start in range(0, int(num_tables), table_chunk):
        table_end = min(int(num_tables), table_start + table_chunk)
        col_start = table_start * int(k_bits)
        col_end = table_end * int(k_bits)
        key_bits = torch.matmul(centered_key, hyperplanes[:, col_start:col_end]).reshape(
            num_kv_heads,
            middle_len,
            table_end - table_start,
            int(k_bits),
        ) > 0
        key_code[:, :, table_start:table_end] = _pack_simhash_bits(key_bits, int(k_bits))
        del key_bits
    bucket_offsets, flat_positions = _build_magicpig_bucket_index_all_kv(key_code, int(k_bits))
    cache[cache_key] = (bucket_offsets, flat_positions, int(offload_start), int(offload_end))
    return cache[cache_key]


def _magicpig_dense_collision_counts_from_key_code(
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


def _magicpig_sparse_collision_counts_from_bucket_index(
    *,
    query_group: torch.Tensor,
    sorted_codes: torch.Tensor,
    sorted_local: torch.Tensor,
    hyperplanes: torch.Tensor,
    k_bits: int,
    num_tables: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Return sparse per-query-head collision counts from the LSH buckets.

    Each result item is `(collision_counts, local_candidate_ids)`, where
    `local_candidate_ids` are offsets inside the offloaded prompt-middle span.
    Only tokens with at least one bucket hit are returned; tokens with zero
    collisions cannot pass the official `collision >= threshold` rule and are
    only needed for deterministic position fill, which is handled separately.
    """
    num_query_heads = int(query_group.shape[0])
    middle_len = int(sorted_codes.shape[1]) if sorted_codes.dim() == 2 else 0
    if middle_len <= 0:
        empty_counts = torch.empty((0,), dtype=torch.int32, device=query_group.device)
        empty_ids = torch.empty((0,), dtype=torch.long, device=query_group.device)
        return [(empty_counts, empty_ids) for _ in range(num_query_heads)]

    q = query_group.to(hyperplanes.dtype)
    q = q / q.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-6)
    q_bits = torch.matmul(q, hyperplanes).reshape(num_query_heads, int(num_tables), int(k_bits)) > 0
    q_code = _pack_simhash_bits(q_bits, int(k_bits)).transpose(0, 1).contiguous()
    search_codes = sorted_codes.to(torch.int32)
    search_query = q_code.to(torch.int32)
    starts = torch.searchsorted(search_codes, search_query, right=False).to(torch.long)
    ends = torch.searchsorted(search_codes, search_query, right=True).to(torch.long)
    lengths = (ends - starts).clamp_min(0).reshape(-1)
    total_hits = int(lengths.sum().item())
    if total_hits <= 0:
        empty_counts = torch.empty((0,), dtype=torch.int32, device=query_group.device)
        empty_ids = torch.empty((0,), dtype=torch.long, device=query_group.device)
        return [(empty_counts, empty_ids) for _ in range(num_query_heads)]

    range_ids = torch.repeat_interleave(
        torch.arange(lengths.numel(), device=query_group.device, dtype=torch.long),
        lengths,
    )
    starts_flat = starts.reshape(-1)
    range_begin = torch.cumsum(lengths, dim=0) - lengths
    within_range = torch.arange(total_hits, device=query_group.device, dtype=torch.long) - torch.repeat_interleave(
        range_begin,
        lengths,
    )
    gather_pos = starts_flat[range_ids] + within_range
    table_ids = torch.div(range_ids, num_query_heads, rounding_mode="floor")
    local_head_ids = range_ids.remainder(num_query_heads)
    local_ids = sorted_local[table_ids, gather_pos].to(torch.long)
    combined_ids = local_head_ids * int(middle_len) + local_ids
    count_by_head_local = torch.bincount(
        combined_ids,
        minlength=int(num_query_heads) * int(middle_len),
    ).reshape(int(num_query_heads), int(middle_len)).to(torch.int32)

    results = []
    for local_head in range(num_query_heads):
        local_candidate_ids = torch.nonzero(count_by_head_local[local_head], as_tuple=False).squeeze(-1)
        collision_counts = count_by_head_local[local_head, local_candidate_ids]
        results.append((collision_counts, local_candidate_ids))
    return results


def _magicpig_sparse_collision_counts_all_kv(
    *,
    query_heads: torch.Tensor,
    bucket_offsets: torch.Tensor,
    flat_positions: torch.Tensor,
    hyperplanes: torch.Tensor,
    k_bits: int,
    num_tables: int,
    heads_per_kv: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Vectorized MagicPIG LSH lookup for all KV-head groups in one layer."""
    num_heads = int(query_heads.shape[0])
    num_kv_heads = int(flat_positions.shape[0]) if flat_positions.dim() == 3 else 0
    middle_len = int(flat_positions.shape[2]) if flat_positions.dim() == 3 else 0
    heads_per_kv = int(heads_per_kv)
    if middle_len <= 0 or num_kv_heads <= 0:
        empty_counts = torch.empty((0,), dtype=torch.int32, device=query_heads.device)
        empty_ids = torch.empty((0,), dtype=torch.long, device=query_heads.device)
        return [(empty_counts, empty_ids) for _ in range(num_heads)]

    q = query_heads.to(hyperplanes.dtype)
    q = q / q.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-6)
    q_bits = torch.matmul(q, hyperplanes).reshape(num_heads, int(num_tables), int(k_bits)) > 0
    q_code = _pack_simhash_bits(q_bits, int(k_bits))
    q_code_by_kv = q_code.reshape(num_kv_heads, heads_per_kv, int(num_tables)).transpose(1, 2).contiguous()

    index = q_code_by_kv.to(torch.long)
    starts = torch.gather(bucket_offsets, 2, index).reshape(int(num_kv_heads) * int(num_tables), heads_per_kv).to(torch.long)
    ends = torch.gather(bucket_offsets, 2, index + 1).reshape(int(num_kv_heads) * int(num_tables), heads_per_kv).to(torch.long)
    lengths = (ends - starts).clamp_min(0).reshape(-1)
    total_hits = int(lengths.sum().item())
    if total_hits <= 0:
        empty_counts = torch.empty((0,), dtype=torch.int32, device=query_heads.device)
        empty_ids = torch.empty((0,), dtype=torch.long, device=query_heads.device)
        return [(empty_counts, empty_ids) for _ in range(num_heads)]

    range_ids = torch.repeat_interleave(
        torch.arange(lengths.numel(), device=query_heads.device, dtype=torch.long),
        lengths,
    )
    starts_flat = starts.reshape(-1)
    range_begin = torch.cumsum(lengths, dim=0) - lengths
    within_range = torch.arange(total_hits, device=query_heads.device, dtype=torch.long) - torch.repeat_interleave(
        range_begin,
        lengths,
    )
    gather_pos = starts_flat[range_ids] + within_range

    local_head_ids = range_ids.remainder(heads_per_kv)
    table_ids = torch.div(range_ids, heads_per_kv, rounding_mode="floor").remainder(int(num_tables))
    kv_head_ids = torch.div(range_ids, int(num_tables) * heads_per_kv, rounding_mode="floor")
    global_head_ids = kv_head_ids * heads_per_kv + local_head_ids
    local_ids = flat_positions[kv_head_ids, table_ids, gather_pos].to(torch.long)
    if flat_positions.dtype == torch.int16:
        local_ids = local_ids & 0xFFFF
    combined_ids = global_head_ids * int(middle_len) + local_ids
    count_by_head_local = torch.bincount(
        combined_ids,
        minlength=int(num_heads) * int(middle_len),
    ).reshape(int(num_heads), int(middle_len)).to(torch.int32)

    results = []
    for head_idx in range(num_heads):
        local_candidate_ids = torch.nonzero(count_by_head_local[head_idx], as_tuple=False).squeeze(-1)
        collision_counts = count_by_head_local[head_idx, local_candidate_ids]
        results.append((collision_counts, local_candidate_ids))
    return results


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


def _forced_indices_split_counts(fixed_indices: list[int], prompt_len: int) -> dict:
    prompt_len = max(0, int(prompt_len))
    prompt_ids = [int(x) for x in fixed_indices if int(x) < prompt_len]
    gen_ids = [int(x) for x in fixed_indices if int(x) >= prompt_len]
    sink_count = len([x for x in prompt_ids if x < 4])
    local_start = max(4, prompt_len - 64)
    local_count = len([x for x in prompt_ids if x >= local_start])
    return {
        "fixed_sink_count": int(sink_count),
        "fixed_local_count": int(local_count),
        "fixed_generated_count": int(len(gen_ids)),
        "fixed_prompt_count": int(len(prompt_ids)),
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
            "sum_prompt_visible_count": 0,
            "sum_generated_visible_count": 0,
            "sum_sparse_visible_count": 0,
            "sum_sparse_prompt_visible_count": 0,
            "sum_sparse_generated_visible_count": 0,
            "sum_full_visible_count": 0,
            "sum_full_prompt_visible_count": 0,
            "sum_full_generated_visible_count": 0,
            "sum_lsh_candidate_count": 0,
            "sum_raw_candidate_count": 0,
            "sum_kept_candidate_count": 0,
            "sum_fixed_keep_count": 0,
            "sum_fixed_prompt_count": 0,
            "sum_fixed_sink_count": 0,
            "sum_fixed_local_count": 0,
            "sum_fixed_generated_count": 0,
            "sum_correction_candidate_count": 0,
            "sum_target_total_visible_count": 0,
            "sum_target_prompt_visible_count": 0,
            "sum_target_generated_visible_count": 0,
            "sum_visible_delta_vs_target": 0,
            "sum_truncate_removed_count": 0,
            "sum_fill_added_count": 0,
            "records_by_query_head": [],
            "sum_total_visible_by_query_head": [],
            "sum_prompt_visible_by_query_head": [],
            "sum_generated_visible_by_query_head": [],
            "truncate_events": 0,
            "fill_events": 0,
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


def _ensure_magicpig_head_lists(stats: dict, num_heads: int) -> None:
    num_heads = int(num_heads)
    for key in (
        "records_by_query_head",
        "sum_total_visible_by_query_head",
        "sum_prompt_visible_by_query_head",
        "sum_generated_visible_by_query_head",
    ):
        values = stats.setdefault(key, [])
        while len(values) < num_heads:
            values.append(0)


def _update_magicpig_runtime_avgs(stats: dict) -> None:
    records = max(int(stats.get("records", 0)), 1)
    sparse_records = max(int(stats.get("sparse_records", 0)), 1)
    full_records = max(int(stats.get("full_records", 0)), 1)
    stats["avg_total_visible_count"] = float(stats["sum_total_visible_count"]) / float(records)
    stats["avg_prompt_visible_count"] = float(stats["sum_prompt_visible_count"]) / float(records)
    stats["avg_generated_visible_count"] = float(stats["sum_generated_visible_count"]) / float(records)
    stats["avg_sparse_visible_count"] = float(stats["sum_sparse_visible_count"]) / float(sparse_records)
    stats["avg_sparse_prompt_visible_count"] = (
        float(stats["sum_sparse_prompt_visible_count"]) / float(sparse_records)
    )
    stats["avg_sparse_generated_visible_count"] = (
        float(stats["sum_sparse_generated_visible_count"]) / float(sparse_records)
    )
    stats["avg_full_visible_count"] = float(stats["sum_full_visible_count"]) / float(full_records)
    stats["avg_full_prompt_visible_count"] = (
        float(stats["sum_full_prompt_visible_count"]) / float(full_records)
    )
    stats["avg_full_generated_visible_count"] = (
        float(stats["sum_full_generated_visible_count"]) / float(full_records)
    )
    stats["avg_lsh_candidate_count"] = float(stats["sum_lsh_candidate_count"]) / float(sparse_records)
    stats["avg_raw_candidate_count"] = float(stats["sum_raw_candidate_count"]) / float(sparse_records)
    stats["avg_kept_candidate_count"] = float(stats["sum_kept_candidate_count"]) / float(sparse_records)
    stats["avg_fixed_keep_count"] = float(stats["sum_fixed_keep_count"]) / float(sparse_records)
    stats["avg_fixed_prompt_count"] = float(stats["sum_fixed_prompt_count"]) / float(sparse_records)
    stats["avg_fixed_sink_count"] = float(stats["sum_fixed_sink_count"]) / float(sparse_records)
    stats["avg_fixed_local_count"] = float(stats["sum_fixed_local_count"]) / float(sparse_records)
    stats["avg_fixed_generated_count"] = float(stats["sum_fixed_generated_count"]) / float(sparse_records)
    stats["avg_correction_candidate_count"] = (
        float(stats["sum_correction_candidate_count"]) / float(sparse_records)
    )
    stats["avg_target_total_visible_count"] = (
        float(stats["sum_target_total_visible_count"]) / float(sparse_records)
    )
    stats["avg_target_prompt_visible_count"] = (
        float(stats["sum_target_prompt_visible_count"]) / float(sparse_records)
    )
    stats["avg_target_generated_visible_count"] = (
        float(stats["sum_target_generated_visible_count"]) / float(sparse_records)
    )
    stats["avg_visible_delta_vs_target"] = (
        float(stats["sum_visible_delta_vs_target"]) / float(sparse_records)
    )
    stats["avg_truncate_removed_count"] = (
        float(stats["sum_truncate_removed_count"]) / float(sparse_records)
    )
    stats["avg_fill_added_count"] = float(stats["sum_fill_added_count"]) / float(sparse_records)
    stats["truncate_rate"] = float(stats["truncate_events"]) / float(sparse_records)
    stats["fill_rate"] = float(stats["fill_events"]) / float(sparse_records)
    records_by_head = [max(int(x), 1) for x in stats.get("records_by_query_head", [])]
    stats["avg_total_visible_by_query_head"] = [
        float(value) / float(records_by_head[idx])
        for idx, value in enumerate(stats.get("sum_total_visible_by_query_head", []))
    ]
    stats["avg_prompt_visible_by_query_head"] = [
        float(value) / float(records_by_head[idx])
        for idx, value in enumerate(stats.get("sum_prompt_visible_by_query_head", []))
    ]
    stats["avg_generated_visible_by_query_head"] = [
        float(value) / float(records_by_head[idx])
        for idx, value in enumerate(stats.get("sum_generated_visible_by_query_head", []))
    ]


def _record_magicpig_full_runtime(
    *,
    full_attn_cache,
    magicpig_config: dict,
    layer_idx: int,
    valid_len: torch.Tensor,
    prompt_lengths: torch.Tensor,
    num_heads: int,
) -> None:
    stats = _magicpig_runtime_stats(full_attn_cache, magicpig_config)
    _ensure_magicpig_head_lists(stats, num_heads)
    _append_unique(stats["full_attention_layers_seen"], int(layer_idx))
    records = int(valid_len.numel()) * int(num_heads)
    visible_sum = int(valid_len.to(torch.int64).sum().item()) * int(num_heads)
    prompt_sum = int(prompt_lengths.to(torch.int64).sum().item()) * int(num_heads)
    generated_sum = int((valid_len - prompt_lengths).clamp_min(0).to(torch.int64).sum().item()) * int(num_heads)
    stats["records"] += records
    stats["full_records"] += records
    stats["sum_total_visible_count"] += visible_sum
    stats["sum_prompt_visible_count"] += prompt_sum
    stats["sum_generated_visible_count"] += generated_sum
    stats["sum_full_visible_count"] += visible_sum
    stats["sum_full_prompt_visible_count"] += prompt_sum
    stats["sum_full_generated_visible_count"] += generated_sum
    per_head_records = int(valid_len.numel())
    per_head_visible = int(valid_len.to(torch.int64).sum().item())
    per_head_prompt = int(prompt_lengths.to(torch.int64).sum().item())
    per_head_generated = int((valid_len - prompt_lengths).clamp_min(0).to(torch.int64).sum().item())
    for head_idx in range(int(num_heads)):
        stats["records_by_query_head"][head_idx] += per_head_records
        stats["sum_total_visible_by_query_head"][head_idx] += per_head_visible
        stats["sum_prompt_visible_by_query_head"][head_idx] += per_head_prompt
        stats["sum_generated_visible_by_query_head"][head_idx] += per_head_generated
    for value in valid_len.detach().cpu().tolist():
        count = int(value)
        stats["min_visible_count"] = count if stats["min_visible_count"] is None else min(stats["min_visible_count"], count)
        stats["max_visible_count"] = count if stats["max_visible_count"] is None else max(stats["max_visible_count"], count)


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
    _ensure_magicpig_head_lists(stats, len(head_metrics))
    for head_idx, metrics in enumerate(head_metrics):
        if metrics is None:
            continue
        visible = int(metrics.get("final_total_visible", 0))
        prompt_visible = int(metrics.get("final_prompt_visible", 0))
        generated_visible = int(metrics.get("final_generated_visible", 0))
        stats["records"] += 1
        stats["sparse_records"] += 1
        stats["sum_total_visible_count"] += visible
        stats["sum_prompt_visible_count"] += prompt_visible
        stats["sum_generated_visible_count"] += generated_visible
        stats["sum_sparse_visible_count"] += visible
        stats["sum_sparse_prompt_visible_count"] += prompt_visible
        stats["sum_sparse_generated_visible_count"] += generated_visible
        stats["records_by_query_head"][head_idx] += 1
        stats["sum_total_visible_by_query_head"][head_idx] += visible
        stats["sum_prompt_visible_by_query_head"][head_idx] += prompt_visible
        stats["sum_generated_visible_by_query_head"][head_idx] += generated_visible
        stats["sum_lsh_candidate_count"] += int(metrics.get("official_lsh_candidate_count", 0))
        stats["sum_raw_candidate_count"] += int(metrics.get("raw_candidate_count", 0))
        stats["sum_kept_candidate_count"] += int(metrics.get("kept_candidate_count", 0))
        stats["sum_fixed_keep_count"] += int(metrics.get("fixed_keep_count", 0))
        stats["sum_fixed_prompt_count"] += int(metrics.get("fixed_prompt_count", 0))
        stats["sum_fixed_sink_count"] += int(metrics.get("fixed_sink_count", 0))
        stats["sum_fixed_local_count"] += int(metrics.get("fixed_local_count", 0))
        stats["sum_fixed_generated_count"] += int(metrics.get("fixed_generated_count", 0))
        stats["sum_correction_candidate_count"] += int(
            metrics.get("importance_correction_candidate_count", 0)
        )
        stats["sum_target_total_visible_count"] += int(metrics.get("target_total_visible", visible))
        stats["sum_target_prompt_visible_count"] += int(metrics.get("target_prompt_visible", prompt_visible))
        stats["sum_target_generated_visible_count"] += int(metrics.get("target_generated_visible", generated_visible))
        stats["sum_visible_delta_vs_target"] += int(metrics.get("budget_delta", 0))
        truncate_removed = int(metrics.get("truncate_removed_count", 0))
        fill_added = int(metrics.get("fill_added_count", 0))
        stats["sum_truncate_removed_count"] += truncate_removed
        stats["sum_fill_added_count"] += fill_added
        if truncate_removed > 0:
            stats["truncate_events"] += 1
        if fill_added > 0:
            stats["fill_events"] += 1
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


def _topk_by_collision_then_position(
    ids: torch.Tensor,
    counts: torch.Tensor,
    k: int,
    *,
    cur_len: int,
) -> torch.Tensor:
    if int(k) <= 0 or ids.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=ids.device)
    keep = min(int(k), int(ids.numel()))
    ids = ids.to(torch.long)
    counts = counts.to(torch.int64)
    # Higher collision count wins; ties use lower token id.
    score = counts * (int(cur_len) + 1) + (int(cur_len) - ids)
    top = torch.topk(score, k=keep, largest=True, sorted=False).indices
    return ids[top]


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
    raw_candidate_count: int | None = None,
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
    raw_candidate_count = int(raw_candidate_count) if raw_candidate_count is not None else (
        int(candidate_ids.numel()) if candidate_ids.numel() > 0 else 0
    )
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
            count_by_token = torch.zeros(int(cur_len), dtype=torch.int32, device=selected.device)
            if candidate_ids.numel() > 0 and collision_counts.numel() > 0:
                count_by_token[candidate_ids] = collision_counts
            keep = _topk_by_collision_then_position(
                dynamic_ids,
                count_by_token[dynamic_ids],
                int(dynamic_target),
                cur_len=cur_len,
            )
            selected = fixed_mask.clone()
            if keep.numel() > 0:
                selected[keep] = True
            after_truncate_count = int(selected.sum().item())
        elif dynamic_ids.numel() < dynamic_target and str(fill_policy) in {
            "relaxed_collision_fill",
            "relaxed_collision_then_position_fill",
        }:
            needed = dynamic_target - int(dynamic_ids.numel())
            fill_ids = torch.empty((0,), dtype=torch.long, device=selected.device)
            if candidate_ids.numel() > 0 and collision_counts.numel() > 0:
                relaxed_mask = (collision_counts >= 1) & (~selected[candidate_ids])
                relaxed_ids = candidate_ids[relaxed_mask]
                relaxed_counts = collision_counts[relaxed_mask]
                fill_ids = _topk_by_collision_then_position(
                    relaxed_ids,
                    relaxed_counts,
                    int(needed),
                    cur_len=cur_len,
                )
            needed -= int(fill_ids.numel())
            if needed > 0 and str(fill_policy) == "relaxed_collision_then_position_fill":
                if fill_ids.numel() > 0:
                    selected[fill_ids] = True
                position_fill = torch.nonzero(~selected, as_tuple=False).squeeze(-1)[: int(needed)]
                if position_fill.numel() > 0:
                    fill_ids = torch.cat([fill_ids, position_fill], dim=0)
                needed -= int(position_fill.numel())
            if fill_ids.numel() > 0:
                selected[fill_ids] = True
            after_fill_count = int(selected.sum().item())

    final_count = int(selected.sum().item())
    selected_ids = torch.nonzero(selected, as_tuple=False).squeeze(-1)
    return selected, {
        "fixed_keep_count": int(len(fixed_clean)),
        "official_lsh_candidate_count": official_lsh_count,
        "raw_candidate_count": raw_candidate_count,
        "kept_candidate_count": max(0, final_count - int(len(fixed_clean))),
        "before_budget_count": before_budget_count,
        "after_truncate_count": int(after_truncate_count),
        "after_fill_count": int(after_fill_count),
        "truncate_removed_count": max(0, before_budget_count - int(after_truncate_count)),
        "fill_added_count": max(0, int(after_fill_count) - before_budget_count),
        "final_total_visible": final_count,
        "target_total_visible": int(target) if target is not None else final_count,
        "budget_delta": final_count - (int(target) if target is not None else final_count),
        "fill_policy": str(fill_policy),
        "truncate_policy": str(truncate_policy),
        "selected_token_hash": _hash_indices(selected_ids),
    }


def _select_magicpig_all_heads_from_rows(
    *,
    collision_rows: list[tuple[torch.Tensor, torch.Tensor]],
    offload_start: int,
    offload_end: int,
    fixed_indices: list[int],
    cur_len: int,
    prompt_len: int,
    target_total_visible: int | None,
    target_prompt_visible: int | None,
    target_generated_visible: int | None,
    threshold: int,
    fill_policy: str,
    truncate_policy: str,
    fixed_split_counts: dict,
    budget_components: dict,
    num_tables: int,
) -> tuple[torch.Tensor, list[dict]]:
    """Vectorized budget matching for all query heads in a layer."""
    num_heads = len(collision_rows)
    device = collision_rows[0][0].device if collision_rows else "cpu"
    count_by_token = torch.zeros((num_heads, int(cur_len)), dtype=torch.int32, device=device)
    for head_idx, (counts, local_ids) in enumerate(collision_rows):
        if counts.numel() > 0:
            count_by_token[head_idx, local_ids.to(torch.long) + int(offload_start)] = counts

    fixed_clean = [int(x) for x in fixed_indices if 0 <= int(x) < int(cur_len)]
    fixed_mask = torch.zeros(int(cur_len), dtype=torch.bool, device=device)
    if fixed_clean:
        fixed_mask[torch.tensor(fixed_clean, dtype=torch.long, device=device)] = True
    fixed_count = int(fixed_mask.sum().item())

    official_mask = count_by_token >= int(threshold)
    selected = official_mask | fixed_mask.unsqueeze(0)
    before_counts = selected.to(torch.int64).sum(dim=1)

    target = None if target_total_visible is None else max(fixed_count, min(int(target_total_visible), int(cur_len)))
    if target is not None:
        dynamic_target = max(0, int(target) - fixed_count)
        selected = fixed_mask.unsqueeze(0).expand(num_heads, -1).clone()
        if dynamic_target > 0:
            token_ids = torch.arange(int(cur_len), device=device, dtype=torch.int64).unsqueeze(0)
            group = torch.full((num_heads, int(cur_len)), -1, dtype=torch.int64, device=device)
            group[count_by_token >= int(threshold)] = 2
            if str(fill_policy) in {"relaxed_collision_fill", "relaxed_collision_then_position_fill"}:
                relaxed = (count_by_token >= 1) & (count_by_token < int(threshold))
                group[relaxed] = 1
                if str(fill_policy) == "relaxed_collision_then_position_fill":
                    group[group < 0] = 0
            score = (
                group * ((int(num_tables) + 1) * (int(cur_len) + 1) + int(cur_len) + 1)
                + count_by_token.to(torch.int64) * (int(cur_len) + 1)
                + (int(cur_len) - token_ids)
            )
            score[:, fixed_mask] = -1
            k = min(int(dynamic_target), max(0, int(cur_len) - fixed_count))
            if k > 0:
                keep_ids = torch.topk(score, k=k, dim=1, largest=True, sorted=False).indices
                selected.scatter_(1, keep_ids, True)

    final_counts = selected.to(torch.int64).sum(dim=1)
    official_counts = official_mask.to(torch.int64).sum(dim=1)
    prompt_counts = selected[:, : int(prompt_len)].to(torch.int64).sum(dim=1)
    generated_counts = selected[:, int(prompt_len) :].to(torch.int64).sum(dim=1)
    raw_candidate_count = int(max(0, int(offload_end) - int(offload_start)))

    metrics_list = []
    final_list = [int(x) for x in final_counts.detach().cpu().tolist()]
    before_list = [int(x) for x in before_counts.detach().cpu().tolist()]
    official_list = [int(x) for x in official_counts.detach().cpu().tolist()]
    prompt_list = [int(x) for x in prompt_counts.detach().cpu().tolist()]
    generated_list = [int(x) for x in generated_counts.detach().cpu().tolist()]
    for head_idx in range(num_heads):
        final_count = final_list[head_idx]
        before_count = before_list[head_idx]
        metrics = {
            "fixed_keep_count": int(fixed_count),
            "official_lsh_candidate_count": int(official_list[head_idx]),
            "raw_candidate_count": raw_candidate_count,
            "kept_candidate_count": max(0, final_count - int(fixed_count)),
            "before_budget_count": before_count,
            "after_truncate_count": min(before_count, final_count),
            "after_fill_count": final_count,
            "truncate_removed_count": max(0, before_count - final_count),
            "fill_added_count": max(0, final_count - before_count),
            "final_total_visible": final_count,
            "target_total_visible": int(target) if target is not None else final_count,
            "budget_delta": final_count - (int(target) if target is not None else final_count),
            "fill_policy": str(fill_policy),
            "truncate_policy": str(truncate_policy),
            "selected_token_hash": "",
            "final_prompt_visible": int(prompt_list[head_idx]),
            "final_generated_visible": int(generated_list[head_idx]),
            "target_prompt_visible": (
                int(target_prompt_visible)
                if target_prompt_visible is not None
                else int(prompt_list[head_idx])
            ),
            "target_generated_visible": (
                int(target_generated_visible)
                if target_generated_visible is not None
                else int(generated_list[head_idx])
            ),
        }
        metrics.update(fixed_split_counts)
        metrics.update({f"budget_{k}": v for k, v in dict(budget_components).items()})
        metrics_list.append(metrics)
    return selected, metrics_list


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
            prompt_lengths=prompt_lengths,
            num_heads=num_heads_before_transpose,
        )
        return full_decode_attn(query_states, key_states, value_states, layer_idx, full_attn_cache)

    variant = str(magicpig_config.get("variant", "source_faithful"))
    retrieval_ratio = float(magicpig_config.get("retrieval_budget", 0.018))
    prompt_lengths_for_fallback = prompt_lengths
    if (
        bool(magicpig_config.get("retro_default_budget_match_for_short", False))
        and variant != "source_faithful"
        and prompt_lengths_for_fallback is not None
    ):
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
    kv_head_for_query = torch.div(
        torch.arange(num_heads, device=query_states.device, dtype=torch.long),
        int(heads_per_kv),
        rounding_mode="floor",
    )
    head_dim = int(query_states.shape[-1])
    scale = 1.0 / math.sqrt(float(head_dim))

    k_bits = int(magicpig_config.get("lsh_k", 10))
    num_tables = int(magicpig_config.get("lsh_l", 150))
    seed = int(magicpig_config.get("seed", 42))
    sink_keep = int(magicpig_config.get("sink_keep", 4))
    local_keep = int(magicpig_config.get("local_keep", 64))
    gen_keep = int(magicpig_config.get("gen_keep", 256))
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
            target_prompt_visible = None
            target_generated_visible = None
            budget_components = {}
            effective_local_keep = local_keep
        elif variant in {"samefixed_budgetmatched", "budget_matched_same_fixed"}:
            forced_indices, reference_total, _static_comp, reference_gen_visible, _forced_count = (
                _signexpglobal_forced_indices_and_budget(
                    prompt_len=prompt_len,
                    cur_len=cur_len,
                    retrieval_tokens=_retro_retrieval_budget_tokens(prompt_len, retrieval_ratio),
                    gen_keep=int(magicpig_config.get("reference_gen_keep", 1024)),
                    preserve_mode="retro_sink4_comp_gen",
                )
            )
            target_prompt_visible = max(0, int(reference_total) - int(reference_gen_visible))
            target_generated_visible = max(0, int(reference_gen_visible))
            target_total_visible = min(cur_len, int(target_prompt_visible) + int(target_generated_visible))
            budget_components = {
                "target_reference_total_visible": int(reference_total),
                "target_reference_prompt_visible": int(target_prompt_visible),
                "target_reference_generated_visible": int(target_generated_visible),
                "target_reference_method": "Native SignExpGlobalSink4CompOptimized",
                "target_reference_preserve_mode": "retro_sink4_comp_gen",
                "target_reference_retro_default_budget_match": False,
            }
            effective_local_keep = int(magicpig_config.get("hash_local_keep", 0))
        elif variant in {"paperfixed_budgetmatched", "budget_matched_paper_fixed"}:
            reference_forced, reference_total, _static_comp, reference_gen_visible, _forced_count = (
                _signexpglobal_forced_indices_and_budget(
                    prompt_len=prompt_len,
                    cur_len=cur_len,
                    retrieval_tokens=_retro_retrieval_budget_tokens(prompt_len, retrieval_ratio),
                    gen_keep=int(magicpig_config.get("reference_gen_keep", 1024)),
                    preserve_mode="retro_sink4_comp_gen",
                )
            )
            del reference_forced
            forced_indices = _fixed_indices_source_faithful(cur_len, prompt_len, sink_keep, local_keep, gen_keep)
            target_prompt_visible = max(0, int(reference_total) - int(reference_gen_visible))
            target_generated_visible = min(max(0, cur_len - prompt_len), int(gen_keep))
            target_total_visible = min(cur_len, int(target_prompt_visible) + int(target_generated_visible))
            budget_components = {
                "target_reference_total_visible": int(reference_total),
                "target_reference_prompt_visible": int(target_prompt_visible),
                "target_reference_generated_visible": int(target_generated_visible),
                "target_reference_method": "Native SignExpGlobalSink4CompOptimized",
                "target_reference_preserve_mode": "retro_sink4_comp_gen",
                "target_reference_retro_default_budget_match": False,
            }
            effective_local_keep = local_keep
        else:
            forced_indices, target_total_visible, _static, _gen_visible, _forced_count, budget_components = (
                _signexpglobal_retro_default_forced_indices_and_budget(
                    prompt_len=prompt_len,
                    cur_len=cur_len,
                    retrieval_budget=retrieval_ratio,
                    preserve_mode="retro_steady_gen",
                )
            )
            target_prompt_visible = max(0, int(target_total_visible) - int(_gen_visible))
            target_generated_visible = int(_gen_visible)
            effective_local_keep = local_keep
        fixed_split_counts = _forced_indices_split_counts(forced_indices, prompt_len)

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
            kv_head_idx=0,
        )
        hash_scope_tag = (
            f"{projector_scope}:layer{int(layer_idx)}:"
            f"block{int(layer_idx) // 16}:allkv:seed{int(seed)}"
        )
        bucket_offsets, flat_positions, offload_start, offload_end = _get_magicpig_prompt_key_hash_cache_all_kv(
            full_attn_cache=full_attn_cache,
            key_groups=key_states[bdx, :, :cur_len, :],
            layer_idx=layer_idx,
            batch_idx=bdx,
            prompt_len=prompt_len,
            k_bits=k_bits,
            num_tables=num_tables,
            sink_keep=sink_keep,
            local_keep=effective_local_keep,
            hyperplanes=hyperplanes,
            hash_scope_tag=hash_scope_tag,
        )
        collision_rows = _magicpig_sparse_collision_counts_all_kv(
            query_heads=query_states[bdx, :, 0, :],
            bucket_offsets=bucket_offsets,
            flat_positions=flat_positions,
            hyperplanes=hyperplanes,
            k_bits=k_bits,
            num_tables=num_tables,
            heads_per_kv=heads_per_kv,
        )
        selected_mask, head_metrics = _select_magicpig_all_heads_from_rows(
            collision_rows=collision_rows,
            offload_start=offload_start,
            offload_end=offload_end,
            fixed_indices=forced_indices,
            cur_len=cur_len,
            prompt_len=prompt_len,
            target_total_visible=target_total_visible,
            target_prompt_visible=target_prompt_visible,
            target_generated_visible=target_generated_visible,
            threshold=threshold,
            fill_policy=fill_policy,
            truncate_policy=truncate_policy,
            fixed_split_counts=fixed_split_counts,
            budget_components=budget_components,
            num_tables=num_tables,
        )
        for head_idx in range(num_heads):
            kv_head_idx = int(head_idx) // int(heads_per_kv)
            metrics = head_metrics[head_idx]
            if importance_correction:
                collision_counts, candidate_local_ids = collision_rows[head_idx]
                candidate_ids = candidate_local_ids + int(offload_start)
                official_mask = collision_counts >= int(threshold)
                if candidate_ids.numel() > 0 and collision_counts.numel() > 0 and official_mask.any():
                    correction_ids = candidate_ids[official_mask]
                    correction_ids = correction_ids[selected_mask[head_idx, correction_ids]]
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
                    "hash_local_keep": int(effective_local_keep),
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

        needs_dense_logits = bool(importance_correction) or getattr(
            full_attn_cache, "visible_audit_recorder", None
        ) is not None
        if not needs_dense_logits:
            selected_counts = selected_mask.to(torch.int64).sum(dim=1)
            max_selected = int(selected_counts.max().item()) if selected_counts.numel() > 0 else 0
            if max_selected <= 0:
                output_rows.append(
                    torch.zeros(
                        (1, num_heads, 1, head_dim),
                        dtype=query_states.dtype,
                        device=query_states.device,
                    )
                )
                continue

            selected_ids = torch.zeros(
                (num_heads, max_selected),
                dtype=torch.long,
                device=query_states.device,
            )
            valid_selected = (
                torch.arange(max_selected, device=query_states.device).unsqueeze(0)
                < selected_counts.unsqueeze(1)
            )
            for head_idx in range(num_heads):
                ids = torch.nonzero(selected_mask[head_idx], as_tuple=False).squeeze(-1)
                if ids.numel() > 0:
                    selected_ids[head_idx, : ids.numel()] = ids

            kv_gather = kv_head_for_query[:, None]
            key_selected = key_states[bdx][kv_gather, selected_ids]
            value_selected = value_states[bdx][kv_gather, selected_ids]

            if key_space_for_attention in {
                "centered_key_all_sparse_tokens",
                "official_centered_key",
                "centered_by_prompt_middle_avg",
            }:
                avg_by_kv = []
                for kv_head_idx in range(num_kv_heads):
                    avg_by_kv.append(
                        _magicpig_prompt_middle_avg(
                            key_states[bdx, kv_head_idx, :cur_len, :],
                            prompt_len=prompt_len,
                            sink_keep=sink_keep,
                            local_keep=local_keep,
                            dtype=key_selected.dtype,
                        ).squeeze(0)
                    )
                avg_by_head = torch.stack(avg_by_kv, dim=0).repeat_interleave(heads_per_kv, dim=0)
                key_selected = key_selected - avg_by_head[:, None, :]
            elif key_space_for_attention != "raw_key":
                raise ValueError(f"Unsupported MagicPIG attention key space: {key_space_for_attention}")

            sparse_logits = (
                query_states[bdx, :, 0, :].unsqueeze(1).to(key_selected.dtype) * key_selected
            ).sum(dim=-1) * scale
            min_value = torch.tensor(
                torch.finfo(sparse_logits.dtype).min,
                dtype=sparse_logits.dtype,
                device=sparse_logits.device,
            )
            sparse_logits = sparse_logits.masked_fill(~valid_selected, min_value)
            sparse_probs = F.softmax(sparse_logits, dim=-1, dtype=torch.float32).to(query_states.dtype)
            sparse_output = (sparse_probs.unsqueeze(-1) * value_selected).sum(dim=1)
            output_rows.append(sparse_output.unsqueeze(0).unsqueeze(2))
            continue

        key_states_rep = _repeat_kv(key_states, heads_per_kv)
        value_states_rep = _repeat_kv(value_states, heads_per_kv)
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
