from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any

import torch


def _empty_bucket() -> dict[str, float]:
    return {
        "records": 0.0,
        "sum_ref_k": 0.0,
        "sum_candidate_k": 0.0,
        "sum_hits": 0.0,
        "sum_precision": 0.0,
        "sum_recall": 0.0,
        "sum_exact_topk_mass": 0.0,
        "sum_recovered_exact_topk_mass": 0.0,
        "sum_missed_exact_topk_mass": 0.0,
        "sum_candidate_mass": 0.0,
        "sum_gen_mass": 0.0,
        "sum_selected_non_sink_mass": 0.0,
        "sum_candidate_plus_gen_mass": 0.0,
        "sum_non_topk_candidate_mass": 0.0,
        "sum_fixed_sink_k": 0.0,
        "sum_dynamic_ref_k": 0.0,
        "sum_fixed_sink_mass": 0.0,
        "sum_fixed_sink_ref_mass_ratio": 0.0,
        "sum_fixed_sink_candidate_mass_ratio": 0.0,
        "top1_records": 0.0,
        "top1_missed": 0.0,
        "top8_records": 0.0,
        "top8_any_missed": 0.0,
        "top32_records": 0.0,
        "top32_any_missed": 0.0,
    }


def _empty_consistency_bucket() -> dict[str, float]:
    return {
        "records": 0.0,
        "sum_topk_overlap": 0.0,
        "sum_topk_exact_match": 0.0,
        "sum_score_max_abs_error": 0.0,
        "max_score_abs_error": 0.0,
    }


def _empty_timing_bucket() -> dict[str, float]:
    return {
        "records": 0.0,
        "sum_us": 0.0,
        "sum_candidate_tokens": 0.0,
        "sum_query_heads": 0.0,
        "sum_token_heads": 0.0,
    }


def _add(bucket: dict[str, float], metrics: dict[str, float]) -> None:
    bucket["records"] += 1.0
    bucket["sum_ref_k"] += metrics["ref_k"]
    bucket["sum_candidate_k"] += metrics["candidate_k"]
    bucket["sum_hits"] += metrics["hits"]
    bucket["sum_precision"] += metrics["precision"]
    bucket["sum_recall"] += metrics["recall"]
    bucket["sum_exact_topk_mass"] += metrics["exact_topk_mass"]
    bucket["sum_recovered_exact_topk_mass"] += metrics["recovered_exact_topk_mass"]
    bucket["sum_missed_exact_topk_mass"] += metrics["missed_exact_topk_mass"]
    bucket["sum_candidate_mass"] += metrics["candidate_mass"]
    bucket["sum_gen_mass"] += metrics.get("gen_mass", 0.0)
    bucket["sum_selected_non_sink_mass"] += metrics.get("selected_non_sink_mass", 0.0)
    bucket["sum_candidate_plus_gen_mass"] += metrics.get("candidate_plus_gen_mass", 0.0)
    bucket["sum_non_topk_candidate_mass"] += metrics["non_topk_candidate_mass"]
    bucket["sum_fixed_sink_k"] += metrics.get("fixed_sink_k", 0.0)
    bucket["sum_dynamic_ref_k"] += metrics.get("dynamic_ref_k", 0.0)
    bucket["sum_fixed_sink_mass"] += metrics.get("fixed_sink_mass", 0.0)
    bucket["sum_fixed_sink_ref_mass_ratio"] += metrics.get("fixed_sink_ref_mass_ratio", 0.0)
    bucket["sum_fixed_sink_candidate_mass_ratio"] += metrics.get(
        "fixed_sink_candidate_mass_ratio",
        0.0,
    )
    if metrics["has_top1"] > 0:
        bucket["top1_records"] += 1.0
        bucket["top1_missed"] += metrics["top1_missed"]
    if metrics["has_top8"] > 0:
        bucket["top8_records"] += 1.0
        bucket["top8_any_missed"] += metrics["top8_any_missed"]
    if metrics["has_top32"] > 0:
        bucket["top32_records"] += 1.0
        bucket["top32_any_missed"] += metrics["top32_any_missed"]


def _add_consistency(bucket: dict[str, float], metrics: dict[str, float]) -> None:
    bucket["records"] += 1.0
    bucket["sum_topk_overlap"] += metrics["topk_overlap"]
    bucket["sum_topk_exact_match"] += metrics["topk_exact_match"]
    bucket["sum_score_max_abs_error"] += metrics["score_max_abs_error"]
    bucket["max_score_abs_error"] = max(
        bucket["max_score_abs_error"],
        metrics["score_max_abs_error"],
    )


def _add_timing(
    bucket: dict[str, float],
    *,
    elapsed_us: float,
    candidate_tokens: int,
    query_heads: int,
) -> None:
    bucket["records"] += 1.0
    bucket["sum_us"] += float(elapsed_us)
    bucket["sum_candidate_tokens"] += float(candidate_tokens)
    bucket["sum_query_heads"] += float(query_heads)
    bucket["sum_token_heads"] += float(candidate_tokens) * float(query_heads)


def _finalize_bucket(bucket: dict[str, float]) -> dict[str, Any]:
    records = int(bucket["records"])
    if records <= 0:
        return {
            "records": 0,
            "avg_ref_k": None,
            "avg_candidate_k": None,
            "avg_precision": None,
            "avg_recall": None,
            "micro_precision": None,
            "micro_recall": None,
            "avg_exact_topk_mass": None,
            "avg_recovered_exact_topk_mass": None,
            "avg_missed_exact_topk_mass": None,
            "recovered_exact_topk_mass_ratio": None,
            "missed_exact_topk_mass_ratio": None,
            "avg_candidate_mass": None,
            "avg_gen_mass": None,
            "avg_selected_non_sink_mass": None,
            "avg_candidate_plus_gen_mass": None,
            "avg_non_topk_candidate_mass": None,
            "avg_fixed_sink_k": None,
            "avg_dynamic_ref_k": None,
            "avg_fixed_sink_mass": None,
            "avg_fixed_sink_ref_mass_ratio": None,
            "avg_fixed_sink_candidate_mass_ratio": None,
            "top1_miss_rate": None,
            "top8_any_miss_rate": None,
            "top32_any_miss_rate": None,
        }

    exact_mass = bucket["sum_exact_topk_mass"]
    return {
        "records": records,
        "avg_ref_k": bucket["sum_ref_k"] / records,
        "avg_candidate_k": bucket["sum_candidate_k"] / records,
        "avg_precision": bucket["sum_precision"] / records,
        "avg_recall": bucket["sum_recall"] / records,
        "micro_precision": (
            bucket["sum_hits"] / bucket["sum_candidate_k"]
            if bucket["sum_candidate_k"] > 0
            else None
        ),
        "micro_recall": (
            bucket["sum_hits"] / bucket["sum_ref_k"] if bucket["sum_ref_k"] > 0 else None
        ),
        "avg_exact_topk_mass": exact_mass / records,
        "avg_recovered_exact_topk_mass": bucket["sum_recovered_exact_topk_mass"] / records,
        "avg_missed_exact_topk_mass": bucket["sum_missed_exact_topk_mass"] / records,
        "recovered_exact_topk_mass_ratio": (
            bucket["sum_recovered_exact_topk_mass"] / exact_mass if exact_mass > 0 else None
        ),
        "missed_exact_topk_mass_ratio": (
            bucket["sum_missed_exact_topk_mass"] / exact_mass if exact_mass > 0 else None
        ),
        "avg_candidate_mass": bucket["sum_candidate_mass"] / records,
        "avg_gen_mass": bucket["sum_gen_mass"] / records,
        "avg_selected_non_sink_mass": bucket["sum_selected_non_sink_mass"] / records,
        "avg_candidate_plus_gen_mass": bucket["sum_candidate_plus_gen_mass"] / records,
        "avg_non_topk_candidate_mass": bucket["sum_non_topk_candidate_mass"] / records,
        "avg_fixed_sink_k": bucket["sum_fixed_sink_k"] / records,
        "avg_dynamic_ref_k": bucket["sum_dynamic_ref_k"] / records,
        "avg_fixed_sink_mass": bucket["sum_fixed_sink_mass"] / records,
        "avg_fixed_sink_ref_mass_ratio": bucket["sum_fixed_sink_ref_mass_ratio"] / records,
        "avg_fixed_sink_candidate_mass_ratio": (
            bucket["sum_fixed_sink_candidate_mass_ratio"] / records
        ),
        "top1_miss_rate": (
            bucket["top1_missed"] / bucket["top1_records"]
            if bucket["top1_records"] > 0
            else None
        ),
        "top8_any_miss_rate": (
            bucket["top8_any_missed"] / bucket["top8_records"]
            if bucket["top8_records"] > 0
            else None
        ),
        "top32_any_miss_rate": (
            bucket["top32_any_missed"] / bucket["top32_records"]
            if bucket["top32_records"] > 0
            else None
        ),
    }


def _finalize_consistency_bucket(bucket: dict[str, float]) -> dict[str, Any]:
    records = int(bucket["records"])
    if records <= 0:
        return {
            "records": 0,
            "avg_topk_overlap": None,
            "topk_exact_match_rate": None,
            "avg_score_max_abs_error": None,
            "max_score_abs_error": None,
        }
    return {
        "records": records,
        "avg_topk_overlap": bucket["sum_topk_overlap"] / records,
        "topk_exact_match_rate": bucket["sum_topk_exact_match"] / records,
        "avg_score_max_abs_error": bucket["sum_score_max_abs_error"] / records,
        "max_score_abs_error": bucket["max_score_abs_error"],
    }


def _finalize_timing_bucket(bucket: dict[str, float]) -> dict[str, Any]:
    records = int(bucket["records"])
    if records <= 0:
        return {
            "records": 0,
            "sum_us": 0.0,
            "avg_us": None,
            "avg_candidate_tokens": None,
            "avg_query_heads": None,
            "us_per_token_head": None,
        }
    return {
        "records": records,
        "sum_us": bucket["sum_us"],
        "avg_us": bucket["sum_us"] / records,
        "avg_candidate_tokens": bucket["sum_candidate_tokens"] / records,
        "avg_query_heads": bucket["sum_query_heads"] / records,
        "us_per_token_head": (
            bucket["sum_us"] / bucket["sum_token_heads"]
            if bucket["sum_token_heads"] > 0
            else None
        ),
    }


def _sanitize(name: str) -> str:
    return str(name).replace("/", "-").replace("\\", "-").replace(" ", "_")


def _truncate_float_keep_topn(x: torch.Tensor, keep_bits: int, dtype_name: str) -> torch.Tensor:
    if keep_bits < 1 or keep_bits > 8:
        raise ValueError(f"keep_bits must be in [1, 8], got {keep_bits}")
    if dtype_name == "fp16":
        packed_dtype = torch.float16
    elif dtype_name == "bf16":
        packed_dtype = torch.bfloat16
    else:
        raise ValueError(f"Unsupported signexp dtype: {dtype_name}")

    x_low = x.to(packed_dtype)
    bits = x_low.view(torch.int16).to(torch.int32) & 0xFFFF
    mask = ((1 << int(keep_bits)) - 1) << (16 - int(keep_bits))
    masked = bits & mask
    return masked.to(torch.int16).view(packed_dtype).to(torch.float32)


def _sign_only_scores(query: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    query_sign = torch.where(query >= 0, 1.0, -1.0)
    key_sign = torch.where(keys >= 0, 1.0, -1.0)
    return torch.matmul(query_sign, key_sign.transpose(0, 1))


def _sync_for_timing(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_us(fn, device: torch.device, enabled: bool):
    if not enabled:
        return fn(), None
    _sync_for_timing(device)
    start = time.perf_counter()
    result = fn()
    _sync_for_timing(device)
    return result, (time.perf_counter() - start) * 1_000_000.0


def _signexp_b2_ternary(x: torch.Tensor, dtype_name: str) -> torch.Tensor:
    if dtype_name == "fp16":
        packed_dtype = torch.float16
    elif dtype_name == "bf16":
        packed_dtype = torch.bfloat16
    else:
        raise ValueError(f"Unsupported signexp dtype: {dtype_name}")

    x_low = x.to(packed_dtype)
    bits = x_low.view(torch.int16).to(torch.int32) & 0xFFFF
    active = ((bits >> 14) & 1).to(torch.bool)
    negative = ((bits >> 15) & 1).to(torch.bool)
    out = torch.zeros_like(x, dtype=torch.float32)
    out[active & ~negative] = 1.0
    out[active & negative] = -1.0
    return out


def _powers(base: int, width: int, device: torch.device) -> torch.Tensor:
    values = [base ** i for i in range(int(width))]
    return torch.tensor(values, dtype=torch.long, device=device)


def _ternary_patterns(width: int, device: torch.device) -> torch.Tensor:
    count = 3 ** int(width)
    idx = torch.arange(count, dtype=torch.long, device=device).unsqueeze(1)
    powers = _powers(3, int(width), device).unsqueeze(0)
    digits = (idx // powers) % 3
    return (digits.to(torch.float32) - 1.0).contiguous()


def _binary_patterns(width: int, device: torch.device) -> torch.Tensor:
    count = 1 << int(width)
    idx = torch.arange(count, dtype=torch.long, device=device).unsqueeze(1)
    powers = _powers(2, int(width), device).unsqueeze(0)
    return (((idx // powers) & 1).to(torch.float32)).contiguous()


def _direct_ternary_lut_scores(
    query: torch.Tensor,
    ternary_keys: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    group_size = int(group_size)
    if group_size < 1 or group_size > 10:
        raise ValueError("direct ternary LUT group_size must be in [1, 10]")
    num_heads, head_dim = query.shape
    num_tokens = ternary_keys.shape[0]
    scores = torch.zeros(
        (num_heads, num_tokens),
        dtype=torch.float32,
        device=query.device,
    )
    for start in range(0, head_dim, group_size):
        end = min(start + group_size, head_dim)
        width = end - start
        q_group = query[:, start:end].to(torch.float32)
        k_group = ternary_keys[:, start:end].to(torch.long)
        powers3 = _powers(3, width, query.device)
        indices = ((k_group + 1) * powers3).sum(dim=-1)
        patterns = _ternary_patterns(width, query.device)
        lut = torch.matmul(patterns, q_group.transpose(0, 1))
        scores += lut.index_select(0, indices).transpose(0, 1)
    return scores


def _as_lut_scores(
    query: torch.Tensor,
    ternary_keys: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    group_size = int(group_size)
    if group_size < 1 or group_size > 16:
        raise ValueError("A/S LUT group_size must be in [1, 16]")
    num_heads, head_dim = query.shape
    num_tokens = ternary_keys.shape[0]
    scores = torch.zeros(
        (num_heads, num_tokens),
        dtype=torch.float32,
        device=query.device,
    )
    for start in range(0, head_dim, group_size):
        end = min(start + group_size, head_dim)
        width = end - start
        q_group = query[:, start:end].to(torch.float32)
        k_group = ternary_keys[:, start:end]
        active = k_group.ne(0)
        negative = k_group.lt(0) & active
        powers2 = _powers(2, width, query.device)
        a_idx = (active.to(torch.long) * powers2).sum(dim=-1)
        neg_idx = (negative.to(torch.long) * powers2).sum(dim=-1)
        patterns = _binary_patterns(width, query.device)
        lut = torch.matmul(patterns, q_group.transpose(0, 1))
        scores += (
            lut.index_select(0, a_idx).transpose(0, 1)
            - 2.0 * lut.index_select(0, neg_idx).transpose(0, 1)
        )
    return scores


def _lut_overhead(
    *,
    method: str,
    head_dim: int,
    group_size: int,
    element_bytes: int = 2,
) -> dict[str, Any]:
    group_size = int(group_size)
    num_groups = int(math.ceil(float(head_dim) / float(group_size)))
    entries = 0
    for start in range(0, int(head_dim), group_size):
        width = min(group_size, int(head_dim) - start)
        if method == "direct_ternary_lut":
            entries += 3 ** width
            lookups_per_group = 1
        elif method == "as_lut":
            entries += 2 ** width
            lookups_per_group = 2
        else:
            raise ValueError(f"Unsupported LUT method: {method}")
    return {
        "method": method,
        "group_size": group_size,
        "head_dim": int(head_dim),
        "num_groups": num_groups,
        "lut_entries_per_query_head": entries,
        "lut_bytes_per_query_head": entries * int(element_bytes),
        "lookups_per_token": num_groups * lookups_per_group,
        "sketch_bits_per_dim": 2,
        "sketch_bytes_per_token_head": int(math.ceil(int(head_dim) * 2 / 8)),
        "note": (
            "Timing here is PyTorch reference scoring inside the native probe; "
            "a production selector should pre-encode sketches and use Triton/CUDA."
        ),
    }


def _rank_major_shared_indices(
    scores: torch.Tensor,
    candidate_indices: torch.Tensor,
    k: int,
) -> torch.Tensor:
    k = int(k)
    if k <= 0 or candidate_indices.numel() == 0:
        return candidate_indices.new_empty((0,))
    k = min(k, int(candidate_indices.numel()))
    local_scores = scores.index_select(1, candidate_indices)
    per_head_top = torch.topk(local_scores, k=k, dim=-1).indices
    selected: list[int] = []
    selected_set: set[int] = set()
    num_heads = int(per_head_top.shape[0])
    for rank in range(k):
        for head in range(num_heads):
            local_idx = int(per_head_top[head, rank].item())
            token_idx = int(candidate_indices[local_idx].item())
            if token_idx in selected_set:
                continue
            selected_set.add(token_idx)
            selected.append(token_idx)
            if len(selected) == k:
                return torch.tensor(selected, dtype=torch.long, device=scores.device)
    if len(selected) < k:
        # Duplicate-heavy top-k lists are rare, but fill deterministically by the
        # best mean score over heads to keep exactly the requested shared budget.
        mean_scores = local_scores.mean(dim=0)
        fill_order = torch.argsort(mean_scores, descending=True)
        for local_tensor in fill_order:
            token_idx = int(candidate_indices[int(local_tensor.item())].item())
            if token_idx in selected_set:
                continue
            selected_set.add(token_idx)
            selected.append(token_idx)
            if len(selected) == k:
                break
    return torch.tensor(selected, dtype=torch.long, device=scores.device)


@dataclass
class NativeSelectorProbeRecorder:
    output_root: str
    method_name: str
    dataset: str
    model_name: str
    sample_id: int
    prompt_tokens: int
    max_new_tokens: int
    signexp_bits: list[int] = field(default_factory=lambda: [2, 3, 4])
    candidate_multipliers: list[float] = field(default_factory=lambda: [1.0, 2.0, 4.0])
    signexp_dtypes: list[str] = field(default_factory=lambda: ["fp16"])
    gen_keep: int = 1024
    selector_lut_compare: bool = False
    selector_lut_group_sizes: list[int] = field(default_factory=lambda: [4, 8])
    selector_lut_methods: list[str] = field(default_factory=lambda: ["direct_ternary", "as"])
    selector_lut_timing_records: int = 64
    fixed_sink_keep: int = 0
    record_dense_signexp_selectors: bool = True
    extra: dict[str, Any] = field(default_factory=dict)
    overall: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    by_layer: dict[str, dict[str, dict[str, dict[str, float]]]] = field(default_factory=dict)
    by_layer_head: dict[str, dict[str, dict[str, dict[str, dict[str, float]]]]] = field(
        default_factory=dict
    )
    consistency: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    timing: dict[str, dict[str, float]] = field(default_factory=dict)
    overhead: dict[str, dict[str, Any]] = field(default_factory=dict)
    selected_rank_records: list[dict[str, Any]] = field(default_factory=list)
    _timed_records: int = 0

    def _bucket(self, selector: str, multiplier: float, layer_idx: int | None = None) -> dict[str, float]:
        mult_key = f"{float(multiplier):g}x"
        if layer_idx is None:
            self.overall.setdefault(selector, {})
            self.overall[selector].setdefault(mult_key, _empty_bucket())
            return self.overall[selector][mult_key]

        layer_key = str(int(layer_idx))
        self.by_layer.setdefault(layer_key, {})
        self.by_layer[layer_key].setdefault(selector, {})
        self.by_layer[layer_key][selector].setdefault(mult_key, _empty_bucket())
        return self.by_layer[layer_key][selector][mult_key]

    def _layer_head_bucket(
        self,
        selector: str,
        multiplier: float,
        layer_idx: int,
        head_idx: int,
    ) -> dict[str, float]:
        layer_key = str(int(layer_idx))
        head_key = str(int(head_idx))
        mult_key = f"{float(multiplier):g}x"
        self.by_layer_head.setdefault(layer_key, {})
        self.by_layer_head[layer_key].setdefault(head_key, {})
        self.by_layer_head[layer_key][head_key].setdefault(selector, {})
        self.by_layer_head[layer_key][head_key][selector].setdefault(mult_key, _empty_bucket())
        return self.by_layer_head[layer_key][head_key][selector][mult_key]

    def _consistency_bucket(self, selector: str, multiplier: float) -> dict[str, float]:
        mult_key = f"{float(multiplier):g}x"
        self.consistency.setdefault(selector, {})
        self.consistency[selector].setdefault(mult_key, _empty_consistency_bucket())
        return self.consistency[selector][mult_key]

    def _timing_bucket(self, name: str) -> dict[str, float]:
        self.timing.setdefault(name, _empty_timing_bucket())
        return self.timing[name]

    def _record_lut_method_timing(
        self,
        name: str,
        elapsed_us: float | None,
        candidate_tokens: int,
        query_heads: int,
    ) -> None:
        if elapsed_us is None:
            return
        _add_timing(
            self._timing_bucket(name),
            elapsed_us=float(elapsed_us),
            candidate_tokens=int(candidate_tokens),
            query_heads=int(query_heads),
        )

    def _record_selected_rank(
        self,
        *,
        selector: str,
        multiplier: float,
        decode_step: int,
        layer_idx: int,
        head_idx: int,
        candidate_idx: torch.Tensor,
        probs: torch.Tensor,
        exact_set_mask: torch.Tensor,
        fixed_sink_idx: torch.Tensor,
    ) -> None:
        keep_selectors = {
            "exact_topk_perhead",
            "retro_no_est_visible",
            "signonly",
            "signexp_fp16_b2",
            "signexp_fp16_b3",
            "signexp_fp16_b4",
        }
        if selector not in keep_selectors or float(multiplier) != 1.0:
            return
        if len(self.selected_rank_records) >= 8192:
            return
        if candidate_idx.numel() <= 0:
            return
        candidate_idx = candidate_idx.detach().to(torch.long)
        masses = probs.index_select(0, candidate_idx).detach().to(torch.float32)
        exact_hits = exact_set_mask.index_select(0, candidate_idx).detach().to(torch.bool)
        fixed = torch.zeros_like(candidate_idx, dtype=torch.bool)
        if fixed_sink_idx.numel() > 0:
            fixed_mask = torch.zeros_like(exact_set_mask, dtype=torch.bool)
            fixed_mask.index_fill_(0, fixed_sink_idx.to(torch.long), True)
            fixed = fixed_mask.index_select(0, candidate_idx)
        self.selected_rank_records.append(
            {
                "selector": selector,
                "multiplier": "1x",
                "decode_step": int(decode_step),
                "layer": int(layer_idx),
                "head": int(head_idx),
                "token_ids": [int(x) for x in candidate_idx[:512].cpu().tolist()],
                "full_attention_masses": [float(x) for x in masses[:512].cpu().tolist()],
                "is_exact_topk": [bool(x) for x in exact_hits[:512].cpu().tolist()],
                "is_fixed_sink": [bool(x) for x in fixed[:512].cpu().tolist()],
            }
        )

    def _add_lut_compare_scores(
        self,
        selector_scores: dict[str, torch.Tensor],
        query: torch.Tensor,
        candidate_keys: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if not self.selector_lut_compare:
            return {}

        consistency_baselines: dict[str, torch.Tensor] = {}
        device = candidate_keys.device
        timing_enabled = self._timed_records < int(self.selector_lut_timing_records)
        if timing_enabled:
            self._timed_records += 1

        methods = {str(x).strip().lower() for x in self.selector_lut_methods}
        needs_ternary = bool(
            methods
            & {
                "direct_ternary",
                "direct_ternary_lut",
                "as",
                "as_lut",
            }
        )
        for dtype_name in self.signexp_dtypes:
            dtype_name = str(dtype_name).lower()
            dense_key = f"signexp_{dtype_name}_b2"
            dense_b2 = selector_scores.get(dense_key)
            if dense_b2 is None:
                trunc_keys = _truncate_float_keep_topn(candidate_keys, 2, dtype_name)
                dense_b2 = torch.matmul(query, trunc_keys.transpose(0, 1))
            dense_b2_norm = dense_b2.to(torch.float32) * 0.5
            consistency_baselines[dtype_name] = dense_b2_norm

            ternary = None
            if needs_ternary:
                ternary, encode_us = _measure_us(
                    lambda dtype_name=dtype_name: _signexp_b2_ternary(candidate_keys, dtype_name),
                    device,
                    timing_enabled,
                )
                self._record_lut_method_timing(
                    f"encode_{dtype_name}_b2_to_ternary",
                    encode_us,
                    int(candidate_keys.shape[0]),
                    int(query.shape[0]),
                )

            for group_size in self.selector_lut_group_sizes:
                group_size = int(group_size)
                if "as_dense_equiv" in methods or "as_lut_dense_equiv" in methods:
                    selector = f"as_lut_{dtype_name}_g{group_size}"
                    selector_scores[selector] = dense_b2_norm
                    self.overhead.setdefault(
                        selector,
                        _lut_overhead(
                            method="as_lut",
                            head_dim=int(candidate_keys.shape[1]),
                            group_size=group_size,
                        ),
                    )
                if "direct_ternary" in methods or "direct_ternary_lut" in methods:
                    selector = f"direct_ternary_lut_{dtype_name}_g{group_size}"
                    scores, elapsed_us = _measure_us(
                        lambda group_size=group_size, ternary=ternary: _direct_ternary_lut_scores(
                            query,
                            ternary,
                            group_size,
                        ),
                        device,
                        timing_enabled,
                    )
                    selector_scores[selector] = scores
                    self._record_lut_method_timing(
                        selector,
                        elapsed_us,
                        int(candidate_keys.shape[0]),
                        int(query.shape[0]),
                    )
                    self.overhead.setdefault(
                        selector,
                        _lut_overhead(
                            method="direct_ternary_lut",
                            head_dim=int(candidate_keys.shape[1]),
                            group_size=group_size,
                        ),
                    )
                if "as" in methods or "as_lut" in methods:
                    selector = f"as_lut_{dtype_name}_g{group_size}"
                    scores, elapsed_us = _measure_us(
                        lambda group_size=group_size, ternary=ternary: _as_lut_scores(
                            query,
                            ternary,
                            group_size,
                        ),
                        device,
                        timing_enabled,
                    )
                    selector_scores[selector] = scores
                    self._record_lut_method_timing(
                        selector,
                        elapsed_us,
                        int(candidate_keys.shape[0]),
                        int(query.shape[0]),
                    )
                    self.overhead.setdefault(
                        selector,
                        _lut_overhead(
                            method="as_lut",
                            head_dim=int(candidate_keys.shape[1]),
                            group_size=group_size,
                        ),
                    )
        return consistency_baselines

    def record_scores(
        self,
        *,
        decode_step: int,
        layer_idx: int,
        exact_scores: torch.Tensor,
        query: torch.Tensor,
        candidate_keys: torch.Tensor,
        reference_mask: torch.Tensor,
        prompt_candidate_mask: torch.Tensor,
        gen_mask: torch.Tensor | None = None,
        head_offset: int = 0,
    ) -> None:
        if exact_scores.numel() == 0:
            return
        if exact_scores.dim() != 2 or query.dim() != 2 or candidate_keys.dim() != 2:
            return
        if exact_scores.shape[0] != query.shape[0] or exact_scores.shape[1] != candidate_keys.shape[0]:
            return

        with torch.no_grad():
            exact_scores = exact_scores.detach().to(torch.float32)
            query = query.detach().to(torch.float32)
            candidate_keys = candidate_keys.detach().to(torch.float32)
            reference_mask = reference_mask.detach().to(torch.bool)
            prompt_candidate_mask = prompt_candidate_mask.detach().to(torch.bool)
            if gen_mask is None:
                gen_mask = torch.zeros_like(prompt_candidate_mask, dtype=torch.bool)
            else:
                gen_mask = gen_mask.detach().to(torch.bool)
            prompt_indices = prompt_candidate_mask.nonzero(as_tuple=False).flatten()
            if prompt_indices.numel() == 0:
                return

            selector_scores: dict[str, torch.Tensor] = {
                "signonly": _sign_only_scores(query, candidate_keys)
            }
            for dtype_name in self.signexp_dtypes:
                dtype_name = str(dtype_name).lower()
                for bits in self.signexp_bits:
                    trunc_keys = _truncate_float_keep_topn(candidate_keys, int(bits), dtype_name)
                    selector_scores[f"signexp_{dtype_name}_b{int(bits)}"] = torch.matmul(
                        query,
                        trunc_keys.transpose(0, 1),
                    )
            consistency_baselines = self._add_lut_compare_scores(
                selector_scores,
                query,
                candidate_keys,
            )

            probs = torch.softmax(exact_scores, dim=-1, dtype=torch.float32)
            prompt_exact_scores = exact_scores.index_select(1, prompt_indices)

            for head in range(exact_scores.shape[0]):
                global_head_idx = int(head_offset) + int(head)
                native_ref_k = int((reference_mask[head] & prompt_candidate_mask).sum().item())
                if native_ref_k <= 0:
                    continue
                native_ref_k = min(native_ref_k, int(prompt_indices.numel()))

                fixed_sink_idx = prompt_indices.new_empty((0,))
                dynamic_indices = prompt_indices
                fixed_sink_k = 0
                dynamic_ref_k = native_ref_k
                if self.fixed_sink_keep > 0:
                    fixed_sink_idx = prompt_indices[
                        prompt_indices < int(self.fixed_sink_keep)
                    ]
                    fixed_sink_k = min(int(fixed_sink_idx.numel()), native_ref_k)
                    fixed_sink_idx = fixed_sink_idx[:fixed_sink_k]
                    dynamic_indices = prompt_indices[
                        prompt_indices >= int(self.fixed_sink_keep)
                    ]
                    dynamic_ref_k = min(
                        max(0, native_ref_k - fixed_sink_k),
                        int(dynamic_indices.numel()),
                    )

                if self.fixed_sink_keep > 0:
                    if dynamic_ref_k > 0:
                        dynamic_exact_scores = exact_scores[head].index_select(
                            0,
                            dynamic_indices,
                        )
                        exact_dynamic_local = torch.topk(
                            dynamic_exact_scores,
                            k=dynamic_ref_k,
                            dim=-1,
                        ).indices
                        exact_dynamic_idx = dynamic_indices.index_select(
                            0,
                            exact_dynamic_local,
                        )
                        exact_idx = torch.cat([fixed_sink_idx, exact_dynamic_idx], dim=0)
                    else:
                        exact_dynamic_idx = prompt_indices.new_empty((0,))
                        exact_idx = fixed_sink_idx
                    if exact_idx.numel() <= 0:
                        continue
                    sort_order = torch.argsort(
                        exact_scores[head].index_select(0, exact_idx),
                        descending=True,
                    )
                    exact_idx = exact_idx.index_select(0, sort_order)
                    miss_reference_idx = exact_dynamic_idx
                    ref_k = int(exact_idx.numel())
                else:
                    ref_k = native_ref_k
                    exact_local = torch.topk(prompt_exact_scores[head], k=ref_k, dim=-1).indices
                    exact_idx = prompt_indices.index_select(0, exact_local)
                    miss_reference_idx = exact_idx
                exact_set_mask = torch.zeros(
                    exact_scores.shape[1],
                    dtype=torch.bool,
                    device=exact_scores.device,
                )
                exact_set_mask.index_fill_(0, exact_idx, True)
                exact_topk_mass = float(probs[head].index_select(0, exact_idx).sum().item())
                self._record_selected_rank(
                    selector="exact_topk_perhead",
                    multiplier=1.0,
                    decode_step=decode_step,
                    layer_idx=layer_idx,
                    head_idx=global_head_idx,
                    candidate_idx=exact_idx,
                    probs=probs[head],
                    exact_set_mask=exact_set_mask,
                    fixed_sink_idx=fixed_sink_idx,
                )

                exact_top1 = miss_reference_idx[:1]
                exact_top8 = miss_reference_idx[: min(8, miss_reference_idx.numel())]
                exact_top32 = miss_reference_idx[: min(32, miss_reference_idx.numel())]
                fixed_sink_mass = (
                    float(probs[head].index_select(0, fixed_sink_idx).sum().item())
                    if fixed_sink_idx.numel() > 0
                    else 0.0
                )
                gen_indices = gen_mask.nonzero(as_tuple=False).flatten()
                gen_mass = (
                    float(probs[head].index_select(0, gen_indices).sum().item())
                    if gen_indices.numel() > 0
                    else 0.0
                )
                retro_candidate_mask = reference_mask[head] & prompt_candidate_mask
                retro_candidate_idx = retro_candidate_mask.nonzero(as_tuple=False).flatten()
                retro_candidate_k = int(retro_candidate_idx.numel())
                if retro_candidate_k > 0:
                    retro_hit_mask = retro_candidate_mask & exact_set_mask
                    retro_hits = int(retro_hit_mask.sum().item())
                    retro_recovered_mass = (
                        float(probs[head][retro_hit_mask].sum().item())
                        if retro_hits > 0
                        else 0.0
                    )
                    retro_candidate_mass = float(
                        probs[head].index_select(0, retro_candidate_idx).sum().item()
                    )
                    retro_metrics = {
                        "ref_k": float(ref_k),
                        "candidate_k": float(retro_candidate_k),
                        "hits": float(retro_hits),
                        "precision": float(retro_hits) / float(retro_candidate_k),
                        "recall": float(retro_hits) / float(ref_k),
                        "exact_topk_mass": exact_topk_mass,
                        "recovered_exact_topk_mass": retro_recovered_mass,
                        "missed_exact_topk_mass": max(
                            0.0,
                            exact_topk_mass - retro_recovered_mass,
                        ),
                        "candidate_mass": retro_candidate_mass,
                        "gen_mass": gen_mass,
                        "selected_non_sink_mass": max(0.0, retro_candidate_mass - fixed_sink_mass),
                        "candidate_plus_gen_mass": retro_candidate_mass + gen_mass,
                        "non_topk_candidate_mass": max(
                            0.0,
                            retro_candidate_mass - retro_recovered_mass,
                        ),
                        "fixed_sink_k": float(fixed_sink_k),
                        "dynamic_ref_k": float(dynamic_ref_k),
                        "fixed_sink_mass": fixed_sink_mass,
                        "fixed_sink_ref_mass_ratio": (
                            fixed_sink_mass / exact_topk_mass if exact_topk_mass > 0 else 0.0
                        ),
                        "fixed_sink_candidate_mass_ratio": (
                            fixed_sink_mass / retro_candidate_mass
                            if retro_candidate_mass > 0
                            else 0.0
                        ),
                        "has_top1": 1.0 if exact_top1.numel() > 0 else 0.0,
                        "top1_missed": (
                            0.0
                            if exact_top1.numel() == 0
                            or bool(retro_candidate_mask.index_select(0, exact_top1).all().item())
                            else 1.0
                        ),
                        "has_top8": 1.0 if exact_top8.numel() == 8 else 0.0,
                        "top8_any_missed": (
                            1.0
                            if exact_top8.numel() == 8
                            and not bool(
                                retro_candidate_mask.index_select(0, exact_top8).all().item()
                            )
                            else 0.0
                        ),
                        "has_top32": 1.0 if exact_top32.numel() == 32 else 0.0,
                        "top32_any_missed": (
                            1.0
                            if exact_top32.numel() == 32
                            and not bool(
                                retro_candidate_mask.index_select(0, exact_top32).all().item()
                            )
                            else 0.0
                        ),
                    }
                    _add(self._bucket("retro_no_est_visible", 1.0), retro_metrics)
                    _add(
                        self._bucket(
                            "retro_no_est_visible",
                            1.0,
                            layer_idx=layer_idx,
                        ),
                        retro_metrics,
                    )
                    _add(
                        self._layer_head_bucket(
                            "retro_no_est_visible",
                            1.0,
                            layer_idx,
                            global_head_idx,
                        ),
                        retro_metrics,
                    )
                    self._record_selected_rank(
                        selector="retro_no_est_visible",
                        multiplier=1.0,
                        decode_step=decode_step,
                        layer_idx=layer_idx,
                        head_idx=global_head_idx,
                        candidate_idx=retro_candidate_idx,
                        probs=probs[head],
                        exact_set_mask=exact_set_mask,
                        fixed_sink_idx=fixed_sink_idx,
                    )

                for selector, scores in selector_scores.items():
                    if (
                        not self.record_dense_signexp_selectors
                        and selector.startswith("signexp_")
                    ):
                        continue
                    prompt_selector_scores = scores[head].index_select(0, prompt_indices)
                    baseline_prompt_scores = None
                    if selector.startswith("direct_ternary_lut_") or selector.startswith("as_lut_"):
                        parts = selector.split("_")
                        dtype_name = parts[-2] if len(parts) >= 2 else ""
                        baseline = consistency_baselines.get(dtype_name)
                        if baseline is not None:
                            baseline_prompt_scores = baseline[head].index_select(0, prompt_indices)
                            score_err = float(
                                torch.max(
                                    torch.abs(prompt_selector_scores - baseline_prompt_scores)
                                ).item()
                            )
                        else:
                            score_err = 0.0
                    else:
                        score_err = 0.0
                    for multiplier in self.candidate_multipliers:
                        dynamic_candidate_k = 0
                        if self.fixed_sink_keep > 0:
                            dynamic_candidate_k = min(
                                int(dynamic_indices.numel()),
                                max(
                                    0,
                                    int(round(float(dynamic_ref_k) * float(multiplier))),
                                ),
                            )
                            if dynamic_candidate_k > 0:
                                dynamic_selector_scores = scores[head].index_select(
                                    0,
                                    dynamic_indices,
                                )
                                dynamic_candidate_local = torch.topk(
                                    dynamic_selector_scores,
                                    k=dynamic_candidate_k,
                                    dim=-1,
                                ).indices
                                dynamic_candidate_idx = dynamic_indices.index_select(
                                    0,
                                    dynamic_candidate_local,
                                )
                                candidate_idx = torch.cat(
                                    [fixed_sink_idx, dynamic_candidate_idx],
                                    dim=0,
                                )
                            else:
                                candidate_idx = fixed_sink_idx
                            candidate_k = int(candidate_idx.numel())
                        else:
                            candidate_k = min(
                                int(prompt_indices.numel()),
                                max(1, int(round(float(ref_k) * float(multiplier)))),
                            )
                            candidate_local = torch.topk(
                                prompt_selector_scores,
                                k=candidate_k,
                                dim=-1,
                            ).indices
                            candidate_idx = prompt_indices.index_select(0, candidate_local)
                        if candidate_k <= 0:
                            continue
                        candidate_mask = torch.zeros(
                            exact_scores.shape[1],
                            dtype=torch.bool,
                            device=exact_scores.device,
                        )
                        candidate_mask.index_fill_(0, candidate_idx, True)
                        hit_mask = candidate_mask & exact_set_mask
                        hits = int(hit_mask.sum().item())
                        recovered_mass = (
                            float(probs[head][hit_mask].sum().item()) if hits > 0 else 0.0
                        )
                        candidate_mass = float(
                            probs[head].index_select(0, candidate_idx).sum().item()
                        )
                        metrics = {
                            "ref_k": float(ref_k),
                            "candidate_k": float(candidate_k),
                            "hits": float(hits),
                            "precision": float(hits) / float(candidate_k),
                            "recall": float(hits) / float(ref_k),
                            "exact_topk_mass": exact_topk_mass,
                            "recovered_exact_topk_mass": recovered_mass,
                            "missed_exact_topk_mass": max(0.0, exact_topk_mass - recovered_mass),
                            "candidate_mass": candidate_mass,
                            "gen_mass": gen_mass,
                            "selected_non_sink_mass": max(0.0, candidate_mass - fixed_sink_mass),
                            "candidate_plus_gen_mass": candidate_mass + gen_mass,
                            "non_topk_candidate_mass": max(0.0, candidate_mass - recovered_mass),
                            "fixed_sink_k": float(fixed_sink_k),
                            "dynamic_ref_k": float(dynamic_ref_k),
                            "fixed_sink_mass": fixed_sink_mass,
                            "fixed_sink_ref_mass_ratio": (
                                fixed_sink_mass / exact_topk_mass if exact_topk_mass > 0 else 0.0
                            ),
                            "fixed_sink_candidate_mass_ratio": (
                                fixed_sink_mass / candidate_mass if candidate_mass > 0 else 0.0
                            ),
                            "has_top1": 1.0 if exact_top1.numel() > 0 else 0.0,
                            "top1_missed": (
                                0.0
                                if exact_top1.numel() == 0
                                or bool(candidate_mask.index_select(0, exact_top1).all().item())
                                else 1.0
                            ),
                            "has_top8": 1.0 if exact_top8.numel() == 8 else 0.0,
                            "top8_any_missed": (
                                1.0
                                if exact_top8.numel() == 8
                                and not bool(candidate_mask.index_select(0, exact_top8).all().item())
                                else 0.0
                            ),
                            "has_top32": 1.0 if exact_top32.numel() == 32 else 0.0,
                            "top32_any_missed": (
                                1.0
                                if exact_top32.numel() == 32
                                and not bool(candidate_mask.index_select(0, exact_top32).all().item())
                                else 0.0
                            ),
                        }
                        _add(self._bucket(selector, multiplier), metrics)
                        _add(self._bucket(selector, multiplier, layer_idx=layer_idx), metrics)
                        _add(
                            self._layer_head_bucket(
                                selector,
                                multiplier,
                                layer_idx,
                                global_head_idx,
                            ),
                            metrics,
                        )
                        self._record_selected_rank(
                            selector=selector,
                            multiplier=multiplier,
                            decode_step=decode_step,
                            layer_idx=layer_idx,
                            head_idx=global_head_idx,
                            candidate_idx=candidate_idx,
                            probs=probs[head],
                            exact_set_mask=exact_set_mask,
                            fixed_sink_idx=fixed_sink_idx,
                        )
                        if baseline_prompt_scores is not None:
                            if self.fixed_sink_keep > 0:
                                if dynamic_candidate_k > 0:
                                    baseline_dynamic_scores = baseline[head].index_select(
                                        0,
                                        dynamic_indices,
                                    )
                                    baseline_dynamic_local = torch.topk(
                                        baseline_dynamic_scores,
                                        k=dynamic_candidate_k,
                                        dim=-1,
                                    ).indices
                                    baseline_dynamic_idx = dynamic_indices.index_select(
                                        0,
                                        baseline_dynamic_local,
                                    )
                                    baseline_idx = torch.cat(
                                        [fixed_sink_idx, baseline_dynamic_idx],
                                        dim=0,
                                    )
                                else:
                                    baseline_idx = fixed_sink_idx
                            else:
                                baseline_local = torch.topk(
                                    baseline_prompt_scores,
                                    k=candidate_k,
                                    dim=-1,
                                ).indices
                                baseline_idx = prompt_indices.index_select(0, baseline_local)
                            baseline_mask = torch.zeros(
                                exact_scores.shape[1],
                                dtype=torch.bool,
                                device=exact_scores.device,
                            )
                            baseline_mask.index_fill_(0, baseline_idx, True)
                            overlap = int((candidate_mask & baseline_mask).sum().item())
                            _add_consistency(
                                self._consistency_bucket(selector, multiplier),
                                {
                                    "topk_overlap": float(overlap) / float(candidate_k),
                                    "topk_exact_match": 1.0 if overlap == candidate_k else 0.0,
                                    "score_max_abs_error": score_err,
                                },
                            )

                for base_selector, scores in selector_scores.items():
                    if not (base_selector.startswith("as_lut_") and base_selector.endswith("_g8")):
                        continue
                    shared_selector = f"{base_selector}_shared"
                    for multiplier in self.candidate_multipliers:
                        if self.fixed_sink_keep > 0:
                            dynamic_candidate_k = min(
                                int(dynamic_indices.numel()),
                                max(
                                    0,
                                    int(round(float(dynamic_ref_k) * float(multiplier))),
                                ),
                            )
                        else:
                            dynamic_candidate_k = min(
                                int(prompt_indices.numel()),
                                max(1, int(round(float(ref_k) * float(multiplier)))),
                            )
                        if dynamic_candidate_k > 0:
                            shared_dynamic_idx = _rank_major_shared_indices(
                                scores,
                                dynamic_indices,
                                dynamic_candidate_k,
                            )
                            candidate_idx = torch.cat([fixed_sink_idx, shared_dynamic_idx], dim=0)
                        else:
                            candidate_idx = fixed_sink_idx
                        candidate_k = int(candidate_idx.numel())
                        if candidate_k <= 0:
                            continue
                        candidate_mask = torch.zeros(
                            exact_scores.shape[1],
                            dtype=torch.bool,
                            device=exact_scores.device,
                        )
                        candidate_mask.index_fill_(0, candidate_idx, True)
                        hit_mask = candidate_mask & exact_set_mask
                        hits = int(hit_mask.sum().item())
                        recovered_mass = (
                            float(probs[head][hit_mask].sum().item()) if hits > 0 else 0.0
                        )
                        candidate_mass = float(
                            probs[head].index_select(0, candidate_idx).sum().item()
                        )
                        metrics = {
                            "ref_k": float(ref_k),
                            "candidate_k": float(candidate_k),
                            "hits": float(hits),
                            "precision": float(hits) / float(candidate_k),
                            "recall": float(hits) / float(ref_k),
                            "exact_topk_mass": exact_topk_mass,
                            "recovered_exact_topk_mass": recovered_mass,
                            "missed_exact_topk_mass": max(0.0, exact_topk_mass - recovered_mass),
                            "candidate_mass": candidate_mass,
                            "gen_mass": gen_mass,
                            "selected_non_sink_mass": max(0.0, candidate_mass - fixed_sink_mass),
                            "candidate_plus_gen_mass": candidate_mass + gen_mass,
                            "non_topk_candidate_mass": max(0.0, candidate_mass - recovered_mass),
                            "fixed_sink_k": float(fixed_sink_k),
                            "dynamic_ref_k": float(dynamic_ref_k),
                            "fixed_sink_mass": fixed_sink_mass,
                            "fixed_sink_ref_mass_ratio": (
                                fixed_sink_mass / exact_topk_mass if exact_topk_mass > 0 else 0.0
                            ),
                            "fixed_sink_candidate_mass_ratio": (
                                fixed_sink_mass / candidate_mass if candidate_mass > 0 else 0.0
                            ),
                            "has_top1": 1.0 if exact_top1.numel() > 0 else 0.0,
                            "top1_missed": (
                                0.0
                                if exact_top1.numel() == 0
                                or bool(candidate_mask.index_select(0, exact_top1).all().item())
                                else 1.0
                            ),
                            "has_top8": 1.0 if exact_top8.numel() == 8 else 0.0,
                            "top8_any_missed": (
                                1.0
                                if exact_top8.numel() == 8
                                and not bool(candidate_mask.index_select(0, exact_top8).all().item())
                                else 0.0
                            ),
                            "has_top32": 1.0 if exact_top32.numel() == 32 else 0.0,
                            "top32_any_missed": (
                                1.0
                                if exact_top32.numel() == 32
                                and not bool(candidate_mask.index_select(0, exact_top32).all().item())
                                else 0.0
                            ),
                        }
                        _add(self._bucket(shared_selector, multiplier), metrics)
                        _add(self._bucket(shared_selector, multiplier, layer_idx=layer_idx), metrics)
                        _add(
                            self._layer_head_bucket(
                                shared_selector,
                                multiplier,
                                layer_idx,
                                global_head_idx,
                            ),
                            metrics,
                        )

    def finalize(self) -> dict[str, Any]:
        raw_dir = os.path.join(self.output_root, "raw", _sanitize(self.method_name), _sanitize(self.dataset))
        summary_dir = os.path.join(self.output_root, "summary")
        os.makedirs(raw_dir, exist_ok=True)
        os.makedirs(summary_dir, exist_ok=True)
        summary = {
            "model_name": self.model_name,
            "method": self.method_name,
            "task": self.dataset,
            "sample_id": int(self.sample_id),
            "prompt_len": int(self.prompt_tokens),
            "max_new_tokens": int(self.max_new_tokens),
            "signexp_bits": [int(x) for x in self.signexp_bits],
            "candidate_multipliers": [float(x) for x in self.candidate_multipliers],
            "signexp_dtypes": [str(x) for x in self.signexp_dtypes],
            "gen_keep": int(self.gen_keep),
            "selector_lut_compare": bool(self.selector_lut_compare),
            "selector_lut_group_sizes": [int(x) for x in self.selector_lut_group_sizes],
            "selector_lut_methods": [str(x) for x in self.selector_lut_methods],
            "selector_lut_timing_records": int(self.selector_lut_timing_records),
            "fixed_sink_keep": int(self.fixed_sink_keep),
            "overall": {
                selector: {
                    mult: _finalize_bucket(bucket)
                    for mult, bucket in sorted(mult_buckets.items())
                }
                for selector, mult_buckets in sorted(self.overall.items())
            },
            "by_layer": {
                layer: {
                    selector: {
                        mult: _finalize_bucket(bucket)
                        for mult, bucket in sorted(mult_buckets.items())
                    }
                    for selector, mult_buckets in sorted(selector_buckets.items())
                }
                for layer, selector_buckets in sorted(
                    self.by_layer.items(),
                    key=lambda kv: int(kv[0]),
                )
            },
            "by_layer_head": {
                layer: {
                    head: {
                        selector: {
                            mult: _finalize_bucket(bucket)
                            for mult, bucket in sorted(mult_buckets.items())
                        }
                        for selector, mult_buckets in sorted(selector_buckets.items())
                    }
                    for head, selector_buckets in sorted(
                        head_buckets.items(),
                        key=lambda kv: int(kv[0]),
                    )
                }
                for layer, head_buckets in sorted(
                    self.by_layer_head.items(),
                    key=lambda kv: int(kv[0]),
                )
            },
            "consistency_vs_dense_b2": {
                selector: {
                    mult: _finalize_consistency_bucket(bucket)
                    for mult, bucket in sorted(mult_buckets.items())
                }
                for selector, mult_buckets in sorted(self.consistency.items())
            },
            "timing": {
                name: _finalize_timing_bucket(bucket)
                for name, bucket in sorted(self.timing.items())
            },
            "overhead": {
                name: dict(values)
                for name, values in sorted(self.overhead.items())
            },
            "selected_rank_records": self.selected_rank_records,
            "extra": self.extra,
        }
        sample_path = os.path.join(raw_dir, f"sid{int(self.sample_id)}_selector_probe_summary.json")
        with open(sample_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        summary["summary_file"] = sample_path
        with open(
            os.path.join(summary_dir, f"{_sanitize(self.method_name)}__{_sanitize(self.dataset)}__samples.jsonl"),
            "a",
            encoding="utf-8",
        ) as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")
        return summary
