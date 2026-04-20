import json
import os
from dataclasses import dataclass, field
from collections import Counter
from statistics import mean, pstdev
from typing import Any


def _safe_mean(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def _safe_std(values: list[float]) -> float:
    return float(pstdev(values)) if len(values) > 1 else 0.0


def _flatten_cluster_sizes(records: list[dict[str, Any]], field: str) -> list[int]:
    values: list[int] = []
    for record in records:
        groups = record.get(field)
        if groups is None:
            continue
        for group_sizes in groups:
            values.extend(int(x) for x in group_sizes)
    return values


def _hist_by_group(groups: list[list[int]]) -> list[dict[str, int]]:
    return [
        {str(k): int(v) for k, v in sorted(Counter(int(x) for x in group_sizes).items())}
        for group_sizes in groups
    ]


def _flatten_cluster_hist(records: list[dict[str, Any]], field: str) -> list[int]:
    values: list[int] = []
    for record in records:
        groups = record.get(field)
        if groups is None:
            continue
        for group_hist in groups:
            for size, count in group_hist.items():
                values.extend([int(size)] * int(count))
    return values


def _flatten_cluster_values(records: list[dict[str, Any]], raw_field: str, hist_field: str) -> list[int]:
    raw_values = _flatten_cluster_sizes(records, raw_field)
    if raw_values:
        return raw_values
    return _flatten_cluster_hist(records, hist_field)


def _cluster_size_summary(values: list[int]) -> dict[str, Any]:
    nonzero = [int(x) for x in values if int(x) > 0]
    hist = dict(sorted(Counter(int(x) for x in values).items()))
    nonzero_hist = dict(sorted(Counter(nonzero).items()))
    return {
        "count": len(values),
        "nonzero_count": len(nonzero),
        "zero_count": len(values) - len(nonzero),
        "mean": _safe_mean([float(x) for x in values]),
        "nonzero_mean": _safe_mean([float(x) for x in nonzero]),
        "std": _safe_std([float(x) for x in values]),
        "min": int(min(values)) if values else None,
        "max": int(max(values)) if values else None,
        "nonzero_min": int(min(nonzero)) if nonzero else None,
        "nonzero_max": int(max(nonzero)) if nonzero else None,
        "exact_16_count": sum(1 for x in values if int(x) == 16),
        "exact_16_ratio": (sum(1 for x in values if int(x) == 16) / len(values)) if values else None,
        "nonzero_exact_16_ratio": (sum(1 for x in nonzero if int(x) == 16) / len(nonzero)) if nonzero else None,
        "histogram": {str(k): int(v) for k, v in hist.items()},
        "nonzero_histogram": {str(k): int(v) for k, v in nonzero_hist.items()},
    }


@dataclass
class RetroSampleBudgetRecorder:
    output_root: str
    dataset: str
    model_name: str
    attn_type: str
    sample_id: int
    prompt_tokens: int
    max_new_tokens: int
    extra: dict[str, Any] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)

    def record(
        self,
        *,
        decode_step: int,
        layer_idx: int,
        static_len: int,
        exact_head_counts: list[int],
        estimated_head_counts: list[int],
        all_cluster_sizes_by_group: list[list[int]] | None = None,
        retrieval_cluster_ids_by_group: list[list[int]] | None = None,
        retrieval_cluster_sizes_by_group: list[list[int]] | None = None,
        estimation_cluster_ids_by_group: list[list[int]] | None = None,
        estimation_cluster_sizes_by_group: list[list[int]] | None = None,
        group_size: int | None = None,
        nprobe: int | None = None,
        es_cluster_num: int | None = None,
        mode: str = "sparse",
    ) -> None:
        exact_avg = _safe_mean([float(x) for x in exact_head_counts])
        est_avg = _safe_mean([float(x) for x in estimated_head_counts])
        retrieval_head_counts = [max(int(x) - int(static_len), 0) for x in exact_head_counts]
        retrieval_avg = _safe_mean([float(x) for x in retrieval_head_counts])
        record = {
            "decode_step": int(decode_step),
            "layer_idx": int(layer_idx),
            "mode": str(mode),
            "static_len": int(static_len),
            "exact_head_counts": [int(x) for x in exact_head_counts],
            "estimated_head_counts": [int(x) for x in estimated_head_counts],
            "retrieval_head_counts": retrieval_head_counts,
            "avg_exact_tokens_per_head": exact_avg,
            "avg_estimated_tokens_per_head": est_avg,
            "avg_retrieval_tokens_per_head": retrieval_avg,
        }
        if group_size is not None:
            record["group_size"] = int(group_size)
        if nprobe is not None:
            record["nprobe"] = int(nprobe)
        if es_cluster_num is not None:
            record["es_cluster_num"] = int(es_cluster_num)
        keep_raw = os.environ.get("RETRO_CLUSTER_STATS_RAW", "0") == "1"
        if all_cluster_sizes_by_group is not None:
            record["all_cluster_size_hist_by_group"] = _hist_by_group(all_cluster_sizes_by_group)
            if keep_raw:
                record["all_cluster_sizes_by_group"] = all_cluster_sizes_by_group
        if retrieval_cluster_ids_by_group is not None:
            if keep_raw:
                record["retrieval_cluster_ids_by_group"] = retrieval_cluster_ids_by_group
        if retrieval_cluster_sizes_by_group is not None:
            record["retrieval_cluster_size_hist_by_group"] = _hist_by_group(retrieval_cluster_sizes_by_group)
            if keep_raw:
                record["retrieval_cluster_sizes_by_group"] = retrieval_cluster_sizes_by_group
        if estimation_cluster_ids_by_group is not None:
            if keep_raw:
                record["estimation_cluster_ids_by_group"] = estimation_cluster_ids_by_group
        if estimation_cluster_sizes_by_group is not None:
            record["estimation_cluster_size_hist_by_group"] = _hist_by_group(estimation_cluster_sizes_by_group)
            if keep_raw:
                record["estimation_cluster_sizes_by_group"] = estimation_cluster_sizes_by_group
        self.records.append(record)

    def finalize(self) -> dict[str, Any]:
        os.makedirs(self.output_root, exist_ok=True)
        detail_dir = os.path.join(self.output_root, "details")
        os.makedirs(detail_dir, exist_ok=True)

        exact_avgs = [float(r["avg_exact_tokens_per_head"]) for r in self.records]
        est_avgs = [float(r["avg_estimated_tokens_per_head"]) for r in self.records]
        retrieval_avgs = [float(r["avg_retrieval_tokens_per_head"]) for r in self.records]
        static_lens = [float(r["static_len"]) for r in self.records]
        cluster_summary = {
            "all_clusters": _cluster_size_summary(
                _flatten_cluster_values(
                    self.records,
                    "all_cluster_sizes_by_group",
                    "all_cluster_size_hist_by_group",
                )
            ),
            "retrieval_clusters": _cluster_size_summary(
                _flatten_cluster_values(
                    self.records,
                    "retrieval_cluster_sizes_by_group",
                    "retrieval_cluster_size_hist_by_group",
                )
            ),
            "estimation_clusters": _cluster_size_summary(
                _flatten_cluster_values(
                    self.records,
                    "estimation_cluster_sizes_by_group",
                    "estimation_cluster_size_hist_by_group",
                )
            ),
        }

        detail_name = (
            f"{self.dataset}__sid{self.sample_id}__"
            f"{self.model_name.replace('/', '-')}__{self.attn_type}.json"
        )
        detail_path = os.path.join(detail_dir, detail_name)
        with open(detail_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dataset": self.dataset,
                    "model_name": self.model_name,
                    "attn_type": self.attn_type,
                    "sample_id": self.sample_id,
                    "prompt_tokens": self.prompt_tokens,
                    "max_new_tokens": self.max_new_tokens,
                    "records": self.records,
                    "extra": self.extra,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        summary = {
            "dataset": self.dataset,
            "model_name": self.model_name,
            "attn_type": self.attn_type,
            "sample_id": int(self.sample_id),
            "prompt_tokens": int(self.prompt_tokens),
            "max_new_tokens": int(self.max_new_tokens),
            "num_layer_step_records": len(self.records),
            "avg_exact_tokens_per_head_layer_step": _safe_mean(exact_avgs),
            "std_exact_tokens_per_head_layer_step": _safe_std(exact_avgs),
            "avg_estimated_tokens_per_head_layer_step": _safe_mean(est_avgs),
            "std_estimated_tokens_per_head_layer_step": _safe_std(est_avgs),
            "avg_retrieval_tokens_per_head_layer_step": _safe_mean(retrieval_avgs),
            "avg_steady_tokens_per_head_layer_step": _safe_mean(static_lens),
            "cluster_size_summary": cluster_summary,
            "detail_file": detail_path,
            "extra": self.extra,
        }

        summary_path = os.path.join(self.output_root, "sample_budget_map.jsonl")
        with open(summary_path, "a", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False)
            f.write("\n")
        return summary
