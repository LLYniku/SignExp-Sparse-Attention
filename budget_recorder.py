import json
import os
from dataclasses import dataclass, field
from statistics import mean, pstdev
from typing import Any


def _safe_mean(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def _safe_std(values: list[float]) -> float:
    return float(pstdev(values)) if len(values) > 1 else 0.0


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
        mode: str = "sparse",
    ) -> None:
        exact_avg = _safe_mean([float(x) for x in exact_head_counts])
        est_avg = _safe_mean([float(x) for x in estimated_head_counts])
        retrieval_head_counts = [max(int(x) - int(static_len), 0) for x in exact_head_counts]
        retrieval_avg = _safe_mean([float(x) for x in retrieval_head_counts])
        self.records.append(
            {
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
        )

    def finalize(self) -> dict[str, Any]:
        os.makedirs(self.output_root, exist_ok=True)
        detail_dir = os.path.join(self.output_root, "details")
        os.makedirs(detail_dir, exist_ok=True)

        exact_avgs = [float(r["avg_exact_tokens_per_head"]) for r in self.records]
        est_avgs = [float(r["avg_estimated_tokens_per_head"]) for r in self.records]
        retrieval_avgs = [float(r["avg_retrieval_tokens_per_head"]) for r in self.records]
        static_lens = [float(r["static_len"]) for r in self.records]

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
            "detail_file": detail_path,
            "extra": self.extra,
        }

        summary_path = os.path.join(self.output_root, "sample_budget_map.jsonl")
        with open(summary_path, "a", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False)
            f.write("\n")
        return summary
