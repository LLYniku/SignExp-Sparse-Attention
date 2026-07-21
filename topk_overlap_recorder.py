from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

import torch


def _empty_bucket() -> dict[str, float]:
    return {
        "records": 0,
        "sum_hit_rate_with_gen": 0.0,
        "sum_hit_rate_prompt_only": 0.0,
        "prompt_records": 0,
        "sum_visible_softmax_mass": 0.0,
        "sum_topk_softmax_mass": 0.0,
        "sum_gen_softmax_mass": 0.0,
        "sum_visible_count": 0.0,
        "sum_prompt_visible_count": 0.0,
        "sum_gen_visible_count": 0.0,
        "gen_mismatch_records": 0,
    }


def _add(bucket: dict[str, float], metrics: dict[str, float]) -> None:
    bucket["records"] += 1
    bucket["sum_hit_rate_with_gen"] += metrics["hit_rate_with_gen"]
    if metrics["hit_rate_prompt_only"] is not None:
        bucket["sum_hit_rate_prompt_only"] += metrics["hit_rate_prompt_only"]
        bucket["prompt_records"] += 1
    bucket["sum_visible_softmax_mass"] += metrics["visible_softmax_mass"]
    bucket["sum_topk_softmax_mass"] += metrics["topk_softmax_mass"]
    bucket["sum_gen_softmax_mass"] += metrics["gen_softmax_mass"]
    bucket["sum_visible_count"] += metrics["visible_count"]
    bucket["sum_prompt_visible_count"] += metrics["prompt_visible_count"]
    bucket["sum_gen_visible_count"] += metrics["gen_visible_count"]
    if metrics["gen_selected_count"] != metrics["gen_visible_count"]:
        bucket["gen_mismatch_records"] += 1


def _finalize_bucket(bucket: dict[str, float]) -> dict[str, Any]:
    records = int(bucket["records"])
    prompt_records = int(bucket["prompt_records"])
    if records <= 0:
        return {
            "records": 0,
            "avg_hit_rate_with_gen": None,
            "avg_hit_rate_prompt_only": None,
            "avg_visible_softmax_mass": None,
            "avg_topk_softmax_mass": None,
            "avg_gen_softmax_mass": None,
            "avg_visible_count": None,
            "avg_prompt_visible_count": None,
            "avg_gen_visible_count": None,
            "gen_mismatch_records": 0,
        }
    return {
        "records": records,
        "avg_hit_rate_with_gen": bucket["sum_hit_rate_with_gen"] / records,
        "avg_hit_rate_prompt_only": (
            bucket["sum_hit_rate_prompt_only"] / prompt_records
            if prompt_records > 0
            else None
        ),
        "avg_visible_softmax_mass": bucket["sum_visible_softmax_mass"] / records,
        "avg_topk_softmax_mass": bucket["sum_topk_softmax_mass"] / records,
        "avg_gen_softmax_mass": bucket["sum_gen_softmax_mass"] / records,
        "avg_visible_count": bucket["sum_visible_count"] / records,
        "avg_prompt_visible_count": bucket["sum_prompt_visible_count"] / records,
        "avg_gen_visible_count": bucket["sum_gen_visible_count"] / records,
        "gen_mismatch_records": int(bucket["gen_mismatch_records"]),
    }


@dataclass
class NativeTopKOverlapRecorder:
    output_root: str
    method_name: str
    dataset: str
    model_name: str
    sample_id: int
    prompt_tokens: int
    max_new_tokens: int
    gen_keep: int = 1024
    extra: dict[str, Any] = field(default_factory=dict)
    overall: dict[str, float] = field(default_factory=_empty_bucket)
    by_layer: dict[str, dict[str, float]] = field(default_factory=dict)
    by_layer_head: dict[str, dict[str, float]] = field(default_factory=dict)

    def record_scores(
        self,
        *,
        decode_step: int,
        layer_idx: int,
        scores: torch.Tensor,
        selected_mask: torch.Tensor,
        prompt_candidate_mask: torch.Tensor,
        gen_mask: torch.Tensor,
    ) -> None:
        if scores.numel() == 0:
            return
        scores = scores.detach().to(torch.float32)
        selected_mask = selected_mask.detach().to(torch.bool)
        prompt_candidate_mask = prompt_candidate_mask.detach().to(torch.bool)
        gen_mask = gen_mask.detach().to(torch.bool)
        if scores.dim() != 2 or selected_mask.shape != scores.shape:
            return

        probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
        layer_key = str(int(layer_idx))
        self.by_layer.setdefault(layer_key, _empty_bucket())
        prompt_indices = prompt_candidate_mask.nonzero(as_tuple=False).flatten()
        gen_indices = gen_mask.nonzero(as_tuple=False).flatten()
        gen_visible_count = int(gen_indices.numel())

        for head in range(scores.shape[0]):
            head_selected = selected_mask[head]
            prompt_selected = head_selected & prompt_candidate_mask
            prompt_k = int(prompt_selected.sum().item())
            visible_count = int(head_selected.sum().item())
            gen_selected_count = int((head_selected & gen_mask).sum().item())
            hit_prompt = 0
            hit_prompt_rate = None
            topk_prompt_mass = 0.0

            if prompt_k > 0 and prompt_indices.numel() > 0:
                head_prompt_scores = scores[head].index_select(0, prompt_indices)
                k = min(prompt_k, int(prompt_indices.numel()))
                topk_local = torch.topk(head_prompt_scores, k=k, dim=-1).indices
                topk_idx = prompt_indices.index_select(0, topk_local)
                hit_prompt = int(head_selected.index_select(0, topk_idx).sum().item())
                hit_prompt_rate = float(hit_prompt) / float(prompt_k)
                topk_prompt_mass = float(probs[head].index_select(0, topk_idx).sum().item())

            gen_mass = (
                float(probs[head].index_select(0, gen_indices).sum().item())
                if gen_visible_count > 0
                else 0.0
            )
            denom_with_gen = prompt_k + gen_visible_count
            hit_rate_with_gen = (
                float(hit_prompt + gen_visible_count) / float(denom_with_gen)
                if denom_with_gen > 0
                else 0.0
            )
            visible_mass = float(probs[head][head_selected].sum().item()) if visible_count > 0 else 0.0
            metrics = {
                "hit_rate_with_gen": hit_rate_with_gen,
                "hit_rate_prompt_only": hit_prompt_rate,
                "visible_softmax_mass": visible_mass,
                "topk_softmax_mass": topk_prompt_mass + gen_mass,
                "gen_softmax_mass": gen_mass,
                "visible_count": float(visible_count),
                "prompt_visible_count": float(prompt_k),
                "gen_visible_count": float(gen_visible_count),
                "gen_selected_count": float(gen_selected_count),
            }
            _add(self.overall, metrics)
            _add(self.by_layer[layer_key], metrics)
            layer_head_key = f"{int(layer_idx)}:{int(head)}"
            self.by_layer_head.setdefault(layer_head_key, _empty_bucket())
            _add(self.by_layer_head[layer_head_key], metrics)

    def finalize(self) -> dict[str, Any]:
        raw_dir = os.path.join(self.output_root, "raw", self.method_name, self.dataset)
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
            "gen_keep": int(self.gen_keep),
            "overall": _finalize_bucket(self.overall),
            "by_layer": {
                layer: _finalize_bucket(bucket)
                for layer, bucket in sorted(self.by_layer.items(), key=lambda kv: int(kv[0]))
            },
            "by_layer_head": {
                key: _finalize_bucket(bucket)
                for key, bucket in sorted(
                    self.by_layer_head.items(),
                    key=lambda kv: tuple(int(x) for x in kv[0].split(":")),
                )
            },
            "extra": self.extra,
        }
        sample_path = os.path.join(raw_dir, f"sid{self.sample_id}_topk_overlap_summary.json")
        with open(sample_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        summary["summary_file"] = sample_path
        with open(
            os.path.join(summary_dir, f"{self.method_name}__{self.dataset}__samples.jsonl"),
            "a",
            encoding="utf-8",
        ) as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")
        return summary
