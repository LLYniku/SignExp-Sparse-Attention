from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any


def _safe_int_list(values) -> list[int]:
    return [int(x) for x in values]


def _sanitize(name: str) -> str:
    return str(name).replace("/", "-").replace("\\", "-").replace(" ", "_")


@dataclass
class VisibleTokenAuditRecorder:
    output_root: str
    method_name: str
    dataset: str
    model_name: str
    sample_id: int
    prompt_tokens: int
    max_new_tokens: int
    target_steps: list[int]
    extra: dict[str, Any] = field(default_factory=dict)
    store_token_details: bool = True
    target_records: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.target_step_set = {int(x) for x in self.target_steps}
        self.union_token_set: set[int] = set()

    def wants_step(self, step_idx: int) -> bool:
        return int(step_idx) in self.target_step_set

    def record(
        self,
        *,
        method_family: str,
        decode_step: int,
        layer_idx: int,
        group_idx: int,
        kv_head_idx: int,
        head_start: int,
        visible_tokens: int,
        selected_token_ids: list[int],
        selected_token_types: list[str],
        selected_token_weights_mean: list[float],
        generated_count: int,
        retrieval_clusters: list[dict[str, Any]] | None = None,
        score_note: str = "",
        extra_metrics: dict[str, Any] | None = None,
    ) -> None:
        if not self.wants_step(decode_step):
            return
        extra_metrics = {} if extra_metrics is None else dict(extra_metrics)
        if not self.store_token_details:
            for key, value in list(extra_metrics.items()):
                if isinstance(value, (list, tuple)):
                    extra_metrics.pop(key, None)
        precomputed_split = bool(extra_metrics.pop("_precomputed_visible_split", False))
        token_ids = _safe_int_list(selected_token_ids)
        self.union_token_set.update(token_ids)
        token_types = [str(x) for x in selected_token_types]
        token_weights = [float(x) for x in selected_token_weights_mean]
        prompt_len = int(self.prompt_tokens)
        answer_positions = []
        answer_alignment = self.extra.get("answer_alignment") if isinstance(self.extra, dict) else None
        if isinstance(answer_alignment, dict):
            answer_positions = _safe_int_list(answer_alignment.get("answer_positions") or [])
        answer_set = {int(x) for x in answer_positions}
        sink4_count = 0
        gen_visible_count = 0
        selected_non_sink_prompt_count = 0
        sink4_mass = 0.0
        gen_mass = 0.0
        selected_non_sink_prompt_mass = 0.0
        answer_count = 0
        answer_mass = 0.0
        for token_id, token_weight in zip(token_ids, token_weights):
            if int(token_id) in answer_set:
                answer_count += 1
                answer_mass += float(token_weight)
            if token_id < 4:
                sink4_count += 1
                sink4_mass += float(token_weight)
            elif token_id >= prompt_len:
                gen_visible_count += 1
                gen_mass += float(token_weight)
            else:
                selected_non_sink_prompt_count += 1
                selected_non_sink_prompt_mass += float(token_weight)
        prompt_visible_count = sink4_count + selected_non_sink_prompt_count
        prompt_visible_mass = sink4_mass + selected_non_sink_prompt_mass
        total_visible_mass = sink4_mass + gen_mass + selected_non_sink_prompt_mass

        record = {
            "method_family": method_family,
            "decode_step": int(decode_step),
            "layer_idx": int(layer_idx),
            "group_idx": int(group_idx),
            "kv_head_idx": int(kv_head_idx),
            "head_start": int(head_start),
            "head_idx": int(head_start),
            "visible_tokens": int(visible_tokens),
            "visible_count": int(len(token_ids)),
            "generated_count": int(generated_count),
            "selected_token_ids": token_ids if self.store_token_details else [],
            "selected_token_types": token_types if self.store_token_details else [],
            "selected_token_weights_mean": token_weights if self.store_token_details else [],
            "retrieval_clusters": (retrieval_clusters or []) if self.store_token_details else [],
            "score_note": str(score_note),
        }
        record.update(extra_metrics)
        if not precomputed_split:
            record.update(
                {
                    "visible_count": int(len(token_ids)),
                    "sink4_count": int(sink4_count),
                    "gen_visible_count": int(gen_visible_count),
                    "selected_non_sink_prompt_count": int(selected_non_sink_prompt_count),
                    "prompt_visible_count": int(prompt_visible_count),
                    "sink4_mass": float(sink4_mass),
                    "gen_mass": float(gen_mass),
                    "selected_non_sink_prompt_mass": float(selected_non_sink_prompt_mass),
                    "prompt_visible_mass": float(prompt_visible_mass),
                    "total_visible_mass": float(total_visible_mass),
                    "answer_positions": answer_positions,
                    "answer_count": int(answer_count),
                    "answer_mass": float(answer_mass),
                    "answer_recall": (
                        float(answer_count) / float(len(answer_set)) if answer_set else None
                    ),
                    "answer_mass_recall": (
                        float(answer_count) / float(len(answer_set)) if answer_set else None
                    ),
                    "head_hit": bool(answer_count > 0) if answer_set else None,
                    "ans_mass_share": (
                        float(answer_mass) / float(total_visible_mass) if total_visible_mass > 0 else 0.0
                    ),
                }
            )
        self.target_records.append(record)

    def finalize(self) -> dict[str, Any]:
        raw_dir = os.path.join(self.output_root, "raw", _sanitize(self.method_name), _sanitize(self.dataset))
        summary_dir = os.path.join(self.output_root, "summary")
        os.makedirs(raw_dir, exist_ok=True)
        os.makedirs(summary_dir, exist_ok=True)
        payload = {
            "method": self.method_name,
            "dataset": self.dataset,
            "model_name": self.model_name,
            "sample_id": int(self.sample_id),
            "prompt_tokens": int(self.prompt_tokens),
            "max_new_tokens": int(self.max_new_tokens),
            "target_steps": _safe_int_list(self.target_steps),
            "num_target_records": len(self.target_records),
            "union_visible": len(self.union_token_set),
            "target_records": self.target_records,
            "store_token_details": bool(self.store_token_details),
            "extra": self.extra,
        }
        sample_path = os.path.join(raw_dir, f"sid{int(self.sample_id)}_visible_audit.json")
        with open(sample_path, "w", encoding="utf-8") as f:
            json.dump(
                payload,
                f,
                ensure_ascii=False,
                indent=2 if self.store_token_details else None,
            )
        summary = {
            "method": self.method_name,
            "dataset": self.dataset,
            "model_name": self.model_name,
            "sample_id": int(self.sample_id),
            "prompt_tokens": int(self.prompt_tokens),
            "max_new_tokens": int(self.max_new_tokens),
            "target_steps": _safe_int_list(self.target_steps),
            "num_target_records": len(self.target_records),
            "union_visible": len(self.union_token_set),
            "store_token_details": bool(self.store_token_details),
            "audit_file": sample_path,
            "extra": self.extra,
        }
        with open(
            os.path.join(summary_dir, f"{_sanitize(self.method_name)}__{_sanitize(self.dataset)}__samples.jsonl"),
            "a",
            encoding="utf-8",
        ) as f:
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")
        return summary
