#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


METRICS = [
    "avg_ref_k",
    "avg_candidate_k",
    "avg_precision",
    "avg_recall",
    "micro_precision",
    "micro_recall",
    "avg_exact_topk_mass",
    "avg_recovered_exact_topk_mass",
    "avg_missed_exact_topk_mass",
    "recovered_exact_topk_mass_ratio",
    "missed_exact_topk_mass_ratio",
    "avg_candidate_mass",
    "avg_gen_mass",
    "avg_selected_non_sink_mass",
    "avg_candidate_plus_gen_mass",
    "avg_non_topk_candidate_mass",
    "avg_fixed_sink_k",
    "avg_dynamic_ref_k",
    "avg_fixed_sink_mass",
    "avg_fixed_sink_ref_mass_ratio",
    "avg_fixed_sink_candidate_mass_ratio",
    "top1_miss_rate",
    "top8_any_miss_rate",
    "top32_any_miss_rate",
]


ALIASES = {
    "avg_sink4_mass": "avg_fixed_sink_mass",
    "avg_non_sink_prompt_mass": "avg_selected_non_sink_mass",
    "avg_prompt_visible_mass": "avg_candidate_mass",
    "avg_total_visible_mass": "avg_candidate_plus_gen_mass",
    "top1_miss_rate_excluding_sink4": "top1_miss_rate",
}


def iter_sample_summaries(root: Path):
    summary_dir = root / "summary"
    if summary_dir.exists():
        yield from summary_dir.glob("*__*__samples.jsonl")
    else:
        yield from root.glob("**/*__*__samples.jsonl")


def add_weighted(acc: dict[str, Any], metrics: dict[str, Any]) -> None:
    records = int(metrics.get("records") or 0)
    if records <= 0:
        return
    acc["records"] += records
    acc["samples"] += 1
    for key in METRICS:
        value = metrics.get(key)
        if value is None:
            continue
        acc[f"sum::{key}"] += float(value) * records
        acc[f"weight::{key}"] += records


def finalize(acc: dict[str, Any]) -> dict[str, Any]:
    out = {
        "samples": int(acc.get("samples", 0)),
        "records": int(acc.get("records", 0)),
    }
    for key in METRICS:
        weight = acc.get(f"weight::{key}", 0)
        out[key] = acc[f"sum::{key}"] / weight if weight else None
    for alias, source in ALIASES.items():
        out[alias] = out.get(source)
    return out


def fmt(value: Any) -> str:
    if value is None or value == "":
        return "NA"
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return value
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def pred_file(pred_root: Path, model: str, task: str) -> Path:
    return pred_root / "pred" / model / "Full_Flash_Attn" / f"{task}.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pred-root", type=Path, default=None)
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--task", type=str, default="")
    parser.add_argument("--selectors", type=str, default="signonly,as_lut_bf16_g8")
    args = parser.parse_args()

    selectors = {part.strip() for part in args.selectors.split(",") if part.strip()}
    overall = defaultdict(lambda: defaultdict(float))
    layer_head = defaultdict(lambda: defaultdict(float))
    generation_rows = []
    metadata_rows = []

    for path in iter_sample_summaries(args.root):
        for sample in read_jsonl(path):
            task = str(sample.get("task", sample.get("dataset", "")))
            sample_id = int(sample.get("sample_id", 0))
            model_name = str(sample.get("model_name", ""))
            prompt_len = int(sample.get("prompt_len", sample.get("prompt_tokens", 0)))
            max_new_tokens = int(sample.get("max_new_tokens", 0))
            metadata_rows.append(
                {
                    "task": task,
                    "sample_id": sample_id,
                    "model": model_name,
                    "prompt_len": prompt_len,
                    "max_new_tokens": max_new_tokens,
                    "summary_file": str(path),
                }
            )

            for selector, mults in sample.get("overall", {}).items():
                if selector not in selectors:
                    continue
                for multiplier, metrics in mults.items():
                    add_weighted(overall[(task, sample_id, selector, multiplier)], metrics)

            for layer, heads in sample.get("by_layer_head", {}).items():
                for head, selector_map in heads.items():
                    for selector, mults in selector_map.items():
                        if selector not in selectors:
                            continue
                        for multiplier, metrics in mults.items():
                            add_weighted(
                                layer_head[
                                    (
                                        task,
                                        sample_id,
                                        int(layer),
                                        int(head),
                                        selector,
                                        multiplier,
                                    )
                                ],
                                metrics,
                            )

    overall_rows = []
    for (task, sample_id, selector, multiplier), acc in sorted(overall.items()):
        row = {
            "task": task,
            "sample_id": sample_id,
            "selector": selector,
            "multiplier": multiplier,
        }
        row.update(finalize(acc))
        overall_rows.append(row)

    layer_rows = []
    for (task, sample_id, layer, head, selector, multiplier), acc in sorted(layer_head.items()):
        row = {
            "task": task,
            "sample_id": sample_id,
            "layer": layer,
            "head": head,
            "selector": selector,
            "multiplier": multiplier,
        }
        row.update(finalize(acc))
        layer_rows.append(row)

    decode_by_key = {}
    for row in layer_rows:
        key = (row["task"], row["sample_id"], row["selector"], row["multiplier"])
        decode_by_key[key] = max(int(row["records"]), int(decode_by_key.get(key, 0)))

    pred_rows_by_task = {}
    if args.pred_root is not None and args.model and args.task:
        pred_rows_by_task[args.task] = read_jsonl(pred_file(args.pred_root, args.model, args.task))

    for row in overall_rows:
        key = (row["task"], row["sample_id"], row["selector"], row["multiplier"])
        decode_steps = int(decode_by_key.get(key, 0))
        pred_rows = pred_rows_by_task.get(row["task"], [])
        pred = ""
        if 0 <= int(row["sample_id"]) < len(pred_rows):
            pred = str(pred_rows[int(row["sample_id"])].get("pred", ""))
        generation_rows.append(
            {
                "task": row["task"],
                "sample_id": row["sample_id"],
                "selector": row["selector"],
                "multiplier": row["multiplier"],
                "decode_steps_recorded": decode_steps,
                "generated_tokens_estimate": decode_steps + 1 if decode_steps > 0 else 0,
                "prediction_char_len": len(pred),
                "prediction_preview": pred[:160].replace("\n", "\\n"),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metric_fields = [
        "samples",
        "records",
        "avg_ref_k",
        "avg_candidate_k",
        "avg_fixed_sink_k",
        "avg_dynamic_ref_k",
        "avg_sink4_mass",
        "avg_non_sink_prompt_mass",
        "avg_gen_mass",
        "avg_prompt_visible_mass",
        "avg_total_visible_mass",
        "avg_recall",
        "recovered_exact_topk_mass_ratio",
        "missed_exact_topk_mass_ratio",
        "top1_miss_rate_excluding_sink4",
        "top8_any_miss_rate",
        "top32_any_miss_rate",
    ]
    overall_csv = args.output_dir / "full_selector_probe_overall.csv"
    layer_csv = args.output_dir / "full_selector_probe_layer_head_mass.csv"
    generation_csv = args.output_dir / "full_selector_probe_generation.csv"
    metadata_csv = args.output_dir / "full_selector_probe_metadata.csv"
    pivot_csv = args.output_dir / "full_selector_probe_layer_head_total_mass_pivot.csv"

    write_csv(
        overall_csv,
        overall_rows,
        ["task", "sample_id", "selector", "multiplier", *metric_fields],
    )
    write_csv(
        layer_csv,
        layer_rows,
        ["task", "sample_id", "layer", "head", "selector", "multiplier", *metric_fields],
    )
    write_csv(
        generation_csv,
        generation_rows,
        [
            "task",
            "sample_id",
            "selector",
            "multiplier",
            "decode_steps_recorded",
            "generated_tokens_estimate",
            "prediction_char_len",
            "prediction_preview",
        ],
    )
    write_csv(
        metadata_csv,
        metadata_rows,
        ["task", "sample_id", "model", "prompt_len", "max_new_tokens", "summary_file"],
    )

    pivot_map: dict[tuple[str, int, str, str, int], dict[int, Any]] = defaultdict(dict)
    heads = set()
    for row in layer_rows:
        key = (
            row["task"],
            int(row["sample_id"]),
            row["selector"],
            row["multiplier"],
            int(row["layer"]),
        )
        head = int(row["head"])
        heads.add(head)
        pivot_map[key][head] = row.get("avg_total_visible_mass")
    head_cols = [f"head_{head:02d}" for head in sorted(heads)]
    pivot_rows = []
    for (task, sample_id, selector, multiplier, layer), values in sorted(pivot_map.items()):
        row = {
            "task": task,
            "sample_id": sample_id,
            "selector": selector,
            "multiplier": multiplier,
            "layer": layer,
        }
        for head in sorted(heads):
            row[f"head_{head:02d}"] = values.get(head, "")
        pivot_rows.append(row)
    write_csv(pivot_csv, pivot_rows, ["task", "sample_id", "selector", "multiplier", "layer", *head_cols])

    md_path = args.output_dir / "full_selector_probe_summary.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# Full Selector Probe Summary\n\n")
        f.write(
            "Full_Flash_Attn produced the generation. The selector probe only reads the "
            "Full query/key/full-score tensors and does not change attention output.\n\n"
        )
        f.write("## Overall\n\n")
        f.write(
            "| selector | records | ref_k | cand_k | sink4_mass | non_sink_prompt_mass | gen_mass | total_mass | recall | top1_miss_ex_sink |\n"
        )
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in overall_rows:
            f.write(
                "| {selector} | {records} | {ref_k} | {cand_k} | {sink} | {non_sink} | {gen} | {total} | {recall} | {top1} |\n".format(
                    selector=row["selector"],
                    records=row["records"],
                    ref_k=fmt(row.get("avg_ref_k")),
                    cand_k=fmt(row.get("avg_candidate_k")),
                    sink=fmt(row.get("avg_sink4_mass")),
                    non_sink=fmt(row.get("avg_non_sink_prompt_mass")),
                    gen=fmt(row.get("avg_gen_mass")),
                    total=fmt(row.get("avg_total_visible_mass")),
                    recall=fmt(row.get("avg_recall")),
                    top1=fmt(row.get("top1_miss_rate_excluding_sink4")),
                )
            )
        f.write("\n## Files\n\n")
        f.write(f"- Overall CSV: `{overall_csv.name}`\n")
        f.write(f"- Per-layer/head CSV: `{layer_csv.name}`\n")
        f.write(f"- Total-mass pivot: `{pivot_csv.name}`\n")
        f.write(f"- Generation metadata: `{generation_csv.name}`\n")
        f.write(
            "\n`top1_miss_ex_sink` is measured on the non-sink prompt region; "
            "generated tokens are forced visible and reported separately as gen mass.\n"
        )

    print(f"wrote {overall_csv}")
    print(f"wrote {layer_csv}")
    print(f"wrote {pivot_csv}")
    print(f"wrote {generation_csv}")
    print(f"wrote {metadata_csv}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
