from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


ACCURACY_METRICS = [
    "avg_ref_k",
    "avg_candidate_k",
    "avg_precision",
    "avg_recall",
    "micro_precision",
    "micro_recall",
    "recovered_exact_topk_mass_ratio",
    "missed_exact_topk_mass_ratio",
    "avg_candidate_mass",
    "avg_selected_non_sink_mass",
    "avg_gen_mass",
    "avg_candidate_plus_gen_mass",
    "avg_non_topk_candidate_mass",
    "top1_miss_rate",
    "top8_any_miss_rate",
    "top32_any_miss_rate",
    "avg_fixed_sink_k",
    "avg_dynamic_ref_k",
    "avg_fixed_sink_mass",
    "avg_fixed_sink_ref_mass_ratio",
    "avg_fixed_sink_candidate_mass_ratio",
]

CONSISTENCY_METRICS = [
    "avg_topk_overlap",
    "topk_exact_match_rate",
    "avg_score_max_abs_error",
]

TIMING_METRICS = [
    "avg_us",
    "avg_candidate_tokens",
    "avg_query_heads",
    "us_per_token_head",
]


def iter_sample_summaries(root: Path):
    summary_dir = root / "summary"
    if summary_dir.exists():
        yield from summary_dir.glob("*__*__samples.jsonl")
    else:
        yield from root.glob("**/*__*__samples.jsonl")


def add_weighted(acc: dict[str, Any], metrics: dict[str, Any], metric_names: list[str]) -> None:
    records = int(metrics.get("records") or 0)
    if records <= 0:
        return
    acc["records"] += records
    acc["samples"] += 1
    for key in metric_names:
        value = metrics.get(key)
        if value is None:
            continue
        acc[f"sum::{key}"] += float(value) * records
        acc[f"weight::{key}"] += records
    if "max_score_abs_error" in metrics and metrics["max_score_abs_error"] is not None:
        acc["max_score_abs_error"] = max(
            acc.get("max_score_abs_error", 0.0),
            float(metrics["max_score_abs_error"]),
        )
    if "sum_us" in metrics:
        acc["sum_us"] += float(metrics.get("sum_us") or 0.0)


def finalize(acc: dict[str, Any], metric_names: list[str]) -> dict[str, Any]:
    out = {
        "samples": int(acc["samples"]),
        "records": int(acc["records"]),
    }
    if "sum_us" in acc:
        out["sum_us"] = acc["sum_us"]
    for key in metric_names:
        weight = acc.get(f"weight::{key}", 0)
        out[key] = acc[f"sum::{key}"] / weight if weight else None
    if "max_score_abs_error" in acc:
        out["max_score_abs_error"] = acc["max_score_abs_error"]
    return out


def fmt(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def selector_kind(selector: str) -> str:
    if selector.startswith("as_lut_") and selector.endswith("_shared"):
        return "as_lut_shared"
    if selector.startswith("direct_ternary_lut_"):
        return "direct_ternary_lut"
    if selector.startswith("as_lut_"):
        return "as_lut"
    if selector.startswith("signexp_"):
        return "dense_signexp"
    if selector == "retro_no_est_visible":
        return "retro_no_est_visible"
    return selector


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    accuracy = defaultdict(lambda: defaultdict(float))
    by_task = defaultdict(lambda: defaultdict(float))
    consistency = defaultdict(lambda: defaultdict(float))
    timing = defaultdict(lambda: defaultdict(float))
    layer_head = defaultdict(lambda: defaultdict(float))
    overhead: dict[str, dict[str, Any]] = {}

    for path in iter_sample_summaries(args.root):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                sample = json.loads(line)
                task = str(sample["task"])
                for selector, mults in sample.get("overall", {}).items():
                    if (
                        selector == "signonly"
                        or selector == "retro_no_est_visible"
                        or selector.startswith("signexp_")
                        or selector.startswith("direct_ternary_lut_")
                        or selector.startswith("as_lut_")
                    ):
                        for multiplier, metrics in mults.items():
                            add_weighted(
                                accuracy[(selector, multiplier)],
                                metrics,
                                ACCURACY_METRICS,
                            )
                            add_weighted(
                                by_task[(task, selector, multiplier)],
                                metrics,
                                ACCURACY_METRICS,
                            )
                for selector, mults in sample.get("consistency_vs_dense_b2", {}).items():
                    for multiplier, metrics in mults.items():
                        add_weighted(
                            consistency[(selector, multiplier)],
                            metrics,
                            CONSISTENCY_METRICS,
                        )
                for name, metrics in sample.get("timing", {}).items():
                    add_weighted(timing[name], metrics, TIMING_METRICS)
                for layer, heads in sample.get("by_layer_head", {}).items():
                    for head, selectors in heads.items():
                        for selector, mults in selectors.items():
                            if (
                                selector == "signonly"
                                or selector == "retro_no_est_visible"
                                or selector.startswith("signexp_")
                                or selector.startswith("direct_ternary_lut_")
                                or selector.startswith("as_lut_")
                            ):
                                for multiplier, metrics in mults.items():
                                    add_weighted(
                                        layer_head[(task, int(layer), int(head), selector, multiplier)],
                                        metrics,
                                        ACCURACY_METRICS,
                                    )
                for name, values in sample.get("overhead", {}).items():
                    overhead.setdefault(name, dict(values))

    args.output_dir.mkdir(parents=True, exist_ok=True)

    accuracy_csv = args.output_dir / "selector_lut_accuracy.csv"
    accuracy_header = ["selector", "kind", "multiplier", "samples", "records"] + ACCURACY_METRICS
    with accuracy_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=accuracy_header)
        writer.writeheader()
        for (selector, multiplier), acc in sorted(accuracy.items()):
            row = {
                "selector": selector,
                "kind": selector_kind(selector),
                "multiplier": multiplier,
            }
            row.update(finalize(acc, ACCURACY_METRICS))
            writer.writerow(row)

    by_task_csv = args.output_dir / "selector_lut_accuracy_by_task.csv"
    with by_task_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task"] + accuracy_header)
        writer.writeheader()
        for (task, selector, multiplier), acc in sorted(by_task.items()):
            row = {
                "task": task,
                "selector": selector,
                "kind": selector_kind(selector),
                "multiplier": multiplier,
            }
            row.update(finalize(acc, ACCURACY_METRICS))
            writer.writerow(row)

    consistency_csv = args.output_dir / "selector_lut_consistency.csv"
    consistency_header = [
        "selector",
        "kind",
        "multiplier",
        "samples",
        "records",
        *CONSISTENCY_METRICS,
        "max_score_abs_error",
    ]
    with consistency_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=consistency_header)
        writer.writeheader()
        for (selector, multiplier), acc in sorted(consistency.items()):
            row = {
                "selector": selector,
                "kind": selector_kind(selector),
                "multiplier": multiplier,
            }
            row.update(finalize(acc, CONSISTENCY_METRICS))
            writer.writerow(row)

    timing_csv = args.output_dir / "selector_lut_timing.csv"
    timing_header = ["name", "samples", "records", "sum_us", *TIMING_METRICS]
    with timing_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=timing_header)
        writer.writeheader()
        for name, acc in sorted(timing.items()):
            row = {"name": name}
            row.update(finalize(acc, TIMING_METRICS))
            writer.writerow(row)

    layer_head_csv = args.output_dir / "selector_lut_layer_head_mass.csv"
    layer_head_header = [
        "task",
        "layer",
        "head",
        "selector",
        "kind",
        "multiplier",
        "samples",
        "records",
        "avg_ref_k",
        "avg_candidate_k",
        "avg_candidate_mass",
        "avg_selected_non_sink_mass",
        "avg_gen_mass",
        "avg_candidate_plus_gen_mass",
        "recovered_exact_topk_mass_ratio",
        "avg_fixed_sink_mass",
        "avg_fixed_sink_ref_mass_ratio",
        "top1_miss_rate",
    ]
    with layer_head_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=layer_head_header)
        writer.writeheader()
        for (task, layer, head, selector, multiplier), acc in sorted(layer_head.items()):
            summary = finalize(acc, ACCURACY_METRICS)
            row = {
                "task": task,
                "layer": layer,
                "head": head,
                "selector": selector,
                "kind": selector_kind(selector),
                "multiplier": multiplier,
            }
            for key in layer_head_header:
                if key in summary:
                    row[key] = summary[key]
            writer.writerow(row)

    overhead_csv = args.output_dir / "selector_lut_overhead.csv"
    overhead_header = [
        "selector",
        "method",
        "group_size",
        "head_dim",
        "num_groups",
        "lut_entries_per_query_head",
        "lut_bytes_per_query_head",
        "lookups_per_token",
        "sketch_bits_per_dim",
        "sketch_bytes_per_token_head",
        "note",
    ]
    with overhead_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=overhead_header)
        writer.writeheader()
        for selector, values in sorted(overhead.items()):
            row = {"selector": selector}
            row.update(values)
            writer.writerow(row)

    md_path = args.output_dir / "selector_lut_summary.md"
    with accuracy_csv.open("r", encoding="utf-8") as f:
        accuracy_rows = list(csv.DictReader(f))
    with consistency_csv.open("r", encoding="utf-8") as f:
        consistency_rows = list(csv.DictReader(f))
    with timing_csv.open("r", encoding="utf-8") as f:
        timing_rows = list(csv.DictReader(f))
    with layer_head_csv.open("r", encoding="utf-8") as f:
        layer_head_rows = list(csv.DictReader(f))
    with overhead_csv.open("r", encoding="utf-8") as f:
        overhead_rows = list(csv.DictReader(f))

    pivot_csv = args.output_dir / "selector_lut_layer_head_mass_pivot.csv"
    pivot_map: dict[tuple[str, str, str, int], dict[int, str]] = defaultdict(dict)
    all_heads: set[int] = set()
    for row in layer_head_rows:
        key = (
            row["task"],
            row["selector"],
            row["multiplier"],
            int(row["layer"]),
        )
        head = int(row["head"])
        all_heads.add(head)
        pivot_map[key][head] = row["avg_candidate_mass"]
    head_cols = [f"head_{head:02d}" for head in sorted(all_heads)]
    with pivot_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["task", "selector", "kind", "multiplier", "layer"] + head_cols,
        )
        writer.writeheader()
        for (task, selector, multiplier, layer), values in sorted(pivot_map.items()):
            row = {
                "task": task,
                "selector": selector,
                "kind": selector_kind(selector),
                "multiplier": multiplier,
                "layer": layer,
            }
            for head in sorted(all_heads):
                row[f"head_{head:02d}"] = values.get(head, "")
            writer.writerow(row)

    with md_path.open("w", encoding="utf-8") as f:
        f.write("# Selector LUT Compare Summary\n\n")
        f.write(
            "Analysis-only comparison on native RetroInfer trajectories. "
            "The LUT selectors do not change generation outputs.\n\n"
        )
        f.write("## Accuracy\n\n")
        f.write(
            "| selector | multiplier | records | ref_k | cand_k | sink_mass | selected_non_sink_mass | gen_mass | total_mass | prompt_visible_mass | recall | recovered_mass | missed_mass | top1_miss |\n"
        )
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in accuracy_rows:
            f.write(
                "| {selector} | {multiplier} | {records} | {ref_k} | {cand_k} | {sink_mass} | {non_sink_mass} | {gen_mass} | {total_mass} | {visible_mass} | {recall} | {recovered} | {missed} | {top1} |\n".format(
                    selector=row["selector"],
                    multiplier=row["multiplier"],
                    records=row["records"],
                    ref_k=fmt(float(row["avg_ref_k"]) if row.get("avg_ref_k") else None),
                    cand_k=fmt(float(row["avg_candidate_k"]) if row.get("avg_candidate_k") else None),
                    visible_mass=fmt(
                        float(row["avg_candidate_mass"])
                        if row.get("avg_candidate_mass")
                        else None
                    ),
                    non_sink_mass=fmt(
                        float(row["avg_selected_non_sink_mass"])
                        if row.get("avg_selected_non_sink_mass")
                        else None
                    ),
                    gen_mass=fmt(
                        float(row["avg_gen_mass"])
                        if row.get("avg_gen_mass")
                        else None
                    ),
                    total_mass=fmt(
                        float(row["avg_candidate_plus_gen_mass"])
                        if row.get("avg_candidate_plus_gen_mass")
                        else None
                    ),
                    recall=fmt(float(row["avg_recall"]) if row["avg_recall"] else None),
                    recovered=fmt(
                        float(row["recovered_exact_topk_mass_ratio"])
                        if row["recovered_exact_topk_mass_ratio"]
                        else None
                    ),
                    missed=fmt(
                        float(row["missed_exact_topk_mass_ratio"])
                        if row["missed_exact_topk_mass_ratio"]
                        else None
                    ),
                    sink_mass=fmt(
                        float(row["avg_fixed_sink_mass"])
                        if row.get("avg_fixed_sink_mass")
                        else None
                    ),
                    top1=fmt(float(row["top1_miss_rate"]) if row["top1_miss_rate"] else None),
                )
            )
        f.write("\n## Consistency vs Dense SignExp-b2\n\n")
        f.write(
            "| selector | multiplier | records | topk_overlap | exact_match | avg_score_err | max_score_err |\n"
        )
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for row in consistency_rows:
            f.write(
                "| {selector} | {multiplier} | {records} | {overlap} | {match} | {avg_err} | {max_err} |\n".format(
                    selector=row["selector"],
                    multiplier=row["multiplier"],
                    records=row["records"],
                    overlap=fmt(float(row["avg_topk_overlap"]) if row["avg_topk_overlap"] else None),
                    match=fmt(float(row["topk_exact_match_rate"]) if row["topk_exact_match_rate"] else None),
                    avg_err=fmt(float(row["avg_score_max_abs_error"]) if row["avg_score_max_abs_error"] else None),
                    max_err=fmt(float(row["max_score_abs_error"]) if row["max_score_abs_error"] else None),
                )
            )
        f.write("\n## Timing\n\n")
        f.write("| name | timed_records | avg_us | us_per_token_head |\n")
        f.write("|---|---:|---:|---:|\n")
        for row in timing_rows:
            f.write(
                "| {name} | {records} | {avg_us} | {us_per_token_head} |\n".format(
                    name=row["name"],
                    records=row["records"],
                    avg_us=fmt(float(row["avg_us"]) if row["avg_us"] else None),
                    us_per_token_head=fmt(
                        float(row["us_per_token_head"]) if row["us_per_token_head"] else None
                    ),
                )
            )
        f.write("\n## Layer-Head Mass\n\n")
        f.write(
            f"Full layer-head table: `{layer_head_csv.name}` "
            f"({len(layer_head_rows)} rows). Values are averaged over all recorded decode steps.\n\n"
        )
        f.write(
            f"Pivoted layer x head matrix: `{pivot_csv.name}`. "
            "Each row is one selector/multiplier/layer; columns are heads.\n\n"
        )
        f.write("\n## Overhead\n\n")
        f.write(
            "| selector | group | LUT bytes/query head | lookups/token | sketch bytes/token head |\n"
        )
        f.write("|---|---:|---:|---:|---:|\n")
        for row in overhead_rows:
            f.write(
                "| {selector} | {group} | {lut_bytes} | {lookups} | {sketch_bytes} |\n".format(
                    selector=row["selector"],
                    group=row["group_size"],
                    lut_bytes=row["lut_bytes_per_query_head"],
                    lookups=row["lookups_per_token"],
                    sketch_bytes=row["sketch_bytes_per_token_head"],
                )
            )

    print(f"wrote {accuracy_csv}")
    print(f"wrote {by_task_csv}")
    print(f"wrote {consistency_csv}")
    print(f"wrote {timing_csv}")
    print(f"wrote {layer_head_csv}")
    print(f"wrote {pivot_csv}")
    print(f"wrote {overhead_csv}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
