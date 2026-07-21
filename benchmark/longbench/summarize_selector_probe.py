from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


METRICS = [
    "avg_precision",
    "avg_recall",
    "micro_precision",
    "micro_recall",
    "recovered_exact_topk_mass_ratio",
    "missed_exact_topk_mass_ratio",
    "avg_candidate_mass",
    "avg_non_topk_candidate_mass",
    "top1_miss_rate",
    "top8_any_miss_rate",
    "top32_any_miss_rate",
]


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
        "samples": int(acc["samples"]),
        "records": int(acc["records"]),
    }
    for key in METRICS:
        weight = acc.get(f"weight::{key}", 0)
        out[key] = acc[f"sum::{key}"] / weight if weight else None
    return out


def fmt(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    grouped = defaultdict(lambda: defaultdict(float))
    by_task = defaultdict(lambda: defaultdict(float))

    for path in iter_sample_summaries(args.root):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                sample = json.loads(line)
                task = str(sample["task"])
                for selector, mults in sample.get("overall", {}).items():
                    for multiplier, metrics in mults.items():
                        key = (selector, multiplier)
                        task_key = (task, selector, multiplier)
                        add_weighted(grouped[key], metrics)
                        add_weighted(by_task[task_key], metrics)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    overall_csv = args.output_dir / "selector_probe_overall.csv"
    task_csv = args.output_dir / "selector_probe_by_task.csv"
    header = ["selector", "multiplier", "samples", "records"] + METRICS
    with overall_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for (selector, multiplier), acc in sorted(grouped.items()):
            row = {"selector": selector, "multiplier": multiplier}
            row.update(finalize(acc))
            writer.writerow(row)

    task_header = ["task"] + header
    with task_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=task_header)
        writer.writeheader()
        for (task, selector, multiplier), acc in sorted(by_task.items()):
            row = {"task": task, "selector": selector, "multiplier": multiplier}
            row.update(finalize(acc))
            writer.writerow(row)

    md_path = args.output_dir / "selector_probe_summary.md"
    with overall_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# Selector Probe Summary\n\n")
        f.write(
            "This is an analysis-only probe on native RetroInfer trajectories. "
            "Exact QK top-k is the reference important-key set; selector rows show "
            "how much of that set each coarse selector recovers.\n\n"
        )
        f.write(
            "| selector | multiplier | records | precision | recall | recovered_mass | missed_mass | top1_miss |\n"
        )
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in rows:
            f.write(
                "| {selector} | {multiplier} | {records} | {precision} | {recall} | {recovered} | {missed} | {top1} |\n".format(
                    selector=row["selector"],
                    multiplier=row["multiplier"],
                    records=row["records"],
                    precision=fmt(float(row["avg_precision"]) if row["avg_precision"] else None),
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
                    top1=fmt(float(row["top1_miss_rate"]) if row["top1_miss_rate"] else None),
                )
            )

    print(f"wrote {overall_csv}")
    print(f"wrote {task_csv}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
