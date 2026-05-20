#!/usr/bin/env python3
"""Aggregate the 2026-05-11 Reasoning/RULER 13-row experiment outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


METHODS = [
    ("Full", "Full"),
    ("Retro_est_", "Retro(est)"),
    ("Retro_no-est_", "Retro(no-est)"),
    ("Native_SignExpGlobalNoStaticOptimized", "Native SignExpGlobalNoStaticOptimized"),
    ("Native_SignExpGlobalSteadyOptimized", "Native SignExpGlobalSteadyOptimized"),
    ("Native_SignExpGlobalSink4CompOptimized", "Native SignExpGlobalSink4CompOptimized"),
    ("Quest_optimized", "Quest optimized"),
    ("ExactTopK_optimized", "ExactTopK optimized"),
    ("Native_PerHead_SignExp_Sink4Comp", "Native PerHead SignExp Sink4Comp"),
    ("Native_Shared_ExactTopK_Sink4Comp", "Native Shared ExactTopK Sink4Comp"),
    (
        "Native_SignExpGlobalSteady64ExtraToRetrievalOptimized",
        "Native SignExpGlobalSteady64ExtraToRetrievalOptimized",
    ),
    (
        "Native_SignExpGlobalSink4CompExtraToRetrievalOptimized",
        "Native SignExpGlobalSink4CompExtraToRetrievalOptimized",
    ),
    (
        "Native_PerHead_SignExp_Sink4CompExtraToRetrievalOptimized",
        "Native PerHead SignExp Sink4CompExtraToRetrievalOptimized",
    ),
]

REASONING_DATASETS = ["aime24", "gpqa"]
RULER_CONTEXTS = ["32768", "65536", "131072"]
RULER_TASKS = [
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
]


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def latest_file(paths: list[Path]) -> Path | None:
    if not paths:
        return None
    return max(paths, key=lambda p: p.stat().st_mtime)


def read_reasoning_metrics(root: Path) -> list[dict]:
    rows = []
    for slug, label in METHODS:
        for dataset in REASONING_DATASETS:
            pattern = root / "reasoning" / slug / dataset
            metrics_path = latest_file(list(pattern.glob("*_metrics.json"))) if pattern.exists() else None
            row = {
                "method_slug": slug,
                "method": label,
                "dataset": dataset,
                "status": "done" if metrics_path else "missing",
                "num_samples": "",
                "num_scores": "",
                "timeout_samples": "",
                "empty_samples": "",
                "avg_acc": "",
                "pass_at_1": "",
                "path": str(metrics_path) if metrics_path else "",
            }
            if metrics_path:
                data = json.loads(metrics_path.read_text(encoding="utf-8"))
                row.update(
                    {
                        "num_samples": data.get("num_samples", ""),
                        "num_scores": data.get("num_scores", ""),
                        "timeout_samples": data.get("timeout_samples", ""),
                        "empty_samples": data.get("empty_samples", ""),
                        "avg_acc": data.get("avg_acc", ""),
                        "pass_at_1": data.get("pass@1", ""),
                    }
                )
            rows.append(row)
    return rows


def parse_ruler_summary(path: Path) -> tuple[str, str]:
    score = ""
    nulls = ""
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row:
                continue
            key = row[0].strip().lower()
            if key == "score" and len(row) > 1:
                score = row[1].strip()
            elif key == "nulls" and len(row) > 1:
                nulls = row[1].strip()
    return score, nulls


def read_ruler_scores(root: Path, contexts: list[str], tasks: list[str]) -> list[dict]:
    rows = []
    base = root / "ruler" / "models" / "Llama-3.1-8B-Instruct" / "synthetic"
    for slug, label in METHODS:
        for context in contexts:
            for task in tasks:
                path = base / context / slug / "pred" / task / f"summary-{task}.csv"
                row = {
                    "method_slug": slug,
                    "method": label,
                    "context": context,
                    "task": task,
                    "status": "done" if path.exists() else "missing",
                    "score": "",
                    "nulls": "",
                    "path": str(path) if path.exists() else "",
                }
                if path.exists():
                    row["score"], row["nulls"] = parse_ruler_summary(path)
                rows.append(row)
    return rows


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def build_reasoning_pivot(rows: list[dict]) -> list[dict]:
    out = []
    by_method = {slug: {"method_slug": slug, "method": label} for slug, label in METHODS}
    for row in rows:
        dst = by_method[row["method_slug"]]
        dataset = row["dataset"]
        dst[f"{dataset}_status"] = row["status"]
        dst[f"{dataset}_avg_acc"] = row["avg_acc"]
        dst[f"{dataset}_pass_at_1"] = row["pass_at_1"]
        dst[f"{dataset}_num_samples"] = row["num_samples"]
    for slug, _ in METHODS:
        item = by_method[slug]
        vals = []
        for dataset in REASONING_DATASETS:
            try:
                vals.append(float(item.get(f"{dataset}_pass_at_1", "")))
            except (TypeError, ValueError):
                pass
        item["avg_pass_at_1"] = "" if mean(vals) is None else f"{mean(vals):.6g}"
        out.append(item)
    return out


def build_ruler_context_pivot(rows: list[dict], contexts: list[str], tasks: list[str]) -> list[dict]:
    out = []
    for slug, label in METHODS:
        for context in contexts:
            item = {"method_slug": slug, "method": label, "context": context}
            vals = []
            for task in tasks:
                match = next(
                    (
                        row
                        for row in rows
                        if row["method_slug"] == slug and row["context"] == context and row["task"] == task
                    ),
                    None,
                )
                score = match["score"] if match else ""
                item[task] = score
                try:
                    vals.append(float(score))
                except (TypeError, ValueError):
                    pass
            item["avg"] = "" if mean(vals) is None else f"{mean(vals):.6g}"
            item["done_tasks"] = str(len(vals))
            out.append(item)
    return out


def markdown_table(rows: list[dict], columns: list[str]) -> str:
    lines = []
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(col, "")) for col in columns) + " |")
    return "\n".join(lines)


def write_summary(
    root: Path,
    out_dir: Path,
    reasoning_rows: list[dict],
    ruler_rows: list[dict],
    contexts: list[str],
    tasks: list[str],
) -> None:
    reasoning_done = sum(1 for r in reasoning_rows if r["status"] == "done")
    ruler_done = sum(1 for r in ruler_rows if r["status"] == "done")
    reasoning_total = len(METHODS) * len(REASONING_DATASETS)
    ruler_total = len(METHODS) * len(contexts) * len(tasks)
    reasoning_pivot = build_reasoning_pivot(reasoning_rows)
    ruler_pivot = build_ruler_context_pivot(ruler_rows, contexts, tasks)

    lines = [
        "# Reasoning/RULER 13 行实验聚合状态",
        "",
        f"root: `{root}`",
        "",
        "| 项目 | 完成数 | 总数 |",
        "|---|---:|---:|",
        f"| Reasoning metrics | {reasoning_done} | {reasoning_total} |",
        f"| RULER summaries | {ruler_done} | {ruler_total} |",
        "",
        "## Reasoning Pivot",
        "",
        markdown_table(
            reasoning_pivot,
            [
                "method",
                "aime24_status",
                "aime24_pass_at_1",
                "gpqa_status",
                "gpqa_pass_at_1",
                "avg_pass_at_1",
            ],
        ),
        "",
        "## RULER Context Pivot",
        "",
        markdown_table(ruler_pivot, ["method", "context", "done_tasks", "avg"]),
        "",
    ]
    (out_dir / "progress_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/tmp/reasoning_ruler_13alg_retrodefault_20260511/main_fasttopk"),
    )
    parser.add_argument("--out_dir", type=Path, default=None)
    parser.add_argument("--contexts", default=",".join(RULER_CONTEXTS))
    parser.add_argument("--tasks", default=",".join(RULER_TASKS))
    parser.add_argument("--require_complete", action="store_true")
    args = parser.parse_args()
    root = args.root
    out_dir = args.out_dir or (root / "tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    contexts = [x.strip() for x in args.contexts.split(",") if x.strip()]
    tasks = [x.strip() for x in args.tasks.split(",") if x.strip()]

    reasoning_rows = read_reasoning_metrics(root)
    ruler_rows = read_ruler_scores(root, contexts, tasks)
    reasoning_pivot = build_reasoning_pivot(reasoning_rows)
    ruler_pivot = build_ruler_context_pivot(ruler_rows, contexts, tasks)

    write_csv(
        out_dir / "reasoning_scores.csv",
        reasoning_rows,
        [
            "method_slug",
            "method",
            "dataset",
            "status",
            "num_samples",
            "num_scores",
            "timeout_samples",
            "empty_samples",
            "avg_acc",
            "pass_at_1",
            "path",
        ],
    )
    write_csv(
        out_dir / "reasoning_pivot.csv",
        reasoning_pivot,
        [
            "method_slug",
            "method",
            "aime24_status",
            "aime24_avg_acc",
            "aime24_pass_at_1",
            "aime24_num_samples",
            "gpqa_status",
            "gpqa_avg_acc",
            "gpqa_pass_at_1",
            "gpqa_num_samples",
            "avg_pass_at_1",
        ],
    )
    write_csv(
        out_dir / "ruler_scores.csv",
        ruler_rows,
        ["method_slug", "method", "context", "task", "status", "score", "nulls", "path"],
    )
    write_csv(
        out_dir / "ruler_context_pivot.csv",
        ruler_pivot,
        ["method_slug", "method", "context", *tasks, "avg", "done_tasks"],
    )
    write_summary(root, out_dir, reasoning_rows, ruler_rows, contexts, tasks)
    print(out_dir / "progress_summary.md")
    if args.require_complete:
        missing_reasoning = [row for row in reasoning_rows if row["status"] != "done"]
        missing_ruler = [row for row in ruler_rows if row["status"] != "done"]
        if missing_reasoning or missing_ruler:
            print(
                f"incomplete: missing_reasoning={len(missing_reasoning)} "
                f"missing_ruler={len(missing_ruler)}"
            )
            raise SystemExit(1)


if __name__ == "__main__":
    main()
