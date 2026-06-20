#!/usr/bin/env python3
import argparse
import csv
import html
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path


RUN_ID = "phase3g_eos_standard_remaining14_3model_4alg_gpu6_20260620"
DATASETS = [
    "narrativeqa",
    "multifieldqa_en",
    "2wikimqa",
    "musique",
    "gov_report",
    "qmsum",
    "multi_news",
    "trec",
    "triviaqa",
    "samsum",
    "passage_count",
    "passage_retrieval_en",
    "lcc",
    "repobench-p",
]
EXCLUDED_DATASETS = ["qasper", "hotpotqa"]
LOCAL_DATA_ROOT = Path("/workspace/datasets/longbench/data")

MODELS = [
    ("llama-3.1-8b", "Llama-3.1-8B-Instruct"),
    ("llama-3-8b-1048k", "Llama-3-8B-1048K"),
    ("qwen2.5-7b", "Qwen2.5-7B-Instruct"),
]
METHODS = [
    ("full_attention", "Full", "Full_Flash_Attn"),
    ("signexp_shared", "SignExp shared", "SignExpGlobalSink4CompOptimized"),
    ("quest", "Quest", "QuestNativeLikeLastPage"),
    ("retro_est", "Retro est", "RetroInfer"),
]
DATASET_FAMILY = {
    "narrativeqa": "Single-doc QA",
    "multifieldqa_en": "Single-doc QA",
    "2wikimqa": "Multi-doc QA",
    "musique": "Multi-doc QA",
    "gov_report": "Summarization",
    "qmsum": "Summarization",
    "multi_news": "Summarization",
    "trec": "Few-shot",
    "triviaqa": "Few-shot",
    "samsum": "Few-shot",
    "passage_count": "Synthetic",
    "passage_retrieval_en": "Synthetic",
    "lcc": "Code",
    "repobench-p": "Code",
}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def local_count(dataset: str) -> int:
    path = LOCAL_DATA_ROOT / f"{dataset}.jsonl"
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def mean_or_blank(values: list[float]):
    return round(statistics.mean(values), 4) if values else ""


def median_or_blank(values: list[float]):
    return round(statistics.median(values), 4) if values else ""


def json_cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def marker_hit(row: dict) -> bool:
    markers = row.get("text_stop_markers") or {}
    return any(int(markers.get(marker, 0) or 0) > 0 for marker in ["user:", "assistant:", "USER:", "ASSISTANT:"])


def pred_file(result_root: Path, model_slug: str, attn_type: str, dataset: str) -> Path:
    return result_root / "pred" / model_slug / attn_type / f"{dataset}.jsonl"


def load_result_scores(result_root: Path, model_slug: str, attn_type: str) -> dict:
    path = result_root / "pred" / model_slug / attn_type / "result.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def compute_score(longbench_dir: Path, dataset: str, rows: list[dict]):
    if not rows:
        return ""
    sys.path.insert(0, str(longbench_dir))
    from eval import scorer

    predictions = [row.get("pred", "") for row in rows]
    answers = [row.get("answers") or [] for row in rows]
    all_classes = rows[-1].get("all_classes")
    try:
        return scorer(dataset, predictions, answers, all_classes)
    except Exception:
        return ""


def build_tables(run_root: Path, runner_root: Path, full_root: Path):
    longbench_dir = runner_root / "benchmark" / "longbench"
    expected = {dataset: local_count(dataset) for dataset in DATASETS}
    progress_rows = []
    score_rows = []
    eos_rows = []

    for model_slug, model_label in MODELS:
        for method_slug, method_label, attn_type in METHODS:
            result_scores = load_result_scores(full_root, model_slug, attn_type)
            for dataset in DATASETS:
                rows = read_jsonl(pred_file(full_root, model_slug, attn_type, dataset))
                token_counts = [
                    int(row.get("generated_new_tokens"))
                    for row in rows
                    if isinstance(row.get("generated_new_tokens"), int)
                ]
                stop_counter = Counter(str(row.get("generation_stop_eos_token_id")) for row in rows if row.get("generation_stop_eos_token_id") is not None)
                eos_hit_count = sum(1 for row in rows if bool(row.get("eos_observed")))
                max_stop_count = sum(1 for row in rows if row.get("generation_stop_reason") == "max_new_tokens")
                continuation_count = sum(1 for row in rows if marker_hit(row))
                expected_count = expected.get(dataset, 0)
                complete = expected_count > 0 and len(rows) == expected_count
                score = result_scores.get(dataset, "")
                if score == "" and rows:
                    score = compute_score(longbench_dir, dataset, rows)

                progress_rows.append(
                    {
                        "dataset": dataset,
                        "family": DATASET_FAMILY.get(dataset, ""),
                        "model": model_slug,
                        "algorithm": method_slug,
                        "expected_samples": expected_count,
                        "generated_samples": len(rows),
                        "complete": str(complete).lower(),
                        "missing": max(expected_count - len(rows), 0),
                        "score": score,
                        "mean_generated_new_tokens": mean_or_blank(token_counts),
                        "median_generated_new_tokens": median_or_blank(token_counts),
                        "eos_hit_count": eos_hit_count,
                        "eos_hit_rate": round(eos_hit_count / len(rows), 6) if rows else "",
                        "max_new_tokens_stop_count": max_stop_count,
                        "continuation_marker_rate": round(continuation_count / len(rows), 6) if rows else "",
                        "eos_id_hit_distribution": json_cell(dict(stop_counter)),
                    }
                )
                score_rows.append(
                    {
                        "dataset": dataset,
                        "family": DATASET_FAMILY.get(dataset, ""),
                        "model": model_label,
                        "algorithm": method_label,
                        "score": score,
                        "complete": str(complete).lower(),
                        "generated_samples": len(rows),
                        "expected_samples": expected_count,
                    }
                )
                active_ids = rows[0].get("eos_token_ids_active") if rows else []
                active_texts = rows[0].get("eos_token_texts_active") if rows else []
                eos_rows.append(
                    {
                        "dataset": dataset,
                        "model": model_slug,
                        "algorithm": method_slug,
                        "active_eos_ids": json_cell(active_ids),
                        "active_eos_texts": json_cell(active_texts),
                        "hit_distribution": json_cell(dict(stop_counter)),
                    }
                )
    return expected, progress_rows, score_rows, eos_rows


def table_html(rows: list[dict], title: str, limit: int | None = None) -> str:
    display_rows = rows[:limit] if limit else rows
    if not display_rows:
        return f"<h2>{html.escape(title)}</h2><p>暂无数据。</p>"
    fields = list(display_rows[0].keys())
    head = "".join(f"<th>{html.escape(str(field))}</th>" for field in fields)
    body = []
    for row in display_rows:
        cells = "".join(f"<td>{html.escape(str(row.get(field, '')))}</td>" for field in fields)
        body.append(f"<tr>{cells}</tr>")
    more = "" if not limit or len(rows) <= limit else f"<p>仅显示前 {limit} 行；完整表见 CSV。</p>"
    return f"<h2>{html.escape(title)}</h2>{more}<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def write_html(path: Path, progress_rows: list[dict], score_rows: list[dict]) -> None:
    style = """
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; color: #222; }
    table { border-collapse: collapse; width: 100%; margin: 12px 0 28px; font-size: 12px; }
    th, td { border: 1px solid #ccc; padding: 5px 7px; text-align: left; vertical-align: top; }
    th { background: #f3f5f7; position: sticky; top: 0; }
    """
    sorted_scores = sorted(
        [row for row in score_rows if row.get("score") != ""],
        key=lambda row: (row["dataset"], -float(row["score"])),
    )
    parts = [
        "<!doctype html><meta charset='utf-8'>",
        f"<title>{RUN_ID}</title><style>{style}</style>",
        f"<h1>{RUN_ID}</h1>",
        "<p>剩余 14 个 LongBench 数据集，排除 qasper 和 hotpotqa；GPU6 单卡顺序执行。</p>",
        table_html(progress_rows, "Progress / EOS / Length", limit=240),
        table_html(sorted_scores, "Scores", limit=240),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def write_reports(run_root: Path, expected: dict, progress_rows: list[dict], score_rows: list[dict]) -> None:
    reports = run_root / "reports_only"
    reports.mkdir(parents=True, exist_ok=True)
    total_expected = sum(row["expected_samples"] for row in progress_rows)
    total_generated = sum(row["generated_samples"] for row in progress_rows)
    complete_count = sum(1 for row in progress_rows if row["complete"] == "true")
    combo_count = len(progress_rows)
    incomplete = [row for row in progress_rows if row["complete"] != "true"]

    lines = [
        "# Phase3-G 剩余 14 数据集进度与结果",
        "",
        f"run_id：`{RUN_ID}`",
        "",
        "## 范围",
        "",
        f"- 已排除数据集：`{', '.join(EXCLUDED_DATASETS)}`",
        f"- 当前运行数据集：`{', '.join(DATASETS)}`",
        "- 配置：3 个模型 × 4 个算法 × 14 个数据集",
        "- 资源：仅 GPU6，进程内使用 `cuda:0`",
        "",
        "## 当前完成度",
        "",
        f"- 组合完成：{complete_count} / {combo_count}",
        f"- 样本完成：{total_generated} / {total_expected}",
        "",
        "## 已有分数",
        "",
        "| dataset | family | model | algorithm | score | complete | generated/expected |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for row in score_rows:
        if row.get("score") == "" and row.get("generated_samples", 0) == 0:
            continue
        lines.append(
            f"| {row['dataset']} | {row['family']} | {row['model']} | {row['algorithm']} | {row['score']} | {row['complete']} | {row['generated_samples']}/{row['expected_samples']} |"
        )
    if all(row.get("score") == "" and row.get("generated_samples", 0) == 0 for row in score_rows):
        lines.append("|  |  |  |  |  |  |  |")

    lines.extend(
        [
            "",
            "## 进度与 EOS",
            "",
            "| dataset | model | algorithm | generated/expected | EOS hit | max_new stop | mean gen tokens |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in progress_rows:
        if row["generated_samples"] == 0:
            continue
        lines.append(
            f"| {row['dataset']} | {row['model']} | {row['algorithm']} | {row['generated_samples']}/{row['expected_samples']} | {row['eos_hit_count']} | {row['max_new_tokens_stop_count']} | {row['mean_generated_new_tokens']} |"
        )
    if incomplete:
        lines.extend(["", "## 未完成组合", ""])
        for row in incomplete[:80]:
            lines.append(
                f"- {row['dataset']} / {row['model']} / {row['algorithm']}: {row['generated_samples']}/{row['expected_samples']}"
            )
        if len(incomplete) > 80:
            lines.append(f"- 其余 {len(incomplete) - 80} 个未完成组合见 CSV。")
    else:
        lines.extend(["", "## 未完成组合", "", "无。"])

    lines.extend(
        [
            "",
            "## 输出文件",
            "",
            "- `reports_only/results_tables/progress_summary.csv`",
            "- `reports_only/results_tables/scores_long.csv`",
            "- `reports_only/results_tables/eos_summary.csv`",
            "- `reports_only/html/remaining14_summary.html`",
        ]
    )
    text = "\n".join(lines) + "\n"
    for name in ("FINAL_REPORT_zh.md", "CURRENT_PROGRESS_zh.md"):
        (reports / name).write_text(text, encoding="utf-8")


def write_run_state(run_root: Path, expected: dict, progress_rows: list[dict]) -> None:
    complete = all(row["complete"] == "true" for row in progress_rows)
    state = {
        "run_id": RUN_ID,
        "datasets": DATASETS,
        "excluded_datasets": EXCLUDED_DATASETS,
        "expected_samples_by_dataset": expected,
        "combo_count": len(progress_rows),
        "complete": complete,
        "generated_samples": sum(row["generated_samples"] for row in progress_rows),
        "expected_samples": sum(row["expected_samples"] for row in progress_rows),
        "progress_rows": progress_rows,
    }
    for path in (run_root / "RUN_STATE.json", run_root / "reports_only" / "RUN_STATE.json"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--runner-root", type=Path, required=True)
    parser.add_argument("--full-root", type=Path, required=True)
    args = parser.parse_args()

    reports = args.run_root / "reports_only"
    tables = reports / "results_tables"
    html_dir = reports / "html"
    tables.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)

    expected, progress_rows, score_rows, eos_rows = build_tables(args.run_root, args.runner_root, args.full_root)
    write_csv(
        tables / "progress_summary.csv",
        progress_rows,
        [
            "dataset",
            "family",
            "model",
            "algorithm",
            "expected_samples",
            "generated_samples",
            "complete",
            "missing",
            "score",
            "mean_generated_new_tokens",
            "median_generated_new_tokens",
            "eos_hit_count",
            "eos_hit_rate",
            "max_new_tokens_stop_count",
            "continuation_marker_rate",
            "eos_id_hit_distribution",
        ],
    )
    write_csv(
        tables / "scores_long.csv",
        score_rows,
        ["dataset", "family", "model", "algorithm", "score", "complete", "generated_samples", "expected_samples"],
    )
    write_csv(
        tables / "eos_summary.csv",
        eos_rows,
        ["dataset", "model", "algorithm", "active_eos_ids", "active_eos_texts", "hit_distribution"],
    )
    write_html(html_dir / "remaining14_summary.html", progress_rows, score_rows)
    write_reports(args.run_root, expected, progress_rows, score_rows)
    write_run_state(args.run_root, expected, progress_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
