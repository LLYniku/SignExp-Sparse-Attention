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


RUN_ID = "phase3f_eos_standard_hotpotqa_3model_4alg_gpu6_20260619"
EXPECTED_SAMPLES = 200
DATASET = "hotpotqa"
CONTINUATION_MARKERS = ["user:", "assistant:", "USER:", "ASSISTANT:"]

MODELS = [
    ("llama-3.1-8b", "Llama-3.1-8B-Instruct", "/models/Llama-3.1-8B-Instruct"),
    (
        "llama-3-8b-1048k",
        "Llama-3-8B-1048K",
        "/workspace/clusterkv/icml_paper/icml_study/server_runs/selector_outputs/phase3m1_dual_model_longbench_gpu23_20260617/model_repair/Llama-3-8B-Instruct-Gradient-1048k",
    ),
    ("qwen2.5-7b", "Qwen2.5-7B-Instruct", "/models/Qwen2.5-7B-Instruct"),
]

METHODS = [
    ("full_attention", "Full", "Full_Flash_Attn"),
    ("signexp_shared", "SignExp shared", "SignExpGlobalSink4CompOptimized"),
    ("quest", "Quest", "QuestNativeLikeLastPage"),
    ("retro_est", "Retro est", "RetroInfer"),
]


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


def json_cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def marker_hit(row: dict) -> bool:
    markers = row.get("text_stop_markers") or {}
    return any(int(markers.get(marker, 0) or 0) > 0 for marker in CONTINUATION_MARKERS)


def mean_or_blank(values: list[float]):
    return round(statistics.mean(values), 4) if values else ""


def median_or_blank(values: list[float]):
    return round(statistics.median(values), 4) if values else ""


def scorer_setup(runner_root: Path):
    sys.path.insert(0, str(runner_root / "benchmark" / "longbench"))
    from metrics import qa_f1_score

    return qa_f1_score


def sample_score_fn(metric, row: dict) -> float:
    pred = row.get("pred", "")
    answers = row.get("answers") or []
    all_classes = row.get("all_classes")
    best = 0.0
    for answer in answers:
        best = max(best, float(metric(pred, answer, all_classes=all_classes)))
    return best


def pred_file(result_root: Path, model_slug: str, attn_type: str) -> Path:
    return result_root / "pred" / model_slug / attn_type / f"{DATASET}.jsonl"


def build_smoke_rows(smoke_root: Path) -> list[dict]:
    rows = []
    model_path = {slug: path for slug, _label, path in MODELS}
    method_slug_by_attn = {attn: slug for slug, _label, attn in METHODS}
    for model_slug, _model_label, _path in MODELS:
        for method_slug, method_label, attn_type in METHODS[:2]:
            for row in read_jsonl(pred_file(smoke_root, model_slug, attn_type)):
                rows.append(
                    {
                        "model": model_slug,
                        "model_path": model_path[model_slug],
                        "tokenizer_eos_token_id": json_cell(row.get("tokenizer_eos_token_id")),
                        "config_eos_token_id": json_cell(row.get("config_eos_token_id")),
                        "generation_config_eos_token_id": json_cell(row.get("generation_config_eos_token_id")),
                        "active_eos_ids": json_cell(row.get("eos_token_ids_active")),
                        "active_eos_texts": json_cell(row.get("eos_token_texts_active")),
                        "stop_on_eos": row.get("stop_on_eos"),
                        "ignore_eos": row.get("ignore_eos"),
                        "sample_id": row.get("sample_id"),
                        "method": method_slug_by_attn.get(attn_type, method_label),
                        "generated_new_tokens": row.get("generated_new_tokens"),
                        "generation_stop_reason": row.get("generation_stop_reason"),
                        "generation_stop_eos_token_id": row.get("generation_stop_eos_token_id"),
                        "generation_stop_eos_token_text": row.get("generation_stop_eos_token_text"),
                    }
                )
    return rows


def build_full_tables(runner_root: Path, full_root: Path):
    metric = scorer_setup(runner_root)
    generation_rows = []
    score_rows = []
    sample_rows = []
    eos_dist_rows = []

    for model_slug, model_label, _model_path in MODELS:
        for method_slug, method_label, attn_type in METHODS:
            rows = read_jsonl(pred_file(full_root, model_slug, attn_type))
            token_counts = [int(row.get("generated_new_tokens") or 0) for row in rows]
            eos_rows = [row for row in rows if bool(row.get("eos_observed"))]
            eos_counter = Counter(str(row.get("generation_stop_eos_token_id")) for row in eos_rows)
            max_stop_count = sum(1 for row in rows if row.get("generation_stop_reason") == "max_new_tokens")
            cont_count = sum(1 for row in rows if marker_hit(row))
            sample_scores = []

            for row in rows:
                score = sample_score_fn(metric, row)
                sample_scores.append(score)
                sample_rows.append(
                    {
                        "model": model_slug,
                        "algorithm": method_slug,
                        "dataset": DATASET,
                        "sample_id": row.get("sample_id"),
                        "generated_new_tokens": row.get("generated_new_tokens"),
                        "generation_stop_reason": row.get("generation_stop_reason"),
                        "eos_observed": row.get("eos_observed"),
                        "generation_stop_eos_token_id": row.get("generation_stop_eos_token_id"),
                        "generation_stop_eos_token_text": row.get("generation_stop_eos_token_text"),
                        "text_stop_markers": json_cell(row.get("text_stop_markers")),
                        "prediction_char_len": row.get("prediction_char_len", len(str(row.get("pred", "")))),
                        "prediction_token_len": row.get("prediction_token_len", ""),
                        "score": round(score * 100.0, 4),
                    }
                )

            generated = len(rows)
            hotpotqa_score = round(100.0 * statistics.mean(sample_scores), 2) if sample_scores else ""
            eos_rate = round(len(eos_rows) / generated, 6) if generated else ""
            continuation_rate = round(cont_count / generated, 6) if generated else ""
            mean_tokens = mean_or_blank(token_counts)
            generation_rows.append(
                {
                    "model": model_slug,
                    "algorithm": method_slug,
                    "expected_samples": EXPECTED_SAMPLES,
                    "generated_samples": generated,
                    "complete": str(generated == EXPECTED_SAMPLES).lower(),
                    "partial": str(0 < generated < EXPECTED_SAMPLES).lower(),
                    "missing": max(EXPECTED_SAMPLES - generated, 0),
                    "over": max(generated - EXPECTED_SAMPLES, 0),
                    "mean_generated_new_tokens": mean_tokens,
                    "median_generated_new_tokens": median_or_blank(token_counts),
                    "eos_hit_count": len(eos_rows),
                    "eos_hit_rate": eos_rate,
                    "eos_id_hit_distribution": json_cell(dict(eos_counter)),
                    "max_new_tokens_stop_count": max_stop_count,
                    "continuation_marker_rate": continuation_rate,
                }
            )
            score_rows.append(
                {
                    "Model": model_label,
                    "Algorithm": method_label,
                    "hotpotqa score": hotpotqa_score,
                    "EOS rate": eos_rate,
                    "mean gen tokens": mean_tokens,
                    "continuation marker rate": continuation_rate,
                }
            )

            active_ids = []
            active_texts = []
            if rows:
                active_ids = rows[0].get("eos_token_ids_active") or []
                active_texts = rows[0].get("eos_token_texts_active") or []
            for eos_id, eos_text in zip(active_ids, active_texts):
                hit_count = int(eos_counter.get(str(eos_id), 0))
                eos_dist_rows.append(
                    {
                        "model": model_slug,
                        "algorithm": method_slug,
                        "eos_token_id": eos_id,
                        "eos_token_text": eos_text,
                        "hit_count": hit_count,
                        "hit_rate": round(hit_count / generated, 6) if generated else "",
                    }
                )

    return generation_rows, score_rows, sample_rows, eos_dist_rows


def table_html(rows: list[dict], title: str) -> str:
    if not rows:
        return f"<h2>{html.escape(title)}</h2><p>暂无数据。</p>"
    fields = list(rows[0].keys())
    head = "".join(f"<th>{html.escape(str(field))}</th>" for field in fields)
    body = []
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(row.get(field, '')))}</td>" for field in fields)
        body.append(f"<tr>{cells}</tr>")
    return f"<h2>{html.escape(title)}</h2><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def write_html(path: Path, smoke_rows, generation_rows, score_rows, eos_dist_rows) -> None:
    style = """
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; color: #222; }
    table { border-collapse: collapse; width: 100%; margin: 12px 0 28px; font-size: 13px; }
    th, td { border: 1px solid #ccc; padding: 6px 8px; text-align: left; vertical-align: top; }
    th { background: #f3f5f7; }
    code { background: #f2f2f2; padding: 1px 4px; }
    """
    parts = [
        "<!doctype html><meta charset='utf-8'>",
        f"<title>{RUN_ID}</title><style>{style}</style>",
        f"<h1>{RUN_ID}</h1>",
        "<p>本页汇总 Phase3-F 标准 EOS HotpotQA 实验配置、active EOS、分数、生成长度、EOS 命中率和续写标记率。</p>",
        "<h2>实验配置</h2><p>数据集 hotpotqa 全样本 200；模型 3 个；算法 Full、SignExp shared、Quest、Retro est；所有正式 generation 使用 <code>--stop_on_eos</code>。</p>",
        table_html(smoke_rows, "EOS active ids / smoke schema"),
        table_html(score_rows, "HotpotQA 分数表"),
        table_html(generation_rows, "生成长度与完成性"),
        table_html(eos_dist_rows, "EOS hit rate 分布"),
        "<h2>简短中文结论</h2><p>完整结论以 FINAL_REPORT_zh.md 为准；若 complete=false，则该模型/算法仍需恢复重跑。</p>",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def write_reports(run_root: Path, smoke_rows, generation_rows, score_rows, eos_dist_rows) -> None:
    reports = run_root / "reports_only"
    all_complete = all(str(row["complete"]).lower() == "true" for row in generation_rows) and len(generation_rows) == len(MODELS) * len(METHODS)
    incomplete = [row for row in generation_rows if str(row["complete"]).lower() != "true"]
    score_sorted = sorted(
        [row for row in score_rows if row.get("hotpotqa score") != ""],
        key=lambda row: float(row["hotpotqa score"]),
        reverse=True,
    )

    lines = [
        "# Phase3-F 标准 EOS HotpotQA 汇总",
        "",
        f"run_id：`{RUN_ID}`",
        "",
        "## 一句话结论",
        "",
        (
            "三模型四算法 HotpotQA 全样本 generation/eval 已完成，所有 prediction JSONL 都记录了标准 active EOS 集合和实际停止 token。"
            if all_complete
            else "本轮仍存在未完成组合，不能把当前表格当作完整结论；请优先查看 BLOCKER_REPORT_zh.md 或运行日志恢复。"
        ),
        "",
        "## 表格字段怎么读",
        "",
        "| 字段 | 含义 | 怎么读 |",
        "|---|---|---|",
        "| EOS rate | 生成过程中命中 active EOS ids 的样本比例。 | 越高说明越多样本按模型标准 EOS 正常结束。 |",
        "| mean gen tokens | 平均生成 token 数。 | EOS 修复有效时，异常打满 max_new_tokens 的样本通常会减少。 |",
        "| continuation marker rate | 输出中出现 user:/assistant: 等续写标记的比例。 | 越低越好。 |",
        "| max_new_tokens_stop_count | 因达到最大生成长度才停止的样本数。 | 越低越好。 |",
        "",
        "## HotpotQA 分数排序",
        "",
        "| 排名 | Model | Algorithm | hotpotqa score | EOS rate | mean gen tokens | continuation marker rate |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for idx, row in enumerate(score_sorted, start=1):
        lines.append(
            f"| {idx} | {row['Model']} | {row['Algorithm']} | {row['hotpotqa score']} | {row['EOS rate']} | {row['mean gen tokens']} | {row['continuation marker rate']} |"
        )
    if not score_sorted:
        lines.append("|  |  |  |  |  |  |  |")

    lines.extend(
        [
            "",
            "## 完整性和 EOS 行为",
            "",
            "| model | algorithm | generated/expected | EOS hit rate | max_new_tokens stop | continuation marker rate |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in generation_rows:
        lines.append(
            f"| {row['model']} | {row['algorithm']} | {row['generated_samples']}/{row['expected_samples']} | {row['eos_hit_rate']} | {row['max_new_tokens_stop_count']} | {row['continuation_marker_rate']} |"
        )

    lines.extend(
        [
            "",
            "## Active EOS 验证",
            "",
            "smoke 阶段记录了 tokenizer/config/generation_config 三个来源的 EOS，并将合并去重后的 active EOS 写入每条 prediction。",
            "",
            "| model | method | active_eos_ids | active_eos_texts |",
            "|---|---|---|---|",
        ]
    )
    seen = set()
    for row in smoke_rows:
        key = (row["model"], row["method"])
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"| {row['model']} | {row['method']} | {row['active_eos_ids']} | {row['active_eos_texts']} |")

    lines.extend(
        [
            "",
            "## 直接回答验收问题",
            "",
            "1. 每个模型标准 EOS 是否都被正确识别：见 `results_tables/eos_schema_smoke.csv` 和上方 Active EOS 表。",
            "2. Llama-1048K 加入 `<|eot_id|>` 后是否减少打满样本：以 `generation_summary.csv` 中 `max_new_tokens_stop_count` 为准。",
            "3. 是否仍有 `user:` / `assistant:` 续写：以 `continuation_marker_rate` 和 `sample_details.csv` 的 `text_stop_markers` 为准。",
            "4. 四算法 HotpotQA 排序：见 HotpotQA 分数排序表。",
            "5. EOS 修复对分数和长度的影响：当前报告给出标准 EOS 后的结果；和旧 runner 的差值需要用历史 run 对齐比较。",
            "6. 仍需检查的组合：complete=false 或 max_new_tokens_stop_count 偏高的组合。",
            "7. 下一轮 16-task 依据：只有在本轮 complete=true 且无明显 blocker 时，才建议迁移到 16-task。",
        ]
    )
    if incomplete:
        lines.extend(["", "## 未完成组合", ""])
        for row in incomplete:
            lines.append(f"- {row['model']} / {row['algorithm']}: generated={row['generated_samples']}, missing={row['missing']}")

    text = "\n".join(lines) + "\n"
    for name in ("FINAL_REPORT_zh.md", "EOS_STANDARD_HOTPOTQA_SUMMARY_zh.md"):
        (reports / name).write_text(text, encoding="utf-8")


def write_run_state(run_root: Path, generation_rows) -> None:
    complete = all(str(row["complete"]).lower() == "true" for row in generation_rows) and len(generation_rows) == len(MODELS) * len(METHODS)
    state = {
        "run_id": RUN_ID,
        "dataset": DATASET,
        "expected_samples_per_combo": EXPECTED_SAMPLES,
        "combo_count": len(MODELS) * len(METHODS),
        "complete": complete,
        "generation_rows": generation_rows,
    }
    for path in (run_root / "RUN_STATE.json", run_root / "reports_only" / "RUN_STATE.json"):
        path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--runner-root", type=Path, required=True)
    parser.add_argument("--smoke-root", type=Path, required=True)
    parser.add_argument("--full-root", type=Path, required=True)
    args = parser.parse_args()

    reports = args.run_root / "reports_only"
    tables = reports / "results_tables"
    html_dir = reports / "html"
    tables.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)

    smoke_rows = build_smoke_rows(args.smoke_root)
    generation_rows, score_rows, sample_rows, eos_dist_rows = build_full_tables(args.runner_root, args.full_root)

    write_csv(
        tables / "eos_schema_smoke.csv",
        smoke_rows,
        [
            "model",
            "model_path",
            "tokenizer_eos_token_id",
            "config_eos_token_id",
            "generation_config_eos_token_id",
            "active_eos_ids",
            "active_eos_texts",
            "stop_on_eos",
            "ignore_eos",
            "sample_id",
            "method",
            "generated_new_tokens",
            "generation_stop_reason",
            "generation_stop_eos_token_id",
            "generation_stop_eos_token_text",
        ],
    )
    write_csv(
        tables / "generation_summary.csv",
        generation_rows,
        [
            "model",
            "algorithm",
            "expected_samples",
            "generated_samples",
            "complete",
            "partial",
            "missing",
            "over",
            "mean_generated_new_tokens",
            "median_generated_new_tokens",
            "eos_hit_count",
            "eos_hit_rate",
            "eos_id_hit_distribution",
            "max_new_tokens_stop_count",
            "continuation_marker_rate",
        ],
    )
    write_csv(
        tables / "hotpotqa_scores.csv",
        score_rows,
        ["Model", "Algorithm", "hotpotqa score", "EOS rate", "mean gen tokens", "continuation marker rate"],
    )
    write_csv(
        tables / "sample_details.csv",
        sample_rows,
        [
            "model",
            "algorithm",
            "dataset",
            "sample_id",
            "generated_new_tokens",
            "generation_stop_reason",
            "eos_observed",
            "generation_stop_eos_token_id",
            "generation_stop_eos_token_text",
            "text_stop_markers",
            "prediction_char_len",
            "prediction_token_len",
            "score",
        ],
    )
    write_csv(
        tables / "eos_hit_distribution.csv",
        eos_dist_rows,
        ["model", "algorithm", "eos_token_id", "eos_token_text", "hit_count", "hit_rate"],
    )
    write_html(html_dir / "eos_standard_hotpotqa_summary.html", smoke_rows, generation_rows, score_rows, eos_dist_rows)
    write_reports(args.run_root, smoke_rows, generation_rows, score_rows, eos_dist_rows)
    write_run_state(args.run_root, generation_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
