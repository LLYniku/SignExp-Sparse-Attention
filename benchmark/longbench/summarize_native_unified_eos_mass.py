#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import difflib
import glob
import hashlib
import json
import os
from collections import defaultdict
from typing import Any


COUNT_FIELDS = [
    "visible_count",
    "sink4_count",
    "selected_non_sink_prompt_count",
    "gen_visible_count",
    "prompt_visible_count",
]

MASS_FIELDS = [
    "sink4_mass",
    "selected_non_sink_prompt_mass",
    "gen_mass",
    "prompt_visible_mass",
    "total_visible_mass",
]

ALL_METRIC_FIELDS = COUNT_FIELDS + MASS_FIELDS


class Agg:
    def __init__(self) -> None:
        self.records = 0
        self.sums = {field: 0.0 for field in ALL_METRIC_FIELDS}

    def add(self, rec: dict[str, Any]) -> None:
        self.records += 1
        for field in ALL_METRIC_FIELDS:
            self.sums[field] += float(rec.get(field, 0.0) or 0.0)

    def averages(self) -> dict[str, Any]:
        denom = float(self.records) if self.records else 1.0
        out = {"records": int(self.records)}
        for field in ALL_METRIC_FIELDS:
            out[f"avg_{field}"] = self.sums[field] / denom
        return out


def read_jsonl(path: str) -> list[dict[str, Any]]:
    rows = []
    if not path or not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_csv(path: str, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def safe_sha1(text: str) -> str:
    return hashlib.sha1(str(text).encode("utf-8")).hexdigest()


def find_raw_file(run: dict[str, Any]) -> str:
    visible_dir = run["visible_audit_dir"]
    task = run["task"]
    sample_id = int(run.get("sample_id", 0))
    method_slug = run["method_slug"]
    direct = os.path.join(
        visible_dir,
        "raw",
        method_slug,
        task,
        f"sid{sample_id}_visible_audit.json",
    )
    if os.path.exists(direct):
        return direct
    matches = glob.glob(
        os.path.join(visible_dir, "raw", "*", task, f"sid{sample_id}_visible_audit.json")
    )
    return matches[0] if matches else direct


def maybe_load_tokenizer(model_name: str):
    try:
        from transformers import AutoTokenizer
    except Exception:
        return None

    config_path = os.path.join(os.path.dirname(__file__), "config", "model2path.json")
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            model2path = json.load(f)
        model_path = model2path.get(model_name, model_name)
        return AutoTokenizer.from_pretrained(model_path)
    except Exception:
        return None


def pred_token_len(tokenizer, text: str) -> Any:
    if tokenizer is None:
        return ""
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except Exception:
        return ""


def format_float(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def md_table(rows: list[dict[str, Any]], columns: list[str], limit: int | None = None) -> str:
    rows = rows[:limit] if limit is not None else rows
    if not rows:
        return "_No rows._\n"
    lines = []
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(format_float(row.get(col, "")) for col in columns) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True)
    args = parser.parse_args()

    run_root = os.path.abspath(args.run_root)
    manifest_path = os.path.join(run_root, "run_manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    runs = manifest["runs"]
    method_order = {
        method["slug"]: idx for idx, method in enumerate(manifest.get("methods", []))
    }
    model_name = manifest.get("model", runs[0].get("model", "llama-3.1-8b") if runs else "llama-3.1-8b")
    tokenizer = maybe_load_tokenizer(model_name)

    summary_dir = os.path.join(run_root, "summary")
    os.makedirs(summary_dir, exist_ok=True)

    combined_fields = [
        "mode",
        "task",
        "sample_id",
        "method_slug",
        "method_label",
        "attn_type",
        "decode_step",
        "layer_idx",
        "head_idx",
    ] + ALL_METRIC_FIELDS
    visible_fields = combined_fields[:9] + COUNT_FIELDS
    mass_fields = combined_fields[:9] + MASS_FIELDS

    combined_path = os.path.join(summary_dir, "mass_and_visible_by_record.csv")
    visible_path = os.path.join(summary_dir, "visible_count_by_record.csv")
    mass_path = os.path.join(summary_dir, "mass_by_record.csv")
    combined_f = open(combined_path, "w", encoding="utf-8", newline="")
    visible_f = open(visible_path, "w", encoding="utf-8", newline="")
    mass_f = open(mass_path, "w", encoding="utf-8", newline="")
    combined_writer = csv.DictWriter(combined_f, fieldnames=combined_fields)
    visible_writer = csv.DictWriter(visible_f, fieldnames=visible_fields)
    mass_writer = csv.DictWriter(mass_f, fieldnames=mass_fields)
    combined_writer.writeheader()
    visible_writer.writeheader()
    mass_writer.writeheader()

    task_aggs: dict[tuple[Any, ...], Agg] = defaultdict(Agg)
    layer_head_aggs: dict[tuple[Any, ...], Agg] = defaultdict(Agg)
    generation_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []

    for run in runs:
        raw_file = find_raw_file(run)
        pred_file = run.get("pred_file", "")
        pred_rows = read_jsonl(pred_file)
        pred = pred_rows[0].get("pred", "") if pred_rows else ""
        raw_payload: dict[str, Any] = {}
        records: list[dict[str, Any]] = []
        if os.path.exists(raw_file):
            with open(raw_file, "r", encoding="utf-8") as f:
                raw_payload = json.load(f)
            records = raw_payload.get("target_records", [])

        mode = run["mode"]
        task = run["task"]
        sample_id = int(run.get("sample_id", 0))
        method_slug = run["method_slug"]
        method_label = run["method_label"]
        attn_type = run["attn_type"]
        max_new_tokens = int(run.get("max_new_tokens", raw_payload.get("max_new_tokens", 0) or 0))
        unique_steps = sorted({int(rec.get("decode_step", -1)) for rec in records})
        decode_steps = len(unique_steps)
        generated_tokens = decode_steps + 1 if pred_rows else 0
        eos_stopped = bool(mode == "stop_on_eos" and max_new_tokens and generated_tokens < max_new_tokens)
        generation_rows.append(
            {
                "mode": mode,
                "task": task,
                "sample_id": sample_id,
                "method_slug": method_slug,
                "method_label": method_label,
                "attn_type": attn_type,
                "generated_tokens": generated_tokens,
                "decode_steps": decode_steps,
                "max_new_tokens": max_new_tokens,
                "eos_stopped": eos_stopped,
                "prediction_sha1": safe_sha1(pred),
                "char_len": len(pred),
                "token_len": pred_token_len(tokenizer, pred),
                "prediction_text": pred,
                "pred_file": pred_file,
                "visible_audit_file": raw_file,
            }
        )
        heads = sorted({int(rec.get("head_idx", rec.get("head_start", rec.get("group_idx", -1)))) for rec in records})
        layers = sorted({int(rec.get("layer_idx", -1)) for rec in records})
        validation_rows.append(
            {
                "mode": mode,
                "task": task,
                "method_slug": method_slug,
                "prediction_rows": len(pred_rows),
                "raw_exists": os.path.exists(raw_file),
                "records": len(records),
                "decode_steps": decode_steps,
                "head_count": len(heads),
                "layer_count": len(layers),
                "min_head": min(heads) if heads else "",
                "max_head": max(heads) if heads else "",
                "min_layer": min(layers) if layers else "",
                "max_layer": max(layers) if layers else "",
            }
        )

        task_key = (mode, task, sample_id, method_slug, method_label, attn_type)
        for rec in records:
            head_idx = int(rec.get("head_idx", rec.get("head_start", rec.get("group_idx", 0))))
            row = {
                "mode": mode,
                "task": task,
                "sample_id": sample_id,
                "method_slug": method_slug,
                "method_label": method_label,
                "attn_type": attn_type,
                "decode_step": int(rec.get("decode_step", 0)),
                "layer_idx": int(rec.get("layer_idx", 0)),
                "head_idx": head_idx,
            }
            for field in ALL_METRIC_FIELDS:
                row[field] = float(rec.get(field, 0.0) or 0.0)
            combined_writer.writerow({field: row.get(field, "") for field in combined_fields})
            visible_writer.writerow({field: row.get(field, "") for field in visible_fields})
            mass_writer.writerow({field: row.get(field, "") for field in mass_fields})
            task_aggs[task_key].add(row)
            layer_key = task_key + (int(rec.get("layer_idx", 0)), head_idx)
            layer_head_aggs[layer_key].add(row)

    combined_f.close()
    visible_f.close()
    mass_f.close()

    generation_fields = [
        "mode",
        "task",
        "sample_id",
        "method_slug",
        "method_label",
        "attn_type",
        "generated_tokens",
        "decode_steps",
        "max_new_tokens",
        "eos_stopped",
        "prediction_sha1",
        "char_len",
        "token_len",
        "prediction_text",
        "pred_file",
        "visible_audit_file",
    ]
    write_csv(os.path.join(summary_dir, "generation_length_by_method.csv"), generation_rows, generation_fields)

    task_rows = []
    for key, agg in task_aggs.items():
        mode, task, sample_id, method_slug, method_label, attn_type = key
        row = {
            "mode": mode,
            "task": task,
            "sample_id": sample_id,
            "method_slug": method_slug,
            "method_label": method_label,
            "attn_type": attn_type,
        }
        row.update(agg.averages())
        task_rows.append(row)
    task_rows.sort(key=lambda r: (r["mode"], r["task"], method_order.get(r["method_slug"], 999)))

    task_base_fields = ["mode", "task", "sample_id", "method_slug", "method_label", "attn_type", "records"]
    task_combined_fields = task_base_fields + [f"avg_{field}" for field in ALL_METRIC_FIELDS]
    task_visible_fields = task_base_fields + [f"avg_{field}" for field in COUNT_FIELDS]
    task_mass_fields = task_base_fields + [f"avg_{field}" for field in MASS_FIELDS]
    write_csv(os.path.join(summary_dir, "mass_and_visible_by_task_method.csv"), task_rows, task_combined_fields)
    write_csv(os.path.join(summary_dir, "visible_count_by_task_method.csv"), task_rows, task_visible_fields)
    write_csv(os.path.join(summary_dir, "mass_by_task_method.csv"), task_rows, task_mass_fields)

    layer_rows = []
    for key, agg in layer_head_aggs.items():
        mode, task, sample_id, method_slug, method_label, attn_type, layer_idx, head_idx = key
        row = {
            "mode": mode,
            "task": task,
            "sample_id": sample_id,
            "method_slug": method_slug,
            "method_label": method_label,
            "attn_type": attn_type,
            "layer_idx": layer_idx,
            "head_idx": head_idx,
        }
        row.update(agg.averages())
        layer_rows.append(row)
    layer_rows.sort(
        key=lambda r: (
            r["mode"],
            r["task"],
            method_order.get(r["method_slug"], 999),
            r["layer_idx"],
            r["head_idx"],
        )
    )
    layer_base_fields = [
        "mode",
        "task",
        "sample_id",
        "method_slug",
        "method_label",
        "attn_type",
        "layer_idx",
        "head_idx",
        "records",
    ]
    layer_combined_fields = layer_base_fields + [f"avg_{field}" for field in ALL_METRIC_FIELDS]
    layer_visible_fields = layer_base_fields + [f"avg_{field}" for field in COUNT_FIELDS]
    layer_mass_fields = layer_base_fields + [f"avg_{field}" for field in MASS_FIELDS]
    write_csv(os.path.join(summary_dir, "mass_and_visible_by_layer_head.csv"), layer_rows, layer_combined_fields)
    write_csv(os.path.join(summary_dir, "visible_count_by_layer_head.csv"), layer_rows, layer_visible_fields)
    write_csv(os.path.join(summary_dir, "mass_by_layer_head.csv"), layer_rows, layer_mass_fields)

    task_equal_rows = []
    grouped_task_rows: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in task_rows:
        grouped_task_rows[(row["mode"], row["method_slug"], row["method_label"], row["attn_type"])].append(row)
    for key, rows_for_method in grouped_task_rows.items():
        mode, method_slug, method_label, attn_type = key
        out = {
            "mode": mode,
            "method_slug": method_slug,
            "method_label": method_label,
            "attn_type": attn_type,
            "task_count": len(rows_for_method),
        }
        for field in ALL_METRIC_FIELDS:
            values = [float(row.get(f"avg_{field}", 0.0) or 0.0) for row in rows_for_method]
            out[f"avg_{field}"] = sum(values) / float(len(values) or 1)
        task_equal_rows.append(out)
    task_equal_rows.sort(key=lambda r: (r["mode"], method_order.get(r["method_slug"], 999)))
    equal_base_fields = ["mode", "method_slug", "method_label", "attn_type", "task_count"]
    write_csv(
        os.path.join(summary_dir, "mass_and_visible_task_equal_average.csv"),
        task_equal_rows,
        equal_base_fields + [f"avg_{field}" for field in ALL_METRIC_FIELDS],
    )
    write_csv(
        os.path.join(summary_dir, "visible_count_task_equal_average.csv"),
        task_equal_rows,
        equal_base_fields + [f"avg_{field}" for field in COUNT_FIELDS],
    )
    write_csv(
        os.path.join(summary_dir, "mass_task_equal_average.csv"),
        task_equal_rows,
        equal_base_fields + [f"avg_{field}" for field in MASS_FIELDS],
    )

    gen_by_group: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in generation_rows:
        gen_by_group[(row["mode"], row["task"], row["sample_id"])].append(row)
    diff_rows = []
    for key, rows_for_group in gen_by_group.items():
        rows_for_group.sort(key=lambda r: method_order.get(r["method_slug"], 999))
        for idx, left in enumerate(rows_for_group):
            for right in rows_for_group[idx + 1 :]:
                left_text = str(left.get("prediction_text", ""))
                right_text = str(right.get("prediction_text", ""))
                diff_rows.append(
                    {
                        "mode": key[0],
                        "task": key[1],
                        "sample_id": key[2],
                        "method_a": left["method_slug"],
                        "method_b": right["method_slug"],
                        "generated_tokens_a": left["generated_tokens"],
                        "generated_tokens_b": right["generated_tokens"],
                        "same_length": left["generated_tokens"] == right["generated_tokens"],
                        "same_text": left["prediction_sha1"] == right["prediction_sha1"],
                        "length_delta_b_minus_a": int(right["generated_tokens"]) - int(left["generated_tokens"]),
                        "char_similarity": difflib.SequenceMatcher(None, left_text, right_text).ratio(),
                    }
                )
    write_csv(
        os.path.join(summary_dir, "prediction_diff_by_task.csv"),
        diff_rows,
        [
            "mode",
            "task",
            "sample_id",
            "method_a",
            "method_b",
            "generated_tokens_a",
            "generated_tokens_b",
            "same_length",
            "same_text",
            "length_delta_b_minus_a",
            "char_similarity",
        ],
    )

    task_by_key = {(r["mode"], r["task"], r["sample_id"], r["method_slug"]): r for r in task_rows}
    gen_by_key = {(r["mode"], r["task"], r["sample_id"], r["method_slug"]): r for r in generation_rows}
    eos_delta_rows = []
    for row in task_rows:
        if row["mode"] != "ignore_eos":
            continue
        stop_key = ("stop_on_eos", row["task"], row["sample_id"], row["method_slug"])
        stop_row = task_by_key.get(stop_key)
        if stop_row is None:
            continue
        ignore_gen = gen_by_key.get(("ignore_eos", row["task"], row["sample_id"], row["method_slug"]), {})
        stop_gen = gen_by_key.get(stop_key, {})
        eos_delta_rows.append(
            {
                "task": row["task"],
                "sample_id": row["sample_id"],
                "method_slug": row["method_slug"],
                "method_label": row["method_label"],
                "visible_ignore_eos": row["avg_visible_count"],
                "visible_stop_on_eos": stop_row["avg_visible_count"],
                "visible_delta_stop_minus_ignore": stop_row["avg_visible_count"] - row["avg_visible_count"],
                "mass_ignore_eos": row["avg_total_visible_mass"],
                "mass_stop_on_eos": stop_row["avg_total_visible_mass"],
                "mass_delta_stop_minus_ignore": stop_row["avg_total_visible_mass"] - row["avg_total_visible_mass"],
                "generated_tokens_ignore_eos": ignore_gen.get("generated_tokens", ""),
                "generated_tokens_stop_on_eos": stop_gen.get("generated_tokens", ""),
            }
        )
    eos_delta_rows.sort(key=lambda r: (r["task"], method_order.get(r["method_slug"], 999)))
    write_csv(
        os.path.join(summary_dir, "eos_mode_delta.csv"),
        eos_delta_rows,
        [
            "task",
            "sample_id",
            "method_slug",
            "method_label",
            "visible_ignore_eos",
            "visible_stop_on_eos",
            "visible_delta_stop_minus_ignore",
            "mass_ignore_eos",
            "mass_stop_on_eos",
            "mass_delta_stop_minus_ignore",
            "generated_tokens_ignore_eos",
            "generated_tokens_stop_on_eos",
        ],
    )
    write_csv(
        os.path.join(summary_dir, "validation_audit.csv"),
        validation_rows,
        [
            "mode",
            "task",
            "method_slug",
            "prediction_rows",
            "raw_exists",
            "records",
            "decode_steps",
            "head_count",
            "layer_count",
            "min_head",
            "max_head",
            "min_layer",
            "max_layer",
        ],
    )

    validation_errors = []
    expected_runs = len(manifest.get("modes", [])) * len(manifest.get("methods", [])) * len(manifest.get("tasks", []))
    if expected_runs and len(runs) != expected_runs:
        validation_errors.append(f"Expected {expected_runs} runs in manifest, found {len(runs)}.")
    for row in validation_rows:
        if int(row["prediction_rows"]) != 1:
            validation_errors.append(f"{row['mode']} {row['task']} {row['method_slug']}: prediction_rows={row['prediction_rows']}")
        if not row["raw_exists"] or int(row["records"]) <= 0:
            validation_errors.append(f"{row['mode']} {row['task']} {row['method_slug']}: missing or empty visible audit")
        if row["head_count"] != 32:
            validation_errors.append(f"{row['mode']} {row['task']} {row['method_slug']}: head_count={row['head_count']}")
        if row["layer_count"] != 32:
            validation_errors.append(f"{row['mode']} {row['task']} {row['method_slug']}: layer_count={row['layer_count']}")

    summary_path = os.path.join(summary_dir, "summary.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("# Native Unified 6-Method EOS Mass Summary\n\n")
        f.write(f"- run_root: `{run_root}`\n")
        f.write(f"- model: `{model_name}`\n")
        f.write(f"- runs: {len(runs)}\n")
        f.write(f"- validation_errors: {len(validation_errors)}\n\n")
        if validation_errors:
            f.write("## Validation Issues\n\n")
            for item in validation_errors[:50]:
                f.write(f"- {item}\n")
            if len(validation_errors) > 50:
                f.write(f"- ... {len(validation_errors) - 50} more\n")
            f.write("\n")
        else:
            f.write("## Validation\n\nAll expected runs have one prediction row, non-empty visible audit, 32 heads, and 32 layers.\n\n")

        f.write("## Task-Equal Visible Count\n\n")
        f.write(
            md_table(
                task_equal_rows,
                [
                    "mode",
                    "method_slug",
                    "avg_visible_count",
                    "avg_sink4_count",
                    "avg_selected_non_sink_prompt_count",
                    "avg_gen_visible_count",
                ],
            )
        )
        f.write("\n## Task-Equal Mass\n\n")
        f.write(
            md_table(
                task_equal_rows,
                [
                    "mode",
                    "method_slug",
                    "avg_sink4_mass",
                    "avg_selected_non_sink_prompt_mass",
                    "avg_gen_mass",
                    "avg_total_visible_mass",
                ],
            )
        )
        f.write("\n## Generation Length\n\n")
        f.write(
            md_table(
                generation_rows,
                [
                    "mode",
                    "task",
                    "method_slug",
                    "generated_tokens",
                    "decode_steps",
                    "eos_stopped",
                    "prediction_sha1",
                ],
                limit=80,
            )
        )
        f.write("\n## Output Files\n\n")
        for name in [
            "generation_length_by_method.csv",
            "prediction_diff_by_task.csv",
            "mass_and_visible_by_task_method.csv",
            "mass_and_visible_task_equal_average.csv",
            "mass_and_visible_by_layer_head.csv",
            "eos_mode_delta.csv",
            "validation_audit.csv",
        ]:
            f.write(f"- `{os.path.join(summary_dir, name)}`\n")

    print(summary_path)


if __name__ == "__main__":
    main()
