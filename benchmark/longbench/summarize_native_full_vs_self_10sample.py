#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import os
import shutil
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
METRIC_FIELDS = COUNT_FIELDS + MASS_FIELDS


class Agg:
    def __init__(self) -> None:
        self.records = 0
        self.sums = {field: 0.0 for field in METRIC_FIELDS}

    def add(self, rec: dict[str, Any]) -> None:
        self.records += 1
        for field in METRIC_FIELDS:
            self.sums[field] += float(rec.get(field, 0.0) or 0.0)

    def add_avg_row(self, row: dict[str, Any]) -> None:
        self.records += 1
        for field in METRIC_FIELDS:
            self.sums[field] += float(row.get(f"avg_{field}", 0.0) or 0.0)

    def averages(self) -> dict[str, Any]:
        denom = float(self.records or 1)
        out = {"records": int(self.records)}
        for field in METRIC_FIELDS:
            out[f"avg_{field}"] = self.sums[field] / denom
        return out


def read_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: str) -> list[dict[str, Any]]:
    rows = []
    if not os.path.exists(path):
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


def sha1_text(text: str) -> str:
    return hashlib.sha1(str(text).encode("utf-8")).hexdigest()


def md_table(rows: list[dict[str, Any]], columns: list[str], limit: int | None = None) -> str:
    rows = rows[:limit] if limit is not None else rows
    if not rows:
        return "_No rows._\n"
    out = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        cells = []
        for col in columns:
            value = row.get(col, "")
            if isinstance(value, float):
                value = f"{value:.6f}"
            cells.append(str(value))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def pred_file_for_run(run: dict[str, Any]) -> str:
    if run["family"] == "full_trajectory":
        return os.path.join(
            run["pred_root"],
            "pred",
            run["model"],
            "Full_Flash_Attn",
            f"{run['task']}.jsonl",
        )
    return os.path.join(
        run["pred_root"],
        "pred",
        run["model"],
        run["attn_type"],
        f"{run['task']}.jsonl",
    )


def raw_file_for_run(run: dict[str, Any], method_slug: str, sample_id: int) -> str:
    if run["family"] == "full_trajectory":
        return os.path.join(
            run["audit_root"],
            "raw",
            method_slug,
            run["task"],
            f"sid{sample_id}_visible_audit.json",
        )
    return os.path.join(
        run["audit_root"],
        "raw",
        method_slug,
        run["task"],
        f"sid{sample_id}_visible_audit.json",
    )


def aggregate_raw_file(path: str) -> tuple[Agg, dict[tuple[int, int], Agg], dict[str, Any]]:
    payload = read_json(path)
    records = payload.get("target_records", [])
    sample_agg = Agg()
    layer_head_aggs: dict[tuple[int, int], Agg] = defaultdict(Agg)
    heads = set()
    layers = set()
    steps = set()
    for rec in records:
        head_idx = int(rec.get("head_idx", rec.get("head_start", rec.get("group_idx", 0))))
        layer_idx = int(rec.get("layer_idx", 0))
        sample_agg.add(rec)
        layer_head_aggs[(layer_idx, head_idx)].add(rec)
        heads.add(head_idx)
        layers.add(layer_idx)
        steps.add(int(rec.get("decode_step", 0)))
    validation = {
        "raw_file": path,
        "raw_exists": True,
        "records": len(records),
        "decode_steps": len(steps),
        "head_count": len(heads),
        "layer_count": len(layers),
        "min_head": min(heads) if heads else "",
        "max_head": max(heads) if heads else "",
        "min_layer": min(layers) if layers else "",
        "max_layer": max(layers) if layers else "",
    }
    return sample_agg, layer_head_aggs, validation


def build_generation_rows(manifest: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[tuple[Any, ...], str]]:
    rows = []
    pred_text = {}
    for run in manifest["runs"]:
        pred_rows = read_jsonl(pred_file_for_run(run))
        pred_by_sid = {int(row.get("sample_id", idx)): row for idx, row in enumerate(pred_rows)}
        for sample_id in run["sample_ids"]:
            row = pred_by_sid.get(int(sample_id), {})
            text = str(row.get("pred", ""))
            base = {
                "family": run["family"],
                "mode": run["mode"],
                "task": run["task"],
                "sample_id": int(sample_id),
                "method_slug": run.get("method_slug", "full"),
                "method_label": run.get("method_label", "Full"),
                "attn_type": run.get("attn_type", "Full_Flash_Attn"),
                "max_new_tokens": int(run["max_new_tokens"]),
                "prediction_sha1": sha1_text(text),
                "char_len": len(text),
                "prediction_preview": text[:160].replace("\n", "\\n"),
                "prediction_rows_in_file": len(pred_rows),
            }
            rows.append(base)
            pred_text[(run["family"], run["mode"], run["task"], int(sample_id), run.get("method_slug", "full"))] = text
    return rows, pred_text


def summarize_family(
    *,
    family: str,
    manifest: dict[str, Any],
    final_root: str,
    generation_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out_dir = os.path.join(final_root, family)
    os.makedirs(out_dir, exist_ok=True)
    sample_rows = []
    layer_rows_by_key: dict[tuple[Any, ...], Agg] = defaultdict(Agg)
    validation_rows = []

    for run in manifest["runs"]:
        if run["family"] != family:
            continue
        methods = run["selector_methods"] if family == "full_trajectory" else [run["method_slug"]]
        for method in methods:
            method_info = manifest["method_info"].get(method, {})
            for sample_id in run["sample_ids"]:
                raw_path = raw_file_for_run(run, method, int(sample_id))
                val_base = {
                    "family": family,
                    "mode": run["mode"],
                    "task": run["task"],
                    "sample_id": int(sample_id),
                    "method_slug": method,
                    "method_label": method_info.get("label", run.get("method_label", method)),
                    "attn_type": method_info.get("attn_type", run.get("attn_type", "")),
                }
                if not os.path.exists(raw_path):
                    validation_rows.append({**val_base, "raw_exists": False, "records": 0})
                    continue
                sample_agg, layer_aggs, validation = aggregate_raw_file(raw_path)
                sample_row = dict(val_base)
                sample_row.update(sample_agg.averages())
                sample_rows.append(sample_row)
                validation_rows.append({**val_base, **validation})
                for (layer_idx, head_idx), agg in layer_aggs.items():
                    layer_key = (
                        family,
                        run["mode"],
                        run["task"],
                        method,
                        method_info.get("label", run.get("method_label", method)),
                        method_info.get("attn_type", run.get("attn_type", "")),
                        int(layer_idx),
                        int(head_idx),
                    )
                    avg = agg.averages()
                    for _ in range(int(avg["records"])):
                        # Preserve record-weighted averaging across samples without retaining records.
                        pass
                    layer_rows_by_key[layer_key].records += agg.records
                    for field in METRIC_FIELDS:
                        layer_rows_by_key[layer_key].sums[field] += agg.sums[field]

    sample_rows.sort(key=lambda r: (r["mode"], r["task"], r["sample_id"], r["method_slug"]))
    task_aggs: dict[tuple[Any, ...], Agg] = defaultdict(Agg)
    overall_aggs: dict[tuple[Any, ...], Agg] = defaultdict(Agg)
    for row in sample_rows:
        task_key = (
            row["family"],
            row["mode"],
            row["task"],
            row["method_slug"],
            row["method_label"],
            row["attn_type"],
        )
        task_aggs[task_key].add_avg_row(row)
    task_rows = []
    for key, agg in task_aggs.items():
        family_v, mode, task, method_slug, method_label, attn_type = key
        row = {
            "family": family_v,
            "mode": mode,
            "task": task,
            "method_slug": method_slug,
            "method_label": method_label,
            "attn_type": attn_type,
            "sample_count": agg.records,
        }
        row.update(agg.averages())
        task_rows.append(row)
        overall_aggs[(family_v, mode, method_slug, method_label, attn_type)].add_avg_row(row)
    task_rows.sort(key=lambda r: (r["mode"], r["task"], r["method_slug"]))

    overall_rows = []
    for key, agg in overall_aggs.items():
        family_v, mode, method_slug, method_label, attn_type = key
        row = {
            "family": family_v,
            "mode": mode,
            "method_slug": method_slug,
            "method_label": method_label,
            "attn_type": attn_type,
            "task_count": agg.records,
        }
        row.update(agg.averages())
        overall_rows.append(row)
    overall_rows.sort(key=lambda r: (r["mode"], r["method_slug"]))

    layer_rows = []
    for key, agg in layer_rows_by_key.items():
        family_v, mode, task, method_slug, method_label, attn_type, layer_idx, head_idx = key
        row = {
            "family": family_v,
            "mode": mode,
            "task": task,
            "method_slug": method_slug,
            "method_label": method_label,
            "attn_type": attn_type,
            "layer_idx": layer_idx,
            "head_idx": head_idx,
        }
        row.update(agg.averages())
        layer_rows.append(row)
    layer_rows.sort(key=lambda r: (r["mode"], r["task"], r["method_slug"], r["layer_idx"], r["head_idx"]))

    sample_fields = [
        "family",
        "mode",
        "task",
        "sample_id",
        "method_slug",
        "method_label",
        "attn_type",
        "records",
    ] + [f"avg_{field}" for field in METRIC_FIELDS]
    task_fields = [
        "family",
        "mode",
        "task",
        "method_slug",
        "method_label",
        "attn_type",
        "sample_count",
        "records",
    ] + [f"avg_{field}" for field in METRIC_FIELDS]
    overall_fields = [
        "family",
        "mode",
        "method_slug",
        "method_label",
        "attn_type",
        "task_count",
        "records",
    ] + [f"avg_{field}" for field in METRIC_FIELDS]
    layer_fields = [
        "family",
        "mode",
        "task",
        "method_slug",
        "method_label",
        "attn_type",
        "layer_idx",
        "head_idx",
        "records",
    ] + [f"avg_{field}" for field in METRIC_FIELDS]
    write_csv(os.path.join(out_dir, "by_sample.csv"), sample_rows, sample_fields)
    write_csv(os.path.join(out_dir, "by_task.csv"), task_rows, task_fields)
    write_csv(os.path.join(out_dir, "overall_10sample.csv"), overall_rows, overall_fields)
    write_csv(os.path.join(out_dir, "by_layer_head.csv"), layer_rows, layer_fields)

    eos_rows = []
    sample_by_key = {
        (row["task"], row["sample_id"], row["method_slug"], row["mode"]): row
        for row in sample_rows
    }
    for row in sample_rows:
        if row["mode"] != "ignore_eos":
            continue
        stop_row = sample_by_key.get((row["task"], row["sample_id"], row["method_slug"], "stop_on_eos"))
        if not stop_row:
            continue
        eos_rows.append(
            {
                "family": family,
                "task": row["task"],
                "sample_id": row["sample_id"],
                "method_slug": row["method_slug"],
                "visible_ignore_eos": row["avg_visible_count"],
                "visible_stop_on_eos": stop_row["avg_visible_count"],
                "visible_delta_stop_minus_ignore": stop_row["avg_visible_count"] - row["avg_visible_count"],
                "mass_ignore_eos": row["avg_total_visible_mass"],
                "mass_stop_on_eos": stop_row["avg_total_visible_mass"],
                "mass_delta_stop_minus_ignore": stop_row["avg_total_visible_mass"] - row["avg_total_visible_mass"],
            }
        )
    write_csv(
        os.path.join(out_dir, "eos_delta.csv"),
        eos_rows,
        [
            "family",
            "task",
            "sample_id",
            "method_slug",
            "visible_ignore_eos",
            "visible_stop_on_eos",
            "visible_delta_stop_minus_ignore",
            "mass_ignore_eos",
            "mass_stop_on_eos",
            "mass_delta_stop_minus_ignore",
        ],
    )

    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        title = "Full-Trajectory Summary" if family == "full_trajectory" else "Self-Trajectory Summary"
        f.write(f"# {title}\n\n")
        if family == "full_trajectory":
            f.write("Full_Flash_Attn decides generation; selectors are analysis-only and do not alter outputs.\n\n")
        else:
            f.write("Each method replaces attention and generates on its own trajectory.\n\n")
        f.write("## Overall Visible Count\n\n")
        f.write(md_table(overall_rows, ["mode", "method_slug", "avg_visible_count", "avg_sink4_count", "avg_selected_non_sink_prompt_count", "avg_gen_visible_count"]))
        f.write("\n## Overall Mass\n\n")
        f.write(md_table(overall_rows, ["mode", "method_slug", "avg_sink4_mass", "avg_selected_non_sink_prompt_mass", "avg_gen_mass", "avg_total_visible_mass"]))
        f.write("\n## By Task\n\n")
        f.write(md_table(task_rows, ["mode", "task", "method_slug", "avg_visible_count", "avg_total_visible_mass"], limit=80))
        f.write("\n## By Sample Preview\n\n")
        f.write(md_table(sample_rows, ["mode", "task", "sample_id", "method_slug", "avg_visible_count", "avg_total_visible_mass"], limit=120))

    return validation_rows, overall_rows


def write_generation_file(final_root: str, family: str, generation_rows: list[dict[str, Any]]) -> None:
    out_dir = os.path.join(final_root, family)
    gen_family_rows = [row for row in generation_rows if row["family"] == family]
    if family == "full_trajectory":
        gen_path = os.path.join(out_dir, "generation_length_by_full.csv")
    else:
        gen_path = os.path.join(out_dir, "generation_length_by_method.csv")
    write_csv(
        gen_path,
        gen_family_rows,
        [
            "family",
            "mode",
            "task",
            "sample_id",
            "method_slug",
            "method_label",
            "attn_type",
            "max_new_tokens",
            "generated_tokens",
            "decode_steps",
            "eos_stopped",
            "prediction_sha1",
            "char_len",
            "prediction_preview",
            "prediction_rows_in_file",
        ],
    )


def enrich_generation_lengths(generation_rows: list[dict[str, Any]], validation_rows: list[dict[str, Any]]) -> None:
    validation_by_key = {
        (row["family"], row["mode"], row["task"], int(row["sample_id"]), row["method_slug"]): row
        for row in validation_rows
        if row.get("raw_exists") in {True, "True"}
    }
    for row in generation_rows:
        key = (row["family"], row["mode"], row["task"], int(row["sample_id"]), row["method_slug"])
        validation = validation_by_key.get(key)
        if validation is None and row["family"] == "full_trajectory":
            # Full generation has one prediction row; use the first selector's audit to infer decode steps.
            matches = [
                val for val_key, val in validation_by_key.items()
                if val_key[:4] == key[:4]
            ]
            validation = matches[0] if matches else None
        decode_steps = int(validation.get("decode_steps", 0)) if validation else 0
        row["decode_steps"] = decode_steps
        row["generated_tokens"] = decode_steps + 1 if decode_steps > 0 else 0
        row["eos_stopped"] = bool(row["mode"] == "stop_on_eos" and row["generated_tokens"] < int(row["max_new_tokens"]))


def write_prediction_diff(final_root: str, generation_rows: list[dict[str, Any]], pred_text: dict[tuple[Any, ...], str]) -> None:
    rows = []
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in generation_rows:
        if row["family"] == "self_trajectory":
            groups[(row["mode"], row["task"], row["sample_id"])].append(row)
    for key, group_rows in groups.items():
        group_rows.sort(key=lambda r: r["method_slug"])
        for idx, left in enumerate(group_rows):
            for right in group_rows[idx + 1 :]:
                left_text = pred_text.get(("self_trajectory", left["mode"], left["task"], int(left["sample_id"]), left["method_slug"]), "")
                right_text = pred_text.get(("self_trajectory", right["mode"], right["task"], int(right["sample_id"]), right["method_slug"]), "")
                rows.append(
                    {
                        "mode": key[0],
                        "task": key[1],
                        "sample_id": key[2],
                        "method_a": left["method_slug"],
                        "method_b": right["method_slug"],
                        "generated_tokens_a": left.get("generated_tokens", ""),
                        "generated_tokens_b": right.get("generated_tokens", ""),
                        "same_length": left.get("generated_tokens") == right.get("generated_tokens"),
                        "same_text": left.get("prediction_sha1") == right.get("prediction_sha1"),
                        "char_similarity": difflib.SequenceMatcher(None, left_text, right_text).ratio(),
                    }
                )
    write_csv(
        os.path.join(final_root, "self_trajectory", "prediction_diff_by_task_sample.csv"),
        rows,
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
            "char_similarity",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch-root", required=True)
    parser.add_argument("--final-root", required=True)
    parser.add_argument("--delete-scratch", action="store_true")
    args = parser.parse_args()

    scratch_root = os.path.abspath(args.scratch_root)
    final_root = os.path.abspath(args.final_root)
    os.makedirs(final_root, exist_ok=False)
    manifest = read_json(os.path.join(scratch_root, "run_manifest.json"))
    with open(os.path.join(final_root, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    goal_path = manifest.get("goal_path")
    if goal_path and os.path.exists(goal_path):
        shutil.copyfile(goal_path, os.path.join(final_root, "GOAL_SNAPSHOT.md"))

    generation_rows, pred_text = build_generation_rows(manifest)
    validation_full, overall_full = summarize_family(
        family="full_trajectory",
        manifest=manifest,
        final_root=final_root,
        generation_rows=generation_rows,
    )
    validation_self, overall_self = summarize_family(
        family="self_trajectory",
        manifest=manifest,
        final_root=final_root,
        generation_rows=generation_rows,
    )
    validation_rows = validation_full + validation_self
    enrich_generation_lengths(generation_rows, validation_rows)
    write_generation_file(final_root, "full_trajectory", generation_rows)
    write_generation_file(final_root, "self_trajectory", generation_rows)
    write_prediction_diff(final_root, generation_rows, pred_text)

    validation_fields = [
        "family",
        "mode",
        "task",
        "sample_id",
        "method_slug",
        "method_label",
        "attn_type",
        "raw_exists",
        "records",
        "decode_steps",
        "head_count",
        "layer_count",
        "min_head",
        "max_head",
        "min_layer",
        "max_layer",
        "raw_file",
    ]
    write_csv(os.path.join(final_root, "validation_audit.csv"), validation_rows, validation_fields)

    validation_errors = []
    expected_heads = 32
    expected_layers = 32
    for row in validation_rows:
        if row.get("raw_exists") is not True:
            validation_errors.append(f"missing raw: {row}")
            continue
        if int(row.get("head_count", 0) or 0) != expected_heads:
            validation_errors.append(f"bad head_count: {row}")
        if int(row.get("layer_count", 0) or 0) != expected_layers:
            validation_errors.append(f"bad layer_count: {row}")
        if int(row.get("records", 0) or 0) <= 0:
            validation_errors.append(f"empty records: {row}")

    with open(os.path.join(final_root, "final_10sample_summary.md"), "w", encoding="utf-8") as f:
        f.write("# Native Full vs Self 10-Sample Mass Summary\n\n")
        f.write(f"- scratch_root: `{scratch_root}`\n")
        f.write(f"- final_root: `{final_root}`\n")
        f.write(f"- validation_errors: {len(validation_errors)}\n")
        f.write(f"- scratch_deleted: {bool(args.delete_scratch)}\n\n")
        if validation_errors:
            f.write("## Validation Issues\n\n")
            for item in validation_errors[:80]:
                f.write(f"- {item}\n")
            if len(validation_errors) > 80:
                f.write(f"- ... {len(validation_errors) - 80} more\n")
            f.write("\n")
        else:
            f.write("## Validation\n\nAll audited method/sample records are non-empty and cover 32 layers x 32 heads.\n\n")
        f.write("## Full-Trajectory Overall\n\n")
        f.write(md_table(overall_full, ["mode", "method_slug", "avg_visible_count", "avg_total_visible_mass"]))
        f.write("\n## Self-Trajectory Overall\n\n")
        f.write(md_table(overall_self, ["mode", "method_slug", "avg_visible_count", "avg_total_visible_mass"]))
        f.write("\n## Interpretation\n\n")
        f.write("- Full-trajectory isolates selector coverage on Full q/k/softmax and does not include generation drift.\n")
        f.write("- Self-trajectory measures real sparse generation and includes both selector behavior and trajectory drift.\n")
        f.write("- `retro_no_est_approx` in Full-trajectory is an approximation: static sink/tail/extra tokens plus per-head exact-topk for the Retro retrieval budget.\n")

    if args.delete_scratch:
        shutil.rmtree(scratch_root)

    print(final_root)


if __name__ == "__main__":
    main()
