#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


METHODS = [
    "retro_no_est_approx",
    "quest_optimized",
    "exact_topk_optimized",
    "signexp_global_steady",
    "signexp_global_sink4comp",
    "signexp_perhead_sink4comp",
]

METHOD_LABELS = {
    "retro_no_est_approx": "Retro(no-est) approx",
    "quest_optimized": "Quest optimized",
    "exact_topk_optimized": "ExactTopK optimized",
    "signexp_global_steady": "Native SignExpGlobalSteadyOptimized",
    "signexp_global_sink4comp": "Native SignExpGlobalSink4CompOptimized",
    "signexp_perhead_sink4comp": "Native PerHead SignExp Sink4Comp",
}

AVG_FIELDS = [
    "ref_k",
    "candidate_k",
    "fixed_sink_k",
    "dynamic_ref_k",
    "sink4_mass",
    "selected_non_sink_prompt_mass",
    "gen_mass",
    "prompt_visible_mass",
    "total_visible_mass",
    "recall",
    "precision",
    "visible_count",
    "sink4_count",
    "selected_non_sink_prompt_count",
    "gen_visible_count",
]

RATIO_NUM_DEN = {
    "recovered_exact_topk_mass_ratio": ("recovered_exact_topk_mass", "exact_topk_mass"),
    "missed_exact_topk_mass_ratio": ("missed_exact_topk_mass", "exact_topk_mass"),
    "top1_miss_rate_excluding_sink4": ("top1_missed", "has_top1"),
    "top8_any_miss_rate": ("top8_any_missed", "has_top8"),
    "top32_any_miss_rate": ("top32_any_missed", "has_top32"),
}

OUTPUT_FIELDS = [
    "task",
    "sample_id",
    "selector",
    "multiplier",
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

LAYER_FIELDS = [
    "task",
    "sample_id",
    "layer",
    "head",
    "selector",
    "multiplier",
    "samples",
    "records",
    *OUTPUT_FIELDS[6:],
]


class Agg:
    def __init__(self) -> None:
        self.records = 0
        self.sums = defaultdict(float)

    def add(self, rec: dict[str, Any]) -> None:
        self.records += 1
        for field in AVG_FIELDS:
            self.sums[field] += float(rec.get(field, 0.0) or 0.0)
        for num, den in RATIO_NUM_DEN.values():
            self.sums[num] += float(rec.get(num, 0.0) or 0.0)
            self.sums[den] += float(rec.get(den, 0.0) or 0.0)

    def row(self) -> dict[str, Any]:
        denom = float(self.records or 1)
        out = {"samples": 1 if self.records else 0, "records": int(self.records)}
        for field in AVG_FIELDS:
            out[f"avg_{field}"] = self.sums[field] / denom if self.records else None
        out["avg_non_sink_prompt_mass"] = out.pop("avg_selected_non_sink_prompt_mass")
        for ratio, (num, den) in RATIO_NUM_DEN.items():
            out[ratio] = self.sums[num] / self.sums[den] if self.sums[den] > 0 else None
        return out


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def parse_sample_ids(value: str, default: int) -> list[int]:
    value = str(value or "").strip()
    if not value:
        return [int(default)]
    out = []
    for part in value.split(","):
        part = part.strip()
        if part:
            out.append(int(part))
    return out or [int(default)]


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def fmt(value: Any) -> str:
    if value is None or value == "":
        return "NA"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{value:.6f}"


def aggregate_rows(
    rows: list[dict[str, Any]],
    *,
    key_fields: list[str],
    sample_id: str,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(row.get(field, "") for field in key_fields)
        bucket = grouped.setdefault(
            key,
            {
                "rows": 0,
                "records": 0.0,
                "weighted": defaultdict(float),
            },
        )
        records = float(row.get("records", 0.0) or 0.0)
        bucket["rows"] += 1
        bucket["records"] += records
        for field in OUTPUT_FIELDS[6:]:
            value = row.get(field)
            if value in {None, ""}:
                continue
            bucket["weighted"][field] += float(value) * records

    out = []
    for key, bucket in grouped.items():
        row = {field: key[idx] for idx, field in enumerate(key_fields)}
        row["sample_id"] = sample_id
        row["samples"] = int(bucket["rows"])
        row["records"] = int(bucket["records"])
        denom = float(bucket["records"] or 1.0)
        for field in OUTPUT_FIELDS[6:]:
            row[field] = bucket["weighted"][field] / denom if bucket["records"] > 0 else None
        out.append(row)
    return sorted(
        out,
        key=lambda r: (
            str(r.get("selector", "")),
            int(r.get("layer", 0) or 0),
            int(r.get("head", 0) or 0),
        ),
    )


def raw_path(audit_root: Path, method: str, task: str, sample_id: int) -> Path:
    return audit_root / "raw" / method / task / f"sid{sample_id}_visible_audit.json"


def audit_rows(audit_root: Path, task: str, sample_id: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    overall_rows = []
    layer_aggs: dict[tuple[int, int, str], Agg] = defaultdict(Agg)

    for method in METHODS:
        path = raw_path(audit_root, method, task, sample_id)
        if not path.exists():
            continue
        payload = read_json(path)
        agg = Agg()
        for rec in payload.get("target_records", []):
            agg.add(rec)
            layer = int(rec.get("layer_idx", 0))
            head = int(rec.get("head_idx", rec.get("head_start", rec.get("group_idx", 0))))
            layer_aggs[(layer, head, method)].add(rec)
        row = {
            "task": task,
            "sample_id": sample_id,
            "selector": method,
            "multiplier": "1x",
            "method_label": METHOD_LABELS.get(method, method),
        }
        row.update(agg.row())
        overall_rows.append(row)

    layer_rows = []
    for (layer, head, method), agg in sorted(layer_aggs.items()):
        row = {
            "task": task,
            "sample_id": sample_id,
            "layer": layer,
            "head": head,
            "selector": method,
            "multiplier": "1x",
            "method_label": METHOD_LABELS.get(method, method),
        }
        row.update(agg.row())
        layer_rows.append(row)
    return overall_rows, layer_rows


def make_pivot(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pivot: dict[tuple[str, str, str, str, int], dict[int, Any]] = defaultdict(dict)
    heads = set()
    for row in rows:
        if "layer" not in row or row.get("layer") in {"", None}:
            continue
        key = (
            str(row["task"]),
            str(row["sample_id"]),
            str(row["selector"]),
            str(row.get("multiplier", "1x")),
            int(row["layer"]),
        )
        head = int(row["head"])
        heads.add(head)
        pivot[key][head] = row.get("avg_total_visible_mass", "")
    out = []
    for (task, sample_id, selector, multiplier, layer), values in sorted(pivot.items()):
        row = {
            "task": task,
            "sample_id": sample_id,
            "selector": selector,
            "multiplier": multiplier,
            "layer": layer,
        }
        for head in sorted(heads):
            row[f"head_{head:02d}"] = values.get(head, "")
        out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-root", type=Path, required=True)
    parser.add_argument("--probe-summary-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--sample-id", type=int, default=0)
    parser.add_argument("--sample-ids", type=str, default="")
    args = parser.parse_args()
    sample_ids = parse_sample_ids(args.sample_ids, args.sample_id)

    probe_overall = read_csv(args.probe_summary_dir / "full_selector_probe_overall.csv")
    probe_layer = read_csv(args.probe_summary_dir / "full_selector_probe_layer_head_mass.csv")
    native_overall = []
    native_layer = []
    for sample_id in sample_ids:
        sample_overall, sample_layer = audit_rows(args.audit_root, args.task, int(sample_id))
        native_overall.extend(sample_overall)
        native_layer.extend(sample_layer)

    combined_overall = sorted(
        [*probe_overall, *native_overall],
        key=lambda r: (int(r.get("sample_id", 0) or 0), str(r.get("selector", ""))),
    )
    combined_layer = sorted(
        [*probe_layer, *native_layer],
        key=lambda r: (
            int(r.get("sample_id", 0) or 0),
            str(r.get("selector", "")),
            int(r.get("layer", 0) or 0),
            int(r.get("head", 0) or 0),
        ),
    )
    mean_overall = aggregate_rows(
        combined_overall,
        key_fields=["task", "selector", "multiplier"],
        sample_id="mean",
    )
    mean_layer = aggregate_rows(
        combined_layer,
        key_fields=["task", "layer", "head", "selector", "multiplier"],
        sample_id="mean",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    by_sample_overall_path = args.output_dir / "full_selector_probe_overall_with_native6_by_sample.csv"
    overall_path = args.output_dir / "full_selector_probe_overall_with_native6.csv"
    by_sample_layer_path = args.output_dir / "full_selector_probe_layer_head_mass_with_native6_by_sample.csv"
    layer_path = args.output_dir / "full_selector_probe_layer_head_mass_with_native6.csv"
    pivot_path = args.output_dir / "full_selector_probe_layer_head_total_mass_pivot_with_native6.csv"
    md_path = args.output_dir / "full_selector_probe_summary_with_native6.md"

    write_csv(by_sample_overall_path, combined_overall, OUTPUT_FIELDS)
    write_csv(overall_path, mean_overall, OUTPUT_FIELDS)
    write_csv(by_sample_layer_path, combined_layer, LAYER_FIELDS)
    write_csv(layer_path, mean_layer, LAYER_FIELDS)
    pivot_rows = make_pivot(mean_layer)
    pivot_heads = sorted({key for row in pivot_rows for key in row if key.startswith("head_")})
    write_csv(
        pivot_path,
        pivot_rows,
        ["task", "sample_id", "selector", "multiplier", "layer", *pivot_heads],
    )

    with md_path.open("w", encoding="utf-8") as f:
        f.write("# Full Selector Probe Summary With Native6\n\n")
        f.write(
            "Full_Flash_Attn produced the generation. All selectors are analysis-only.\n\n"
        )
        f.write(
            "| selector | records | ref_k | cand_k | sink4_mass | non_sink_prompt_mass | gen_mass | total_mass | recall | top1_miss_ex_sink |\n"
        )
        f.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in mean_overall:
            f.write(
                "| {selector} | {records} | {ref_k} | {cand_k} | {sink} | {non_sink} | {gen} | {total} | {recall} | {top1} |\n".format(
                    selector=row.get("selector", ""),
                    records=row.get("records", ""),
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
        f.write(f"- Mean overall CSV: `{overall_path.name}`\n")
        f.write(f"- Per-sample overall CSV: `{by_sample_overall_path.name}`\n")
        f.write(f"- Mean per-layer/head CSV: `{layer_path.name}`\n")
        f.write(f"- Per-sample per-layer/head CSV: `{by_sample_layer_path.name}`\n")
        f.write(f"- Mean total-mass pivot: `{pivot_path.name}`\n")
        f.write(
            "\nFor native6 rows, `ref_k` is the exact prompt-side reference with the same "
            "prompt visible count as that selector. `top1_miss_ex_sink` is measured on "
            "the non-sink prompt region.\n"
        )

    print(f"wrote {by_sample_overall_path}")
    print(f"wrote {overall_path}")
    print(f"wrote {by_sample_layer_path}")
    print(f"wrote {layer_path}")
    print(f"wrote {pivot_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
