#!/usr/bin/env python3
"""Validate and merge the Phase2-C27 38-sample transition-matched rerun."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


DIFFERENCE_CLASSES = {
    "signexp_sparse_retro_dense",
    "signexp_sparse_retro_dense_then_sparse",
}
EXPECTED_COUNTS = {
    "2wikimqa": 1,
    "multi_news": 32,
    "vcsum": 2,
    "lcc": 3,
}
EXPECTED_TOTAL_DATASET_ROWS = {
    "qasper": 200,
    "multifieldqa_en": 150,
    "narrativeqa": 200,
    "hotpotqa": 200,
    "2wikimqa": 200,
    "musique": 200,
    "dureader": 200,
    "gov_report": 200,
    "qmsum": 200,
    "multi_news": 200,
    "vcsum": 200,
    "trec": 200,
    "triviaqa": 200,
    "samsum": 200,
    "lsht": 200,
    "passage_count": 200,
    "passage_retrieval_en": 200,
    "passage_retrieval_zh": 200,
    "lcc": 500,
    "repobench-p": 500,
}
EXPECTED_TOTAL_ROWS = sum(EXPECTED_TOTAL_DATASET_ROWS.values())
SPARSE_KV_THRESHOLD = 1093


def fail(message: str) -> None:
    raise RuntimeError(message)


def utc_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: Iterable[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if not rows:
            fail(f"cannot infer CSV columns for empty output: {path}")
        fieldnames = rows[0].keys()
    columns = list(fieldnames)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prediction_hash(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                fail(f"invalid JSONL at {path}:{line_number}: {exc}")
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            json.dump(row, handle, ensure_ascii=False)
            handle.write("\n")


def load_manifest(audit_csv: Path) -> list[dict[str, Any]]:
    rows = []
    for source in read_csv(audit_csv):
        if source.get("comparison_class") not in DIFFERENCE_CLASSES:
            continue
        row: dict[str, Any] = dict(source)
        for key in (
            "sample_id",
            "prompt_tokens",
            "max_new_tokens",
            "retro_tokens_needed_to_sparse",
        ):
            row[key] = int(source[key])
        rows.append(row)

    counts = Counter(str(row["dataset"]) for row in rows)
    if len(rows) != 38:
        fail(f"expected 38 difference samples, found {len(rows)}")
    if dict(counts) != EXPECTED_COUNTS:
        fail(f"unexpected sample distribution: {dict(counts)} != {EXPECTED_COUNTS}")
    identities = [(str(row["dataset"]), int(row["sample_id"])) for row in rows]
    if len(set(identities)) != len(identities):
        fail("duplicate (dataset, sample_id) in manifest")
    return rows


def extract_budget_function(source_path: Path):
    source = source_path.read_text(encoding="utf-8")
    required_call = "return full_decode_attn(query_states, key_states, value_states, layer_idx, full_attn_cache)"
    if required_call not in source:
        fail("actual SignExp fallback no longer calls full_decode_attn")
    if "retro_default_budget_match" not in source:
        fail("retro_default_budget_match is missing from SignExp implementation")

    tree = ast.parse(source, filename=str(source_path))
    wanted_assignments = {
        "RETRO_STATIC_START",
        "RETRO_STATIC_END",
        "RETRO_STATIC_TOTAL",
        "RETRO_UPDATE_SEGMENT",
        "RETRO_AVG_CLUSTER_SIZE",
    }
    wanted_functions = {
        "_retro_retrieval_budget_tokens",
        "_retro_update_retrieval_budget_tokens",
        "_retro_default_budget_components",
    }
    selected: list[ast.stmt] = [ast.Import(names=[ast.alias(name="math")])]
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets: list[str] = []
            if isinstance(node, ast.Assign):
                targets = [target.id for target in node.targets if isinstance(target, ast.Name)]
            elif isinstance(node.target, ast.Name):
                targets = [node.target.id]
            if any(name in wanted_assignments for name in targets):
                selected.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in wanted_functions:
            selected.append(node)

    namespace: dict[str, Any] = {}
    module = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, str(source_path), "exec"), namespace)
    function = namespace.get("_retro_default_budget_components")
    if not callable(function):
        fail("could not extract _retro_default_budget_components from actual source")
    return function, source


def verify_boundary(args: argparse.Namespace) -> None:
    runner = Path(args.runner).resolve()
    reports = Path(args.reports_dir).resolve()
    tables = reports / "results_tables"
    manifest = load_manifest(Path(args.audit_csv).resolve())
    source_path = runner / "attn_hub" / "signexpglobal_attn.py"
    budget_function, source = extract_budget_function(source_path)

    gate_rows: list[dict[str, Any]] = []
    for row in manifest:
        prompt_tokens = int(row["prompt_tokens"])
        before = budget_function(prompt_tokens, 1092, 0.018)
        after = budget_function(prompt_tokens, 1093, 0.018)
        passed = bool(before["is_full_fallback"]) and not bool(after["is_full_fallback"])
        gate_rows.append(
            {
                "dataset": row["dataset"],
                "sample_id": row["sample_id"],
                "prompt_tokens": prompt_tokens,
                "kv_len_1092_full": bool(before["is_full_fallback"]),
                "kv_len_1093_sparse": not bool(after["is_full_fallback"]),
                "gate_pass": passed,
            }
        )
    if not all(bool(row["gate_pass"]) for row in gate_rows):
        fail("one or more transition boundary checks failed")

    manifest_output = []
    for row in manifest:
        manifest_output.append(
            {
                "dataset": row["dataset"],
                "sample_id": row["sample_id"],
                "prompt_tokens": row["prompt_tokens"],
                "max_new_tokens": row["max_new_tokens"],
                "comparison_class": row["comparison_class"],
                "tokens_needed_to_sparse": row["retro_tokens_needed_to_sparse"],
            }
        )
    write_csv(tables / "phase2c27_38sample_manifest.csv", manifest_output)
    write_csv(tables / "phase2c27_boundary_gate.csv", gate_rows)
    write_json(
        reports / "BOUNDARY_GATE_PHASE2C27.json",
        {
            "boundary_gate_pass": True,
            "checked_samples": len(gate_rows),
            "source": str(source_path),
            "source_sha256": sha256_bytes(source.encode("utf-8")),
            "full_decode_call_present": True,
            "kv_len_1092_is_full": True,
            "kv_len_1093_is_sparse": True,
            "checked_at": utc_now(),
        },
    )
    print("boundary gate passed for 38 samples")


def prediction_file(root: Path, model: str, method: str, task: str) -> Path:
    return root / "pred" / model / method / f"{task}.jsonl"


def check_reproduction(args: argparse.Namespace) -> None:
    old_path = prediction_file(Path(args.old_root), args.model, args.method, args.task)
    repro_path = prediction_file(Path(args.repro_root), args.model, args.method, args.task)
    old_rows = read_jsonl(old_path)
    repro_rows = read_jsonl(repro_path)
    sample_id = int(args.sample_id)
    if sample_id < 0 or sample_id >= len(old_rows):
        fail(f"historical sample_id out of range: {sample_id}")
    if len(repro_rows) != 1:
        fail(f"reproduction gate expected one row, got {len(repro_rows)}")
    reproduced_id = int(repro_rows[0].get("sample_id", -1))
    same_prediction = old_rows[sample_id].get("pred") == repro_rows[0].get("pred")
    passed = reproduced_id == sample_id and same_prediction
    reports = Path(args.reports_dir)
    payload = {
        "reference_reproduction_gate_pass": passed,
        "task": args.task,
        "sample_id": sample_id,
        "reproduced_sample_id": reproduced_id,
        "same_prediction": same_prediction,
        "old_prediction_sha256": prediction_hash(str(old_rows[sample_id].get("pred", ""))),
        "new_prediction_sha256": prediction_hash(str(repro_rows[0].get("pred", ""))),
        "checked_at": utc_now(),
    }
    write_json(reports / "REPRODUCTION_GATE_PHASE2C27.json", payload)
    (reports / "PHASE2C27_REPRODUCTION_GATE_zh.md").write_text(
        "# Phase2-C27 历史复现 Gate\n\n"
        f"- task/sample: `{args.task}:{sample_id}`\n"
        f"- sample_id 对齐: `{reproduced_id == sample_id}`\n"
        f"- prediction 逐字符一致: `{same_prediction}`\n"
        f"- gate_pass: `{passed}`\n",
        encoding="utf-8",
    )
    if not passed:
        fail("historical prediction reproduction gate failed")
    print("historical reproduction gate passed")


def load_longbench_eval(runner: Path):
    longbench_dir = runner / "benchmark" / "longbench"
    eval_path = longbench_dir / "eval.py"
    sys.path.insert(0, str(longbench_dir))
    spec = importlib.util.spec_from_file_location("phase2c27_longbench_eval", eval_path)
    if spec is None or spec.loader is None:
        fail(f"cannot import LongBench eval module: {eval_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample_score(eval_module: Any, dataset: str, row: dict[str, Any]) -> float:
    prediction = str(row["pred"])
    if dataset in {"trec", "triviaqa", "samsum", "lsht"}:
        prediction = prediction.lstrip("\n").split("\n")[0]
    best = 0.0
    for ground_truth in row["answers"]:
        best = max(
            best,
            float(eval_module.dataset2metric[dataset](
                prediction,
                ground_truth,
                all_classes=row.get("all_classes"),
            )),
        )
    return round(100.0 * best, 6)


def dataset_score(eval_module: Any, dataset: str, rows: list[dict[str, Any]]) -> float:
    predictions = [str(row["pred"]) for row in rows]
    answers = [row["answers"] for row in rows]
    all_classes = rows[-1].get("all_classes") if rows else None
    return float(eval_module.scorer(dataset, predictions, answers, all_classes))


def validate_partial_predictions(
    manifest: list[dict[str, Any]],
    partial_root: Path,
    model: str,
    method: str,
) -> dict[tuple[str, int], dict[str, Any]]:
    expected_by_task: dict[str, list[int]] = {}
    for row in manifest:
        expected_by_task.setdefault(str(row["dataset"]), []).append(int(row["sample_id"]))

    found: dict[tuple[str, int], dict[str, Any]] = {}
    for task, expected_ids in expected_by_task.items():
        path = prediction_file(partial_root, model, method, task)
        rows = read_jsonl(path)
        actual_ids = [int(row.get("sample_id", -1)) for row in rows]
        if actual_ids != expected_ids:
            fail(f"partial prediction ids mismatch for {task}: {actual_ids} != {expected_ids}")
        for row in rows:
            sample_id = int(row["sample_id"])
            if row.get("stop_on_eos") is not True or row.get("ignore_eos") is not False:
                fail(f"EOS policy mismatch for {task}:{sample_id}")
            if row.get("generated_new_tokens") is None or not row.get("generation_stop_reason"):
                fail(f"missing generation metadata for {task}:{sample_id}")
            found[(task, sample_id)] = row
    if len(found) != 38:
        fail(f"expected 38 validated partial predictions, got {len(found)}")
    return found


def run_eval(
    runner: Path,
    python_bin: str,
    merged_root: Path,
    model: str,
    method: str,
    log_path: Path,
) -> dict[str, float]:
    longbench_dir = runner / "benchmark" / "longbench"
    env = dict(os.environ)
    env["RETRO_LONGBENCH_RESULT_ROOT"] = str(merged_root)
    command = [
        python_bin,
        "-u",
        "eval.py",
        "--model",
        model,
        "--attn_type",
        method,
    ]
    process = subprocess.run(
        command,
        cwd=longbench_dir,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(process.stdout, encoding="utf-8")
    if process.returncode != 0:
        fail(f"LongBench eval.py failed; see {log_path}")
    result_path = merged_root / "pred" / model / method / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    missing = set(EXPECTED_TOTAL_DATASET_ROWS) - set(result)
    if missing:
        fail(f"eval result is missing datasets: {sorted(missing)}")
    return {name: float(value) for name, value in result.items()}


def update_20task_table(
    reference_table: Path,
    scores: dict[str, float],
    output_path: Path,
) -> tuple[dict[str, str], dict[str, Any]]:
    rows = read_csv(reference_table)
    if not rows:
        fail(f"empty reference table: {reference_table}")
    method_key = "Method" if "Method" in rows[0] else "method"
    old_candidates = [row for row in rows if row.get(method_key) == "Native SignExpGlobalSink4CompOptimized"]
    if len(old_candidates) != 1:
        fail("could not locate exactly one historical SignExp row in reference table")
    old_row = old_candidates[0]
    new_row: dict[str, Any] = dict(old_row)
    new_row[method_key] = "Native SignExpGlobalSink4CompOptimized (Retro transition matched)"
    for dataset in EXPECTED_TOTAL_DATASET_ROWS:
        new_row[dataset] = f"{scores[dataset]:.2f}"
    average_key = "Average" if "Average" in new_row else "average"
    new_row[average_key] = f"{sum(scores[name] for name in EXPECTED_TOTAL_DATASET_ROWS) / 20.0:.2f}"

    output_rows: list[dict[str, Any]] = []
    for row in rows:
        output_rows.append(row)
        if row is old_row:
            output_rows.append(new_row)
    write_csv(output_path, output_rows, fieldnames=rows[0].keys())
    return old_row, new_row


def finalize(args: argparse.Namespace) -> None:
    runner = Path(args.runner).resolve()
    reports = Path(args.reports_dir).resolve()
    tables = reports / "results_tables"
    audit_csv = Path(args.audit_csv).resolve()
    old_root = Path(args.old_root).resolve()
    partial_root = Path(args.partial_root).resolve()
    merged_root = Path(args.merged_root).resolve()
    reference_table = Path(args.reference_table).resolve()

    boundary_gate = json.loads((reports / "BOUNDARY_GATE_PHASE2C27.json").read_text(encoding="utf-8"))
    reproduction_gate = json.loads((reports / "REPRODUCTION_GATE_PHASE2C27.json").read_text(encoding="utf-8"))
    if not boundary_gate.get("boundary_gate_pass"):
        fail("boundary gate is not passing")
    if not reproduction_gate.get("reference_reproduction_gate_pass"):
        fail("reproduction gate is not passing")

    manifest = load_manifest(audit_csv)
    new_by_identity = validate_partial_predictions(manifest, partial_root, args.model, args.method)
    eval_module = load_longbench_eval(runner)

    old_method_dir = old_root / "pred" / args.model / args.method
    merged_method_dir = merged_root / "pred" / args.model / args.method
    if merged_method_dir.exists():
        shutil.rmtree(merged_method_dir)
    merged_method_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(old_method_dir, merged_method_dir)
    result_path = merged_method_dir / "result.json"
    if result_path.exists():
        result_path.unlink()

    manifest_by_task: dict[str, list[dict[str, Any]]] = {}
    for row in manifest:
        manifest_by_task.setdefault(str(row["dataset"]), []).append(row)

    delta_rows: list[dict[str, Any]] = []
    transition_rows: list[dict[str, Any]] = []
    historical_scores: dict[str, float] = {}
    patched_count = 0
    untouched_count = 0
    for dataset, expected_count in EXPECTED_TOTAL_DATASET_ROWS.items():
        old_path = prediction_file(old_root, args.model, args.method, dataset)
        merged_path = prediction_file(merged_root, args.model, args.method, dataset)
        old_rows = read_jsonl(old_path)
        if len(old_rows) != expected_count:
            fail(f"historical row count mismatch for {dataset}: {len(old_rows)} != {expected_count}")
        historical_scores[dataset] = dataset_score(eval_module, dataset, old_rows)

        target_ids = {int(row["sample_id"]) for row in manifest_by_task.get(dataset, [])}
        merged_rows: list[dict[str, Any]] = []
        for sample_id, old_row in enumerate(old_rows):
            identity = (dataset, sample_id)
            if sample_id not in target_ids:
                merged_rows.append(old_row)
                untouched_count += 1
                continue

            new_row = new_by_identity[identity]
            if new_row.get("answers") != old_row.get("answers"):
                fail(f"answer mismatch while patching {dataset}:{sample_id}")
            merged_rows.append(new_row)
            patched_count += 1

            manifest_row = next(row for row in manifest_by_task[dataset] if int(row["sample_id"]) == sample_id)
            prompt_tokens = int(manifest_row["prompt_tokens"])
            generated = int(new_row["generated_new_tokens"])
            stop_reason = str(new_row["generation_stop_reason"])
            consumed = generated if stop_reason == "eos" else max(generated - 1, 0)
            max_decode_kv_len = prompt_tokens + consumed
            transitioned = max_decode_kv_len >= SPARSE_KV_THRESHOLD
            eos_before_sparse = stop_reason == "eos" and not transitioned
            old_score = sample_score(eval_module, dataset, old_row)
            new_score = sample_score(eval_module, dataset, new_row)
            delta_rows.append(
                {
                    "dataset": dataset,
                    "sample_id": sample_id,
                    "prompt_tokens": prompt_tokens,
                    "old_score": f"{old_score:.6f}",
                    "new_score": f"{new_score:.6f}",
                    "score_delta": f"{new_score - old_score:.6f}",
                    "prediction_changed": old_row.get("pred") != new_row.get("pred"),
                    "old_prediction_sha256": prediction_hash(str(old_row.get("pred", ""))),
                    "new_prediction_sha256": prediction_hash(str(new_row.get("pred", ""))),
                    "old_prediction_chars": len(str(old_row.get("pred", ""))),
                    "new_prediction_chars": len(str(new_row.get("pred", ""))),
                    "generated_new_tokens": generated,
                    "generation_stop_reason": stop_reason,
                    "eos_observed": bool(new_row.get("eos_observed")),
                }
            )
            transition_rows.append(
                {
                    "dataset": dataset,
                    "sample_id": sample_id,
                    "prompt_tokens": prompt_tokens,
                    "tokens_needed_to_sparse": int(manifest_row["retro_tokens_needed_to_sparse"]),
                    "generated_new_tokens": generated,
                    "max_consumed_generated_tokens": consumed,
                    "max_decode_kv_len": max_decode_kv_len,
                    "transitioned_to_sparse": transitioned,
                    "generation_stop_reason": stop_reason,
                    "eos_observed": bool(new_row.get("eos_observed")),
                    "eos_before_sparse": eos_before_sparse,
                }
            )
        write_jsonl(merged_path, merged_rows)
        if sha256_file(old_path) == sha256_file(merged_path) and target_ids:
            fail(f"patched dataset unexpectedly remained byte-identical: {dataset}")

    if patched_count != 38 or untouched_count != EXPECTED_TOTAL_ROWS - 38:
        fail(f"patch count mismatch: patched={patched_count}, untouched={untouched_count}")

    scores = run_eval(
        runner,
        args.python_bin,
        merged_root,
        args.model,
        args.method,
        reports.parent / "logs" / "eval.log",
    )
    old_table_row, new_table_row = update_20task_table(
        reference_table,
        scores,
        tables / "phase2c27_bf16_20task_table_transition_matched.csv",
    )

    for dataset, historical_score in historical_scores.items():
        table_score = float(old_table_row[dataset])
        if historical_score != table_score:
            fail(
                f"historical source/table mismatch for {dataset}: "
                f"prediction score={historical_score:.2f}, table score={table_score:.2f}"
            )

    average_key = "Average" if "Average" in old_table_row else "average"
    comparison_rows: list[dict[str, Any]] = []
    for dataset in EXPECTED_TOTAL_DATASET_ROWS:
        old_value = float(old_table_row[dataset])
        new_value = scores[dataset]
        comparison_rows.append(
            {
                "dataset": dataset,
                "historical_score": f"{old_value:.2f}",
                "transition_matched_score": f"{new_value:.2f}",
                "delta": f"{new_value - old_value:.2f}",
                "rerun_sample_count": len(manifest_by_task.get(dataset, [])),
            }
        )
    old_average = float(old_table_row[average_key])
    new_average = float(new_table_row[average_key])
    comparison_rows.append(
        {
            "dataset": "Average",
            "historical_score": f"{old_average:.2f}",
            "transition_matched_score": f"{new_average:.2f}",
            "delta": f"{new_average - old_average:.2f}",
            "rerun_sample_count": 38,
        }
    )

    write_csv(tables / "phase2c27_38sample_prediction_delta.csv", delta_rows)
    write_csv(tables / "phase2c27_transition_summary.csv", transition_rows)
    write_csv(tables / "phase2c27_20task_old_vs_new.csv", comparison_rows)

    provenance_rows = []
    provenance_paths = [
        runner / "attn_hub" / "signexpglobal_attn.py",
        runner / "benchmark" / "longbench" / "pred.py",
        runner / "benchmark" / "longbench" / "eval.py",
        runner / "benchmark" / "longbench" / "metrics.py",
        runner / "config" / "config.py",
        runner / "model_hub" / "LLM.py",
        audit_csv,
        reference_table,
    ]
    for path in provenance_paths:
        provenance_rows.append(
            {
                "path": str(path),
                "exists": path.exists(),
                "sha256": sha256_file(path) if path.is_file() else "",
                "role": "runner_or_input",
            }
        )
    provenance_rows.append(
        {
            "path": str(old_method_dir),
            "exists": old_method_dir.is_dir(),
            "sha256": "",
            "role": "read_only_historical_prediction_root",
        }
    )
    write_csv(tables / "phase2c27_provenance.csv", provenance_rows)

    transition_counter = Counter(
        "sparse" if bool(row["transitioned_to_sparse"]) else "dense_only"
        for row in transition_rows
    )
    stop_counter = Counter(str(row["generation_stop_reason"]) for row in transition_rows)
    eos_before_sparse_count = sum(bool(row["eos_before_sparse"]) for row in transition_rows)
    changed_count = sum(bool(row["prediction_changed"]) for row in delta_rows)
    score_changed_count = sum(abs(float(row["score_delta"])) > 1e-12 for row in delta_rows)

    run_state = {
        "run_id": "phase2c27_retro_transition_matched_38sample_patch_20260722",
        "status": "complete",
        "boundary_gate_pass": True,
        "reference_reproduction_gate_pass": True,
        "partial_prediction_count": len(new_by_identity),
        "patched_prediction_count": patched_count,
        "untouched_prediction_count": untouched_count,
        "all_20_dataset_counts_match": True,
        "stop_on_eos_all_rows": True,
        "eval_completed": True,
        "historical_outputs_untouched": True,
        "transitioned_to_sparse_count": transition_counter["sparse"],
        "dense_only_count": transition_counter["dense_only"],
        "eos_before_sparse_count": eos_before_sparse_count,
        "prediction_changed_count": changed_count,
        "sample_score_changed_count": score_changed_count,
        "historical_average": old_average,
        "transition_matched_average": new_average,
        "average_delta": round(new_average - old_average, 6),
        "stop_reason_counts": dict(stop_counter),
        "completed_at": utc_now(),
    }
    write_json(reports / "RUN_STATE_PHASE2C27.json", run_state)

    transition_report = [
        "# Phase2-C27 Transition 与 EOS 审计",
        "",
        f"- 38 条中实际进入 sparse：`{transition_counter['sparse']}`",
        f"- 全程保持 full decode：`{transition_counter['dense_only']}`",
        f"- EOS 早于 sparse 边界：`{eos_before_sparse_count}`",
        f"- stop reason：`{dict(stop_counter)}`",
        "",
        "逐样本记录见 `results_tables/phase2c27_transition_summary.csv`。",
    ]
    (reports / "PHASE2C27_TRANSITION_AND_EOS_AUDIT_zh.md").write_text(
        "\n".join(transition_report) + "\n",
        encoding="utf-8",
    )

    final_report = [
        "# Phase2-C27 最终报告",
        "",
        "## 完成状态",
        "",
        "- boundary gate：`pass`",
        "- 历史 prediction 复现 gate：`pass`",
        f"- 定点重跑/替换：`{patched_count}/38`",
        f"- 未改动历史行：`{untouched_count}`",
        "- 20 数据集重新评分：`complete`",
        "",
        "## 结果",
        "",
        f"- 历史 SignExp 20-task Average：`{old_average:.2f}`",
        f"- Retro transition-matched Average：`{new_average:.2f}`",
        f"- Average delta：`{new_average - old_average:+.2f}`",
        f"- prediction 发生变化：`{changed_count}/38`",
        f"- 单样本 score 发生变化：`{score_changed_count}/38`",
        f"- 实际进入 sparse：`{transition_counter['sparse']}/38`",
        f"- EOS 早于 sparse：`{eos_before_sparse_count}/38`",
        "",
        "完整 20-task 对照见 `results_tables/phase2c27_20task_old_vs_new.csv`。",
        "更新主表见 `results_tables/phase2c27_bf16_20task_table_transition_matched.csv`。",
    ]
    (reports / "PHASE2C27_FINAL_REPORT_zh.md").write_text(
        "\n".join(final_report) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(run_state, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    boundary = subparsers.add_parser("verify-boundary")
    boundary.add_argument("--runner", required=True)
    boundary.add_argument("--audit-csv", required=True)
    boundary.add_argument("--reports-dir", required=True)
    boundary.set_defaults(func=verify_boundary)

    reproduction = subparsers.add_parser("check-reproduction")
    reproduction.add_argument("--old-root", required=True)
    reproduction.add_argument("--repro-root", required=True)
    reproduction.add_argument("--model", required=True)
    reproduction.add_argument("--method", required=True)
    reproduction.add_argument("--task", required=True)
    reproduction.add_argument("--sample-id", type=int, required=True)
    reproduction.add_argument("--reports-dir", required=True)
    reproduction.set_defaults(func=check_reproduction)

    finish = subparsers.add_parser("finalize")
    finish.add_argument("--runner", required=True)
    finish.add_argument("--python-bin", required=True)
    finish.add_argument("--audit-csv", required=True)
    finish.add_argument("--old-root", required=True)
    finish.add_argument("--partial-root", required=True)
    finish.add_argument("--merged-root", required=True)
    finish.add_argument("--reference-table", required=True)
    finish.add_argument("--model", required=True)
    finish.add_argument("--method", required=True)
    finish.add_argument("--reports-dir", required=True)
    finish.set_defaults(func=finalize)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
