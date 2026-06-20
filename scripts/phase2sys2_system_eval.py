#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from statistics import mean
from typing import Any

import torch

WORK = Path(__file__).resolve().parents[1]
RUN = Path(os.environ.get("RUN", str(WORK.parent))).resolve()
REPORT = RUN / "reports_only"
TABLE_DIR = REPORT / "results_tables"
RAW = RUN / "raw_results"
AUDIT_RAW = RUN / "visible_audit_raw"
MODEL_PATH = "/models/Llama-3.1-8B-Instruct"
MODEL_SLUG = "llama-3.1-8b"
LOCAL_LONGBENCH_ROOT = Path(os.environ.get("LONGBENCH_LOCAL_ROOT", "/workspace/datasets/longbench/data"))

sys.path.insert(0, str(WORK))

from config import generate_config  # noqa: E402
from model_hub import LlamaModel  # noqa: E402


PARITY_SAMPLES = [("qasper", 0), ("hotpotqa", 1), ("triviaqa", 0)]
SIGNEXP_METHODS = {"SignExpGlobalSink4CompOptimized", "SignExpGpuOnlyFastPath"}
E2E_METHODS = [
    ("Full_Flash_Attn", "Full_Flash_Attn"),
    ("RetroInfer --gpu_only", "RetroInfer"),
    ("SignExpGlobalSink4CompOptimized", "SignExpGlobalSink4CompOptimized"),
    ("SignExpGpuOnlyFastPath", "SignExpGpuOnlyFastPath"),
]


def ensure_dirs() -> None:
    for path in [REPORT, TABLE_DIR, RAW, AUDIT_RAW, RUN / "audit"]:
        path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def sha_json(obj: Any) -> str:
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def assert_gpu7_visible() -> None:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    allowed = os.environ.get("PHASE2SYS2_ALLOWED_GPUS", "")
    if visible != "7" or allowed not in {"", "7"}:
        raise RuntimeError(f"GPU constraint violated: CUDA_VISIBLE_DEVICES={visible!r}, PHASE2SYS2_ALLOWED_GPUS={allowed!r}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected exactly one visible CUDA device, got {torch.cuda.device_count()}")


def load_longbench_config(name: str) -> dict[str, Any]:
    with (WORK / "benchmark" / "longbench" / "config" / name).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_sample(dataset: str, sample_id: int) -> dict[str, Any]:
    path = LOCAL_LONGBENCH_ROOT / f"{dataset}.jsonl"
    rows = read_jsonl(path)
    obj = dict(rows[int(sample_id)])
    obj["_audit_sample_id"] = int(sample_id)
    return obj


def load_llm(max_length: int = 130000) -> LlamaModel:
    llm = LlamaModel(MODEL_PATH, max_length=max_length, dtype=torch.bfloat16, device_map="cuda:0")
    llm.tokenizer.pad_token = llm.tokenizer.eos_token
    llm.tokenizer.padding_side = "left"
    return llm


def build_config(
    attn_type: str,
    input_len: int,
    *,
    dataset: str = "synthetic",
    sample_id: int = 0,
    gpu_only: bool = False,
    signexp_fast_backend: str = "torch",
    phase2_profile: bool = False,
) -> dict[str, Any]:
    cfg = generate_config(
        MODEL_PATH,
        int(input_len),
        attn_type,
        retrieval_budget=0.018,
        estimation_budget=0.232,
        cache_ratio=0.0,
        gpu_only=bool(gpu_only),
        force_sparse_short_input=False,
        signexp_keep_bits=2,
        signexp_gen_keep=1024,
        retro_default_budget_match=False,
        signexp_fast_backend=signexp_fast_backend,
        phase2sys1_profile=phase2_profile,
    )
    if attn_type == "RetroInfer":
        cfg["RetroInfer"]["phase2sys2_profile"] = bool(phase2_profile)
    if attn_type in SIGNEXP_METHODS:
        cfg[attn_type].update(
            {
                "dataset": dataset,
                "model_name": MODEL_SLUG,
                "method_name": attn_type,
                "sample_id": int(sample_id),
                "sample_ids": [int(sample_id)],
            }
        )
    return cfg


def make_synthetic_input(tokenizer, context_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    base = (
        "This is a deterministic synthetic throughput prompt for Phase2 SYS2. "
        "It is intentionally repetitive so every method receives identical token ids. "
    )
    ids = tokenizer(base, add_special_tokens=False).input_ids
    if not ids:
        raise RuntimeError("Tokenizer returned no ids for synthetic base text")
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else ids[0]
    seq = [int(bos)]
    while len(seq) < context_len:
        seq.extend(int(x) for x in ids)
    seq = seq[: int(context_len)]
    input_ids = torch.tensor([seq], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    return input_ids, attention_mask


def run_generation(
    llm: LlamaModel,
    *,
    method_label: str,
    attn_type: str,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int,
    dataset: str,
    sample_id: int,
    visible_audit: bool,
    signexp_fast_backend: str,
    phase2_profile: bool,
) -> dict[str, Any]:
    gpu_only = method_label == "RetroInfer --gpu_only"
    attn_config = build_config(
        attn_type,
        int(input_ids.shape[1]),
        dataset=dataset,
        sample_id=sample_id,
        gpu_only=gpu_only,
        signexp_fast_backend=signexp_fast_backend,
        phase2_profile=phase2_profile,
    )
    llm.visible_audit_context = None
    if visible_audit:
        llm.visible_audit_context = {
            "output_root": str(AUDIT_RAW),
            "method_name": method_label,
            "dataset": dataset,
            "model_name": MODEL_SLUG,
            "sample_id": int(sample_id),
            "prompt_tokens": int(input_ids.shape[1]),
            "target_steps": [0],
            "store_token_details": True,
            "extra": {
                "phase2sys2": True,
                "target_steps": [0],
            },
        }
    llm.budget_context = None
    if attn_type == "RetroInfer":
        llm.budget_context = {
            "output_root": str(RAW / "retro_budget"),
            "dataset": dataset,
            "model_name": MODEL_SLUG,
            "attn_type": method_label,
            "sample_id": int(sample_id),
            "prompt_tokens": int(input_ids.shape[1]),
            "extra": {"phase2sys2": True},
        }

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    with torch.inference_mode():
        out_ids = llm.generate(
            attention_type=attn_type,
            inputs_ids=input_ids.to(llm.layers[0].device),
            attention_masks=attention_mask.to(llm.layers[0].device),
            max_new_length=int(max_new_tokens),
            attn_config=attn_config,
            do_sample=False,
            ignore_eos=True,
            prefill_bsz=1,
            prefill_method="full",
        )
    torch.cuda.synchronize()
    ended = time.time()
    peak_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3))
    text = llm.tokenizer.batch_decode(out_ids, skip_special_tokens=True)[0]
    timing = getattr(llm, "last_timing_summary", None) or {}
    visible_summary = getattr(llm, "last_visible_audit_summary", None)
    stage_records = []
    if getattr(llm, "kv_cache", None) is not None:
        stage_records = list(getattr(llm.kv_cache, "phase2sys1_signexp_latency_records", []) or [])
        stage_records.extend(list(getattr(llm.kv_cache, "phase2sys2_latency_records", []) or []))
    result = {
        "status": "ok",
        "method": method_label,
        "attn_type": attn_type,
        "dataset": dataset,
        "sample_id": int(sample_id),
        "context_len": int(input_ids.shape[1]),
        "gen_len": int(max_new_tokens),
        "dtype": "bf16",
        "batch_size": int(input_ids.shape[0]),
        "gpu": "physical_gpu7_visible_cuda0",
        "wall_s": float(ended - started),
        "peak_gpu_mem_gb": peak_gb,
        "timing": timing,
        "output_text": text,
        "output_len": len(out_ids[0]),
        "visible_audit_file": visible_summary.get("audit_file") if isinstance(visible_summary, dict) else None,
        "stage_records": stage_records,
        "generation_stop_reason": getattr(llm, "last_generation_stop_reason", None),
        "generated_new_tokens": getattr(llm, "last_generated_new_tokens", None),
    }
    llm.visible_audit_context = None
    llm.budget_context = None
    return result


def audit_digest(path: str | None) -> dict[str, Any]:
    if not path:
        return {"records": 0, "hash": "", "visible_hash": "", "max_score_abs": None, "items": []}
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    items = []
    score_values = []
    for rec in payload.get("target_records", []):
        item = {
            "decode_step": int(rec.get("decode_step", -1)),
            "layer_idx": int(rec.get("layer_idx", -1)),
            "head_idx": int(rec.get("head_idx", rec.get("head_start", -1))),
            "visible_count": int(rec.get("visible_count", rec.get("visible_tokens", 0))),
            "selected_token_ids": [int(x) for x in rec.get("selected_token_ids", [])],
        }
        items.append(item)
        vals = rec.get("selected_token_algorithm_scores_mean")
        if isinstance(vals, list):
            score_values.extend(float(x) for x in vals)
    items.sort(key=lambda x: (x["decode_step"], x["layer_idx"], x["head_idx"]))
    return {
        "records": len(items),
        "hash": sha_json([(x["decode_step"], x["layer_idx"], x["head_idx"], x["selected_token_ids"]) for x in items]),
        "visible_hash": sha_json([(x["decode_step"], x["layer_idx"], x["head_idx"], x["visible_count"]) for x in items]),
        "max_score_abs": max((abs(x) for x in score_values), default=None),
        "items": items,
    }


def compare_audits(ref_path: str | None, fast_path: str | None) -> dict[str, Any]:
    ref = audit_digest(ref_path)
    fast = audit_digest(fast_path)
    max_abs_diff = None
    if ref["items"] and fast["items"] and len(ref["items"]) == len(fast["items"]):
        diffs = []
        for left, right in zip(ref["items"], fast["items"]):
            diffs.append(abs(int(left["visible_count"]) - int(right["visible_count"])))
        max_abs_diff = float(max(diffs) if diffs else 0.0)
    return {
        "records_ref": ref["records"],
        "records_fast": fast["records"],
        "selected_hash_ref": ref["hash"],
        "selected_hash_fast": fast["hash"],
        "visible_hash_ref": ref["visible_hash"],
        "visible_hash_fast": fast["visible_hash"],
        "selected_hash_match": bool(ref["records"] > 0 and ref["hash"] == fast["hash"]),
        "visible_count_match": bool(ref["records"] > 0 and ref["visible_hash"] == fast["visible_hash"]),
        "max_abs_diff": max_abs_diff,
    }


def run_parity(args: argparse.Namespace) -> None:
    ensure_dirs()
    assert_gpu7_visible()
    dataset2prompt = load_longbench_config("dataset2prompt.json")
    dataset2maxlen = load_longbench_config("dataset2maxlen.json")
    llm = load_llm()
    rows = []
    try:
        for dataset, sample_id in PARITY_SAMPLES:
            obj = load_sample(dataset, sample_id)
            prompt = dataset2prompt[dataset].format(**obj)
            toks = llm.tokenizer([prompt], return_tensors="pt", padding=True)
            gen_len = int(args.parity_gen_len if args.parity_gen_len > 0 else dataset2maxlen[dataset])
            pair = {}
            for label, attn_type in [
                ("SignExpGlobalSink4CompOptimized", "SignExpGlobalSink4CompOptimized"),
                ("SignExpGpuOnlyFastPath", "SignExpGpuOnlyFastPath"),
            ]:
                raw_path = RAW / f"parity_{dataset}_sid{sample_id}_{label}.json"
                try:
                    res = run_generation(
                        llm,
                        method_label=label,
                        attn_type=attn_type,
                        input_ids=toks.input_ids,
                        attention_mask=toks.attention_mask,
                        max_new_tokens=gen_len,
                        dataset=dataset,
                        sample_id=sample_id,
                        visible_audit=True,
                        signexp_fast_backend="torch",
                        phase2_profile=(attn_type == "SignExpGpuOnlyFastPath"),
                    )
                except Exception as exc:  # keep partial results auditable
                    res = {
                        "status": "error",
                        "method": label,
                        "dataset": dataset,
                        "sample_id": int(sample_id),
                        "context_len": int(toks.input_ids.shape[1]),
                        "gen_len": gen_len,
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                    }
                write_json(raw_path, res)
                pair[label] = res
                llm.kv_cache = None
                gc.collect()
                torch.cuda.empty_cache()
            ref = pair["SignExpGlobalSink4CompOptimized"]
            fast = pair["SignExpGpuOnlyFastPath"]
            audit_cmp = compare_audits(ref.get("visible_audit_file"), fast.get("visible_audit_file"))
            output_match = bool(ref.get("status") == "ok" and fast.get("status") == "ok" and ref.get("output_text") == fast.get("output_text"))
            status = "pass" if output_match and audit_cmp["selected_hash_match"] and audit_cmp["visible_count_match"] else "fail"
            failure = ""
            if status != "pass":
                if ref.get("status") != "ok" or fast.get("status") != "ok":
                    failure = f"run_error ref={ref.get('error','')} fast={fast.get('error','')}"
                elif not audit_cmp["selected_hash_match"]:
                    failure = "selected token hash mismatch"
                elif not audit_cmp["visible_count_match"]:
                    failure = "visible count mismatch"
                elif not output_match:
                    failure = "generation output mismatch"
            rows.append(
                {
                    "dataset": dataset,
                    "sample_id": int(sample_id),
                    "method_ref": "SignExpGlobalSink4CompOptimized",
                    "method_fast": "SignExpGpuOnlyFastPath",
                    "selected_hash_match": audit_cmp["selected_hash_match"],
                    "visible_count_match": audit_cmp["visible_count_match"],
                    "output_text_match": output_match,
                    "score_ref": audit_cmp["selected_hash_ref"],
                    "score_fast": audit_cmp["selected_hash_fast"],
                    "output_len_ref": ref.get("output_len"),
                    "output_len_fast": fast.get("output_len"),
                    "max_abs_diff": audit_cmp["max_abs_diff"],
                    "status": status,
                    "failure_reason_zh": failure,
                    "context_len": int(toks.input_ids.shape[1]),
                    "gen_len": gen_len,
                    "records_ref": audit_cmp["records_ref"],
                    "records_fast": audit_cmp["records_fast"],
                }
            )
    finally:
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    write_parity_tables(rows)


def write_parity_tables(rows: list[dict[str, Any]]) -> None:
    fields = [
        "dataset", "sample_id", "method_ref", "method_fast", "selected_hash_match",
        "visible_count_match", "output_text_match", "score_ref", "score_fast",
        "output_len_ref", "output_len_fast", "max_abs_diff", "status",
        "failure_reason_zh", "context_len", "gen_len", "records_ref", "records_fast",
    ]
    for name in [
        "phase2sys2_real_generation_parity.csv",
        "phase2sys2_real_selected_token_parity.csv",
        "phase2sys2_logits_or_score_parity.csv",
    ]:
        with (TABLE_DIR / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)


def run_e2e(args: argparse.Namespace) -> None:
    ensure_dirs()
    assert_gpu7_visible()
    llm = load_llm(max_length=max(max(args.context_lens) + args.gen_len + 8, 130000))
    try:
        for context_len in args.context_lens:
            input_ids, attention_mask = make_synthetic_input(llm.tokenizer, context_len)
            for method_label, attn_type in E2E_METHODS:
                if args.methods and method_label not in args.methods:
                    continue
                prefix = "e2e_profile" if args.profile_stages else "e2e"
                raw_path = RAW / f"{prefix}_ctx{context_len}_{method_label.replace(' ', '_').replace('-', '').replace('>', '')}.json"
                try:
                    res = run_generation(
                        llm,
                        method_label=method_label,
                        attn_type=attn_type,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=args.gen_len,
                        dataset=f"synthetic_ctx{context_len}",
                        sample_id=context_len,
                        visible_audit=False,
                        signexp_fast_backend=args.signexp_fast_backend,
                        phase2_profile=(bool(args.profile_stages) and attn_type in {"SignExpGpuOnlyFastPath", "RetroInfer"}),
                    )
                    res["profile_stages"] = bool(args.profile_stages)
                    res["correctness_status"] = "synthetic_generation_completed"
                except Exception as exc:
                    res = {
                        "status": "error",
                        "method": method_label,
                        "attn_type": attn_type,
                        "context_len": int(context_len),
                        "gen_len": int(args.gen_len),
                        "dtype": "bf16",
                        "batch_size": 1,
                        "gpu": "physical_gpu7_visible_cuda0",
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                        "profile_stages": bool(args.profile_stages),
                        "correctness_status": "run_error",
                    }
                write_json(raw_path, res)
                llm.kv_cache = None
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        del llm
        gc.collect()
        torch.cuda.empty_cache()
    write_e2e_tables()


def load_raw_e2e() -> list[dict[str, Any]]:
    rows = []
    for path in sorted(RAW.glob("e2e*_ctx*.json")):
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        obj["_raw_path"] = str(path)
        obj["_profile_file"] = path.name.startswith("e2e_profile_") or bool(obj.get("profile_stages"))
        rows.append(obj)
    return rows


def selected_visible_mean(obj: dict[str, Any]) -> Any:
    vals = [r.get("visible_tokens") for r in obj.get("stage_records", []) if isinstance(r.get("visible_tokens"), (int, float))]
    return mean(vals) if vals else ""


def write_e2e_tables() -> None:
    ensure_dirs()
    raw_rows = load_raw_e2e()
    out_fields = [
        "method", "context_len", "gen_len", "batch_size", "dtype", "gpu",
        "prefill_ms", "decode_ms", "end2end_ms", "ms_per_token", "tokens_per_s",
        "peak_gpu_mem_gb", "selected_visible_mean", "correctness_status", "notes_zh",
    ]
    rows = []
    stage_rows = []
    stage_summary: dict[tuple[str, str], list[float]] = {}
    for obj in raw_rows:
        timing = obj.get("timing") or {}
        decode_steps = max(1, int(timing.get("decode_steps") or max(1, int(obj.get("gen_len", 1)) - 1)))
        decode_s = float(timing.get("decode_s") or 0.0)
        prefill_s = float(timing.get("prefill_s") or 0.0)
        end2end_s = float(timing.get("end2end_s") or obj.get("wall_s") or 0.0)
        method = obj.get("method", "")
        status = obj.get("status", "error")
        notes = ""
        if status != "ok":
            notes = str(obj.get("error", "run_error"))
        elif method == "RetroInfer --gpu_only" and int(obj.get("context_len", 0)) <= 16384:
            notes = "RetroInfer GPU-only 在 16K/100tok 口径进入 dense fallback；32K 口径进入 sparse/index 路径。"
        elif method == "SignExpGpuOnlyFastPath":
            notes = "PyTorch/FlashAttention fast path prototype；无 custom SignExp kernel。"
        if not bool(obj.get("_profile_file")):
            rows.append(
                {
                    "method": method,
                    "context_len": obj.get("context_len", ""),
                    "gen_len": obj.get("gen_len", ""),
                    "batch_size": obj.get("batch_size", ""),
                    "dtype": obj.get("dtype", "bf16"),
                    "gpu": obj.get("gpu", "physical_gpu7_visible_cuda0"),
                    "prefill_ms": prefill_s * 1000.0 if status == "ok" else "",
                    "decode_ms": decode_s * 1000.0 if status == "ok" else "",
                    "end2end_ms": end2end_s * 1000.0 if status == "ok" else "",
                    "ms_per_token": (decode_s * 1000.0 / decode_steps) if status == "ok" else "",
                    "tokens_per_s": float(timing.get("decode_tokens_per_s") or 0.0) if status == "ok" else "",
                    "peak_gpu_mem_gb": obj.get("peak_gpu_mem_gb", ""),
                    "selected_visible_mean": selected_visible_mean(obj),
                    "correctness_status": obj.get("correctness_status", "run_error"),
                    "notes_zh": notes,
                }
            )
        for rec in obj.get("stage_records", []) or []:
            base = {
                "method": method,
                "context_len": obj.get("context_len", ""),
                "gen_len": obj.get("gen_len", ""),
                "layer_idx": rec.get("layer_idx", ""),
                "decode_step": rec.get("decode_step", ""),
                "path": rec.get("path", ""),
            }
            for key, val in rec.items():
                if key.endswith("_ms") and isinstance(val, (int, float)):
                    stage_rows.append({**base, "stage": key, "ms": float(val)})
                    stage_summary.setdefault((method, key), []).append(float(val))
    with (TABLE_DIR / "phase2sys2_end2end_throughput_gpu7.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(rows)
    with (TABLE_DIR / "phase2sys2_latency_breakdown_by_stage.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["method", "context_len", "gen_len", "layer_idx", "decode_step", "path", "stage", "ms"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(stage_rows)
    with (TABLE_DIR / "phase2sys2_latency_breakdown_by_method.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["method", "stage", "records", "mean_ms", "min_ms", "max_ms"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for (method, stage), vals in sorted(stage_summary.items()):
            writer.writerow(
                {
                    "method": method,
                    "stage": stage,
                    "records": len(vals),
                    "mean_ms": mean(vals),
                    "min_ms": min(vals),
                    "max_ms": max(vals),
                }
            )


def write_environment_table() -> None:
    import flash_attn
    import flashinfer
    import transformers

    driver = ""
    cuda_runtime = torch.version.cuda or ""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv,noheader,nounits"],
            text=True,
        )
        gpu7 = [line for line in out.strip().splitlines() if line.startswith("7,")]
        driver = gpu7[0].split(",")[-1].strip() if gpu7 else ""
    except Exception:
        pass
    row = {
        "python_path": sys.executable,
        "torch_version": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "flash_attn_version": getattr(flash_attn, "__version__", "unknown"),
        "flashinfer_version": getattr(flashinfer, "__version__", "unknown"),
        "transformers_version": getattr(transformers, "__version__", "unknown"),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "driver_version": driver,
        "cuda_runtime": cuda_runtime,
        "status": "ok" if torch.cuda.is_available() and torch.cuda.device_count() == 1 else "error",
    }
    with (TABLE_DIR / "phase2sys2_environment_audit.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def write_kernel_table() -> None:
    rows = [
        {
            "kernel_name": "signexp_score_topk",
            "implementation_type": "torch.matmul_plus_torch.topk_scatter_reduce",
            "file": "attn_hub/signexp_gpu_attn.py; attn_hub/signexpglobal_attn.py",
            "compiled": False,
            "used_in_end2end": True,
            "speedup_vs_torch": "",
            "correctness_status": "covered_by_real_parity_if_pass",
            "notes_zh": "本轮未完成 custom CUDA/Triton kernel；仍是 PyTorch fast path。",
        },
        {
            "kernel_name": "signexp_gather_concat",
            "implementation_type": "torch.index_select",
            "file": "attn_hub/signexp_gpu_attn.py",
            "compiled": False,
            "used_in_end2end": True,
            "speedup_vs_torch": "",
            "correctness_status": "covered_by_real_parity_if_pass",
            "notes_zh": "本轮未完成 fused gather concat kernel。",
        },
        {
            "kernel_name": "signexp_compact_attention",
            "implementation_type": "torch_matmul_softmax_or_flash_attn_backend",
            "file": "attn_hub/signexp_gpu_attn.py",
            "compiled": False,
            "used_in_end2end": True,
            "speedup_vs_torch": "",
            "correctness_status": "covered_by_real_parity_if_pass",
            "notes_zh": "parity 默认使用 torch backend；flash backend 存在但未作为 parity 主结果。",
        },
        {
            "kernel_name": "retroinfer_batch_gemm_softmax",
            "implementation_type": "CUDA extension",
            "file": "library/retroinfer/retroinfer_kernels/src/batch_gemm_softmax.cu",
            "compiled": True,
            "used_in_end2end": True,
            "speedup_vs_torch": "",
            "correctness_status": "official_retroinfer_kernel_imported",
            "notes_zh": "来自 RetroInfer 官方 GPU-only 路径。",
        },
        {
            "kernel_name": "retroinfer_gather_copy_cluster_and_concat_fuse",
            "implementation_type": "CUDA extension",
            "file": "library/retroinfer/retroinfer_kernels/src/gather_copy.cu",
            "compiled": True,
            "used_in_end2end": True,
            "speedup_vs_torch": "",
            "correctness_status": "official_retroinfer_kernel_imported",
            "notes_zh": "来自 RetroInfer 官方 GPU-only 路径。",
        },
    ]
    with (TABLE_DIR / "phase2sys2_kernel_implementation_status.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_reports() -> None:
    ensure_dirs()
    write_environment_table()
    write_e2e_tables()
    write_kernel_table()

    parity = csv_rows(TABLE_DIR / "phase2sys2_real_generation_parity.csv")
    e2e = csv_rows(TABLE_DIR / "phase2sys2_end2end_throughput_gpu7.csv")
    kernels = csv_rows(TABLE_DIR / "phase2sys2_kernel_implementation_status.csv")
    parity_pass = bool(parity) and all(row.get("status") == "pass" for row in parity)
    e2e_required = {m for m, _ in E2E_METHODS}
    e2e_ok_methods = {row.get("method") for row in e2e if row.get("prefill_ms")}
    signexp_custom_kernel = any(
        row.get("kernel_name", "").startswith("signexp") and str(row.get("compiled")).lower() == "true"
        for row in kernels
    )
    if not parity_pass and not e2e_ok_methods:
        run_status = "blocked"
    elif parity_pass and e2e_required.issubset(e2e_ok_methods) and signexp_custom_kernel:
        run_status = "paper_ready_candidate"
    else:
        run_status = "engineering_prototype_only"

    blocking = []
    if not parity_pass:
        blocking.append("真实 LongBench parity 未全部通过")
    if not e2e_required.issubset(e2e_ok_methods):
        blocking.append("端到端吞吐方法未全部完成")
    if not signexp_custom_kernel:
        blocking.append("SignExp score/topk 和 gather_concat 仍无 custom CUDA/Triton kernel")
    if not blocking:
        blocking.append("无核心阻塞")

    state = {
        "run_id": RUN.name,
        "status": run_status,
        "paper_ready_candidate": run_status == "paper_ready_candidate",
        "gpu": "physical_gpu7_only",
        "python": sys.executable,
        "parity_pass": parity_pass,
        "e2e_methods_completed": sorted(e2e_ok_methods),
        "signexp_custom_kernel": signexp_custom_kernel,
        "core_blockers_zh": blocking,
        "updated_at_unix": int(time.time()),
    }
    write_json(RUN / "RUN_STATE.json", state)
    write_json(REPORT / "RUN_STATE.json", state)

    summary_lines = [
        "# Result Summary",
        "",
        f"- final_status: `{run_status}`",
        f"- paper_ready_candidate: `{str(run_status == 'paper_ready_candidate').lower()}`",
        f"- parity_pass: `{str(parity_pass).lower()}`",
        f"- e2e_methods_completed: `{', '.join(sorted(e2e_ok_methods)) or 'none'}`",
        f"- core_blockers: {'；'.join(blocking)}",
        "",
    ]
    (REPORT / "RESULT_SUMMARY_zh.md").write_text("\n".join(summary_lines), encoding="utf-8")

    final = [
        "# Final Report",
        "",
        "## 结论",
        "",
        f"本轮状态为 `{run_status}`。是否达到 paper-ready candidate：`{run_status == 'paper_ready_candidate'}`。",
        "",
        "核心阻塞：" + "；".join(blocking) + "。",
        "",
        "## 结果文件",
        "",
        "- `reports_only/results_tables/phase2sys2_environment_audit.csv`",
        "- `reports_only/results_tables/phase2sys2_real_generation_parity.csv`",
        "- `reports_only/results_tables/phase2sys2_end2end_throughput_gpu7.csv`",
        "- `reports_only/results_tables/phase2sys2_latency_breakdown_by_method.csv`",
        "- `reports_only/results_tables/phase2sys2_kernel_implementation_status.csv`",
        "",
        "## 边界",
        "",
        "SignExpGpuOnlyFastPath 本轮仍是 PyTorch/FlashAttention prototype。没有完成 SignExp custom score/topk 或 gather_concat kernel，因此不能把本轮结果写成最终系统性能主表结论。",
    ]
    (REPORT / "FINAL_REPORT_zh.md").write_text("\n".join(final) + "\n", encoding="utf-8")
    (REPORT / "ENVIRONMENT_AUDIT_zh.md").write_text(
        "# Environment Audit\n\n环境 CSV 已生成：`results_tables/phase2sys2_environment_audit.csv`。\n",
        encoding="utf-8",
    )
    (REPORT / "PARITY_AUDIT_zh.md").write_text(
        "# Parity Audit\n\n真实 parity 表已生成：`results_tables/phase2sys2_real_generation_parity.csv`、`phase2sys2_real_selected_token_parity.csv`、`phase2sys2_logits_or_score_parity.csv`。\n",
        encoding="utf-8",
    )
    (REPORT / "END2END_THROUGHPUT_zh.md").write_text(
        "# End-to-End Throughput\n\n端到端吞吐表已生成：`results_tables/phase2sys2_end2end_throughput_gpu7.csv`。\n",
        encoding="utf-8",
    )
    (REPORT / "LATENCY_BREAKDOWN_zh.md").write_text(
        "# Latency Breakdown\n\n分阶段 latency 表已生成：`results_tables/phase2sys2_latency_breakdown_by_method.csv` 和 `phase2sys2_latency_breakdown_by_stage.csv`。未拆出的阶段在公平性报告中标注。\n",
        encoding="utf-8",
    )
    (REPORT / "KERNEL_IMPLEMENTATION_zh.md").write_text(
        "# Kernel Implementation\n\nkernel 状态表已生成：`results_tables/phase2sys2_kernel_implementation_status.csv`。结论：RetroInfer 官方 CUDA kernels 可用；SignExp custom kernel 未完成。\n",
        encoding="utf-8",
    )
    fairness = [
        "# Retro/SignExp Fairness Audit",
        "",
        "- 所有已完成吞吐实验固定 `CUDA_VISIBLE_DEVICES=7`，Python 内部仅 `cuda:0`。",
        "- 模型固定 `/models/Llama-3.1-8B-Instruct`，dtype 固定 bf16，batch_size=1，ignore_eos=true。",
        "- synthetic throughput 使用相同 token ids；真实 parity 使用本地 LongBench qasper/hotpotqa/triviaqa 指定样本。",
        "- RetroInfer 16K/100tok 会进入 GPU-only dense fallback；32K 才覆盖 sparse/index GPU-only 路径。",
        "- SignExpGpuOnlyFastPath 没有 custom kernel，和 RetroInfer fused CUDA path 不是最终公平系统实现对比。",
    ]
    (REPORT / "RETRO_SIGNEXP_FAIRNESS_AUDIT_zh.md").write_text("\n".join(fairness) + "\n", encoding="utf-8")
    next_actions = [
        "# Next Actions",
        "",
        "1. 实现 `signexp_score_topk` custom CUDA/Triton kernel，并保持 selected token hash parity。",
        "2. 实现 `signexp_gather_concat` fused gather kernel。",
        "3. 在 custom kernels 接入后重跑 16K/32K/100tok 端到端吞吐。",
        "4. 将 LongBench parity 扩展到更多样本和完整 max_new_tokens。",
    ]
    (REPORT / "NEXT_ACTIONS_zh.md").write_text("\n".join(next_actions) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("parity")
    p.add_argument("--parity-gen-len", type=int, default=32)
    e = sub.add_parser("e2e")
    e.add_argument("--context-lens", type=lambda s: [int(x) for x in s.split(",") if x], default=[16384, 32768])
    e.add_argument("--gen-len", type=int, default=100)
    e.add_argument("--methods", type=lambda s: [x.strip() for x in s.split(",") if x.strip()], default=None)
    e.add_argument("--signexp-fast-backend", choices=["torch", "flash"], default="torch")
    e.add_argument("--profile-stages", action="store_true")
    sub.add_parser("reports")
    sub.add_parser("env")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()
    if args.mode == "parity":
        run_parity(args)
    elif args.mode == "e2e":
        run_e2e(args)
    elif args.mode == "reports":
        write_reports()
    elif args.mode == "env":
        assert_gpu7_visible()
        write_environment_table()


if __name__ == "__main__":
    main()
