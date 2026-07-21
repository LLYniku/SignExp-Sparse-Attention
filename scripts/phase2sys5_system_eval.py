#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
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
PHASE2SYS3_RUN = Path(
    os.environ.get(
        "PHASE2SYS3_RUN",
        "/workspace/clusterkv/icml_paper/icml_study/server_runs/selector_outputs/phase2sys3_signexp_custom_kernel_gpu7_20260620",
    )
).resolve()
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
from attn_hub.signexp_gpu_attn import (  # noqa: E402
    _compact_attention_from_buffers,
    _compact_attention_flash_from_buffers,
    _compact_attention_torch,
    signexp_gather_concat_triton,
    signexp_score_triton,
    warmup_signexp_triton_kernels,
)
from attn_hub.signexp_deep_fused_cuda import (  # noqa: E402
    signexp_rank_major_union_cuda,
    signexp_rank_major_union_from_topk_cuda,
)
from attn_hub.signexpglobal_attn import _build_shared_topk_indices  # noqa: E402


PARITY_SAMPLES = [("qasper", 0), ("hotpotqa", 1), ("triviaqa", 0)]
SIGNEXP_METHODS = {"SignExpGlobalSink4CompOptimized", "SignExpGpuOnlyFastPath"}
CUSTOM_UNION_BACKENDS = {
    "custom_union_refscore",
    "custom_union_gather",
    "custom_union_gather_flash",
    "candidate_union_m025",
    "candidate_union_m050",
    "candidate_union_m075",
    "candidate_union_m100",
}
PAPER_CANDIDATE_METHODS = {
    "SignExpGpuOnlyFastPath custom_union_refscore",
    "SignExpGpuOnlyFastPath custom_union_gather",
    "SignExpGpuOnlyFastPath custom_union_gather_flash",
    "SignExpGpuOnlyFastPath candidate_union_m100",
}
APPROX_METHODS = {
    "SignExpGpuOnlyFastPath candidate_union_m025",
    "SignExpGpuOnlyFastPath candidate_union_m050",
    "SignExpGpuOnlyFastPath candidate_union_m075",
}
E2E_METHODS = [
    ("Full_Flash_Attn", "Full_Flash_Attn", "torch"),
    ("RetroInfer --gpu_only", "RetroInfer", "torch"),
    ("SignExpGlobalSink4CompOptimized", "SignExpGlobalSink4CompOptimized", "torch"),
    ("SignExpGpuOnlyFastPath torch", "SignExpGpuOnlyFastPath", "torch"),
    ("SignExpGpuOnlyFastPath gather_kernel", "SignExpGpuOnlyFastPath", "triton"),
    ("SignExpGpuOnlyFastPath custom_union_refscore", "SignExpGpuOnlyFastPath", "custom_union_refscore"),
    ("SignExpGpuOnlyFastPath custom_union_gather", "SignExpGpuOnlyFastPath", "custom_union_gather"),
    ("SignExpGpuOnlyFastPath custom_union_gather_flash", "SignExpGpuOnlyFastPath", "custom_union_gather_flash"),
    ("SignExpDeepFusedKernel", "SignExpGpuOnlyFastPath", "deep_triton"),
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
    allowed = os.environ.get("PHASE2SYS5_PHYSICAL_GPU", "")
    if visible != "7" or allowed not in {"", "7"}:
        raise RuntimeError(f"GPU constraint violated: CUDA_VISIBLE_DEVICES={visible!r}, PHASE2SYS5_PHYSICAL_GPU={allowed!r}")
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
        cfg["RetroInfer"]["phase2sys5_profile"] = bool(phase2_profile)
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
        "This is a deterministic synthetic throughput prompt for Phase2 SYS5. "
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
                "phase2sys5": True,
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
            "extra": {"phase2sys5": True},
        }

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    if attn_type == "SignExpGpuOnlyFastPath" and signexp_fast_backend in {"triton", "deep_triton", "custom_union_gather", "custom_union_gather_flash"}:
        warmup_signexp_triton_kernels(device=llm.layers[0].device, dtype=torch.bfloat16, head_dim=llm.head_dim)
    if attn_type == "SignExpGpuOnlyFastPath" and signexp_fast_backend == "deep_triton":
        warm_scores = torch.randn((32, 256), device=llm.layers[0].device, dtype=torch.bfloat16)
        warm_forced = torch.arange(4, device=llm.layers[0].device, dtype=torch.long)
        _ = signexp_rank_major_union_cuda(warm_scores, 64, warm_forced)
        torch.cuda.synchronize()
    if attn_type == "SignExpGpuOnlyFastPath" and signexp_fast_backend in CUSTOM_UNION_BACKENDS:
        warm_topk = torch.arange(64, device=llm.layers[0].device, dtype=torch.long).repeat(32, 1)
        warm_forced = torch.arange(4, device=llm.layers[0].device, dtype=torch.long)
        _ = signexp_rank_major_union_from_topk_cuda(warm_topk, 64, warm_forced, 256)
        torch.cuda.synchronize()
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
        stage_records.extend(list(getattr(llm.kv_cache, "phase2sys5_latency_records", []) or []))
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
            for label, attn_type, backend in [
                ("SignExpGlobalSink4CompOptimized", "SignExpGlobalSink4CompOptimized", "torch"),
                ("SignExpGpuOnlyFastPath torch", "SignExpGpuOnlyFastPath", "torch"),
                ("SignExpGpuOnlyFastPath gather_kernel", "SignExpGpuOnlyFastPath", "triton"),
                ("SignExpGpuOnlyFastPath custom_union_refscore", "SignExpGpuOnlyFastPath", "custom_union_refscore"),
                ("SignExpGpuOnlyFastPath custom_union_gather", "SignExpGpuOnlyFastPath", "custom_union_gather"),
                ("SignExpGpuOnlyFastPath custom_union_gather_flash", "SignExpGpuOnlyFastPath", "custom_union_gather_flash"),
                ("SignExpDeepFusedKernel", "SignExpGpuOnlyFastPath", "deep_triton"),
            ]:
                safe_label = label.replace(" ", "_").replace("/", "_")
                raw_path = RAW / f"parity_{dataset}_sid{sample_id}_{safe_label}.json"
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
                        signexp_fast_backend=backend,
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
            for fast_label in [
                "SignExpGpuOnlyFastPath torch",
                "SignExpGpuOnlyFastPath gather_kernel",
                "SignExpGpuOnlyFastPath custom_union_refscore",
                "SignExpGpuOnlyFastPath custom_union_gather",
                "SignExpGpuOnlyFastPath custom_union_gather_flash",
                "SignExpDeepFusedKernel",
            ]:
                fast = pair[fast_label]
                audit_cmp = compare_audits(ref.get("visible_audit_file"), fast.get("visible_audit_file"))
                output_match = bool(
                    ref.get("status") == "ok"
                    and fast.get("status") == "ok"
                    and ref.get("output_text") == fast.get("output_text")
                )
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
                        "method_fast": fast_label,
                        "selected_hash_match": audit_cmp["selected_hash_match"],
                        "visible_count_match": audit_cmp["visible_count_match"],
                        "output_text_match": output_match,
                        "score_ref": audit_cmp["selected_hash_ref"],
                        "score_fast": audit_cmp["selected_hash_fast"],
                        "output_len_ref": ref.get("output_len"),
                        "output_len_fast": fast.get("output_len"),
                        "max_abs_diff": audit_cmp["max_abs_diff"],
                        "score_max_abs_diff": audit_cmp["max_abs_diff"],
                        "score_rank_match": "",
                        "topk_indices_match": audit_cmp["selected_hash_match"],
                        "shared_union_match": audit_cmp["selected_hash_match"],
                        "compact_kv_max_abs_diff": "",
                        "attention_output_max_abs_diff": "",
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
        "output_len_ref", "output_len_fast", "max_abs_diff", "score_max_abs_diff",
        "score_rank_match", "topk_indices_match", "shared_union_match",
        "compact_kv_max_abs_diff", "attention_output_max_abs_diff", "status",
        "failure_reason_zh", "context_len", "gen_len", "records_ref", "records_fast",
    ]
    for name in [
        "phase2sys5_real_generation_parity.csv",
        "phase2sys5_selected_token_parity.csv",
    ]:
        with (TABLE_DIR / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)


def _cuda_event_ms(fn, *, warmups: int = 5, repeats: int = 20) -> float:
    for _ in range(int(warmups)):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(int(repeats)):
        fn()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end) / max(1, int(repeats)))


def run_kernel_numeric(args: argparse.Namespace) -> None:
    ensure_dirs()
    assert_gpu7_visible()
    torch.manual_seed(20260620)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    bsz, num_heads, num_kv_heads, head_dim = 1, 32, 8, 128
    warmup_signexp_triton_kernels(device=device, dtype=dtype, head_dim=head_dim)

    parity_rows = []
    speed_rows = []

    def append_speed_row(
        *,
        kernel_name: str,
        context_len: int,
        selected_tokens: int,
        torch_ms: Any,
        kernel_ms: Any,
        max_diff: Any,
        hash_match: bool,
        note: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        row = {
            "kernel": kernel_name,
            "kernel_name": kernel_name,
            "context_len": context_len,
            "head_dim": head_dim,
            "heads": num_heads,
            "budget": selected_tokens,
            "selected_tokens": selected_tokens,
            "torch_ms": torch_ms if torch_ms else "",
            "kernel_ms": kernel_ms if kernel_ms else "",
            "triton_ms": kernel_ms if kernel_ms else "",
            "speedup": (torch_ms / kernel_ms) if kernel_ms and torch_ms else "",
            "speedup_vs_torch": (torch_ms / kernel_ms) if kernel_ms and torch_ms else "",
            "max_abs_diff": max_diff,
            "hash_match": hash_match,
            "repeats": max(5, int(args.repeats)),
            "notes": note,
            "notes_zh": note,
        }
        if extra:
            row.update(extra)
        speed_rows.append(row)

    def block_topm_candidates(scores_2d: torch.Tensor, block_size: int, local_m: int) -> torch.Tensor:
        heads, tokens = scores_2d.shape
        pad = (int(block_size) - (int(tokens) % int(block_size))) % int(block_size)
        if pad:
            min_value = torch.finfo(scores_2d.dtype).min
            scores_2d = torch.nn.functional.pad(scores_2d, (0, pad), value=float(min_value))
        blocks = scores_2d.reshape(int(heads), -1, int(block_size))
        m = min(int(local_m), int(block_size))
        idx = torch.topk(blocks, k=m, dim=-1).indices
        offsets = torch.arange(blocks.shape[1], device=scores_2d.device, dtype=torch.long) * int(block_size)
        cand = (idx + offsets[None, :, None]).reshape(-1)
        return torch.unique(cand[cand < tokens])

    for context_len in args.context_lens:
        context_len = int(context_len)
        selected_tokens = min(
            context_len,
            max(1, int(round(context_len * 0.018)) + 1024 + 4),
        )
        query = torch.randn((bsz, num_heads, 1, head_dim), device=device, dtype=dtype)
        signexp_key = torch.randn((bsz, num_heads, context_len, head_dim), device=device, dtype=dtype)
        key_kv = torch.randn((bsz, num_kv_heads, context_len, head_dim), device=device, dtype=dtype)
        value_kv = torch.randn_like(key_kv)
        selected_idx = torch.randperm(context_len, device=device)[:selected_tokens].sort().values

        torch.cuda.synchronize()
        score_ref = torch.matmul(query, signexp_key.transpose(2, 3)) / math.sqrt(head_dim)
        score_tri = signexp_score_triton(query, signexp_key)
        forced_list = list(range(min(4, context_len)))
        forced_tensor = torch.tensor(forced_list, device=device, dtype=torch.long)
        union_ref = _build_shared_topk_indices(score_ref, selected_tokens, forced_list, sort_indices=True)[0]
        union_cuda_refscore = signexp_rank_major_union_cuda(score_ref[0, :, 0, :], selected_tokens, forced_tensor)
        union_deep = signexp_rank_major_union_cuda(score_tri[0, :, 0, :], selected_tokens, forced_tensor)
        topk_k = min(selected_tokens, context_len - len(forced_list))
        scores_for_topk_ref = score_ref[0, :, 0, :].clone()
        scores_for_topk_tri = score_tri[0, :, 0, :].clone()
        if forced_tensor.numel() > 0:
            scores_for_topk_ref[:, forced_tensor] = torch.finfo(scores_for_topk_ref.dtype).min
            scores_for_topk_tri[:, forced_tensor] = torch.finfo(scores_for_topk_tri.dtype).min
        topk_ref = torch.topk(scores_for_topk_ref, k=topk_k, dim=-1).indices
        topk_tri = torch.topk(scores_for_topk_tri, k=topk_k, dim=-1).indices
        union_custom_topk = signexp_rank_major_union_from_topk_cuda(
            topk_ref,
            selected_tokens,
            forced_tensor,
            context_len,
        )
        key_rep = key_kv.repeat_interleave(num_heads // num_kv_heads, dim=1)
        value_rep = value_kv.repeat_interleave(num_heads // num_kv_heads, dim=1)
        gather_key_ref = key_rep.index_select(2, selected_idx)
        gather_value_ref = value_rep.index_select(2, selected_idx)
        gather_key_tri, gather_value_tri = signexp_gather_concat_triton(key_kv, value_kv, selected_idx, num_heads)
        attn_ref = _compact_attention_torch(query, key_rep, value_rep, selected_idx)
        attn_tri = _compact_attention_from_buffers(query, gather_key_tri, gather_value_tri)
        try:
            attn_flash = _compact_attention_flash_from_buffers(query, gather_key_tri, gather_value_tri)
            flash_error = ""
        except Exception as exc:
            attn_flash = None
            flash_error = repr(exc)
        torch.cuda.synchronize()

        score_abs = (score_ref.float() - score_tri.float()).abs()
        gather_k_abs = (gather_key_ref.float() - gather_key_tri.float()).abs()
        gather_v_abs = (gather_value_ref.float() - gather_value_tri.float()).abs()
        attn_abs = (attn_ref.float() - attn_tri.float()).abs()
        flash_abs = (attn_ref.float() - attn_flash.float()).abs() if attn_flash is not None else None
        union_refscore_match = bool(torch.equal(union_ref, union_cuda_refscore))
        union_custom_topk_match = bool(torch.equal(union_ref, union_custom_topk))
        union_deep_match = bool(torch.equal(union_ref, union_deep))
        topk_rank_match = bool(torch.equal(topk_ref, topk_tri))
        parity_rows.append(
            {
                "case_name": f"ctx{context_len}_visible{selected_tokens}",
                "context_len": context_len,
                "selected_tokens": selected_tokens,
                "batch_size": bsz,
                "num_heads": num_heads,
                "num_kv_heads": num_kv_heads,
                "head_dim": head_dim,
                "dtype": "bf16",
                "score_max_abs_diff": float(score_abs.max().item()),
                "score_mean_abs_diff": float(score_abs.mean().item()),
                "score_rank_match": topk_rank_match,
                "topk_indices_match": topk_rank_match,
                "shared_union_match_refscore": union_refscore_match,
                "shared_union_match_custom_topk": union_custom_topk_match,
                "shared_union_match_deep": union_deep_match,
                "gather_key_max_abs_diff": float(gather_k_abs.max().item()),
                "gather_value_max_abs_diff": float(gather_v_abs.max().item()),
                "compact_kv_max_abs_diff": max(float(gather_k_abs.max().item()), float(gather_v_abs.max().item())),
                "attention_output_max_abs_diff": float(attn_abs.max().item()),
                "attention_output_mean_abs_diff": float(attn_abs.mean().item()),
                "flash_attention_output_max_abs_diff": float(flash_abs.max().item()) if flash_abs is not None else "",
                "flash_attention_status": "pass" if flash_abs is not None and float(flash_abs.max().item()) <= 0.01 else f"fail:{flash_error}",
                "score_status": "tolerated_bf16_rank_sensitive",
                "gather_status": "pass" if float(gather_k_abs.max().item()) == 0.0 and float(gather_v_abs.max().item()) == 0.0 else "fail",
                "attention_status": "pass" if float(attn_abs.max().item()) == 0.0 else "fail",
            }
        )

        score_torch_ms = _cuda_event_ms(
            lambda: torch.matmul(query, signexp_key.transpose(2, 3)) / math.sqrt(head_dim),
            repeats=max(5, int(args.repeats)),
        )
        score_triton_ms = _cuda_event_ms(
            lambda: signexp_score_triton(query, signexp_key),
            repeats=max(5, int(args.repeats)),
        )
        topk_torch_ms = _cuda_event_ms(
            lambda: torch.topk(scores_for_topk_ref, k=topk_k, dim=-1).indices,
            repeats=max(5, int(args.repeats)),
        )
        gather_torch_ms = _cuda_event_ms(
            lambda: (
                key_rep.index_select(2, selected_idx),
                value_rep.index_select(2, selected_idx),
            ),
            repeats=max(5, int(args.repeats)),
        )
        gather_triton_ms = _cuda_event_ms(
            lambda: signexp_gather_concat_triton(key_kv, value_kv, selected_idx, num_heads),
            repeats=max(5, int(args.repeats)),
        )
        union_torch_ms = _cuda_event_ms(
            lambda: _build_shared_topk_indices(score_ref, selected_tokens, forced_list, sort_indices=True),
            repeats=max(3, int(args.repeats) // 2),
        )
        union_cuda_ms = _cuda_event_ms(
            lambda: signexp_rank_major_union_cuda(score_ref[0, :, 0, :], selected_tokens, forced_tensor),
            repeats=max(3, int(args.repeats) // 2),
        )
        union_custom_ms = _cuda_event_ms(
            lambda: signexp_rank_major_union_from_topk_cuda(topk_ref, selected_tokens, forced_tensor, context_len),
            repeats=max(3, int(args.repeats) // 2),
        )
        score_union_torch_ms = _cuda_event_ms(
            lambda: _build_shared_topk_indices(
                torch.matmul(query, signexp_key.transpose(2, 3)) / math.sqrt(head_dim),
                selected_tokens,
                forced_list,
                sort_indices=True,
            ),
            repeats=max(3, int(args.repeats) // 2),
        )
        score_union_deep_ms = _cuda_event_ms(
            lambda: signexp_rank_major_union_cuda(
                signexp_score_triton(query, signexp_key)[0, :, 0, :],
                selected_tokens,
                forced_tensor,
            ),
            repeats=max(3, int(args.repeats) // 2),
        )
        def score_topk_custom_union() -> torch.Tensor:
            scores = torch.matmul(query, signexp_key.transpose(2, 3)) / math.sqrt(head_dim)
            masked = scores[0, :, 0, :].clone()
            if forced_tensor.numel() > 0:
                masked[:, forced_tensor] = torch.finfo(masked.dtype).min
            topk = torch.topk(masked, k=topk_k, dim=-1).indices
            return signexp_rank_major_union_from_topk_cuda(topk, selected_tokens, forced_tensor, context_len)

        score_union_custom_ms = _cuda_event_ms(
            score_topk_custom_union,
            repeats=max(3, int(args.repeats) // 2),
        )
        attn_torch_ms = _cuda_event_ms(
            lambda: _compact_attention_from_buffers(query, gather_key_tri, gather_value_tri),
            repeats=max(5, int(args.repeats)),
        )
        attn_flash_ms = (
            _cuda_event_ms(
                lambda: _compact_attention_flash_from_buffers(query, gather_key_tri, gather_value_tri),
                repeats=max(5, int(args.repeats)),
            )
            if attn_flash is not None
            else 0.0
        )

        base_rows = [
            ("score", score_torch_ms, score_triton_ms, float(score_abs.max().item()), topk_rank_match, "Triton full-score kernel; writes full [H,T] scores."),
            ("topk", topk_torch_ms, topk_torch_ms, 0.0, True, "Reference per-head torch.topk; SYS5 custom_union_refscore intentionally keeps this unchanged."),
            ("shared_union_sys4_fullsort", union_torch_ms, union_cuda_ms, 0.0, union_refscore_match, "SYS4 CUDA/Thrust full-sort rank-major union over [H,T] scores."),
            ("shared_union_custom_from_topk", union_torch_ms, union_custom_ms, 0.0, union_custom_topk_match, "SYS5 deterministic CUDA union over reference [H,K] topk indices; no full score sort."),
            ("gather_concat", gather_torch_ms, gather_triton_ms, float(max(gather_k_abs.max().item(), gather_v_abs.max().item())), True, "Triton gather maps KV heads directly to query heads and replaces repeat+index_select."),
            ("compact_attention", attn_torch_ms, attn_flash_ms, (float(flash_abs.max().item()) if flash_abs is not None else ""), bool(attn_flash is not None), "FlashAttention over compact buffers vs torch compact attention."),
            ("score_topk_union_sys4_deep", score_union_torch_ms, score_union_deep_ms, float(score_abs.max().item()), union_deep_match, "Triton score + CUDA/Thrust full-sort union composition; not paper-ready unless parity passes."),
            ("score_topk_union_custom_refscore", score_union_torch_ms, score_union_custom_ms, 0.0, union_custom_topk_match, "Torch score/topk plus SYS5 custom union; this is the conservative paper-ready candidate path."),
        ]
        for kernel_name, torch_ms, kernel_ms, max_diff, hash_match, note in base_rows:
            append_speed_row(
                kernel_name=kernel_name,
                context_len=context_len,
                selected_tokens=selected_tokens,
                torch_ms=torch_ms,
                kernel_ms=kernel_ms,
                max_diff=max_diff,
                hash_match=hash_match,
                note=note,
            )

        for suffix, frac in [("M025", 0.25), ("M050", 0.50), ("M075", 0.75), ("M100", 1.00)]:
            cand_k = max(1, int(math.ceil(float(topk_k) * float(frac))))
            topk_cand = topk_ref[:, :cand_k].contiguous()
            union_cand = signexp_rank_major_union_from_topk_cuda(topk_cand, selected_tokens, forced_tensor, context_len)
            candidate_tokens = torch.unique(torch.cat([topk_cand.reshape(-1), forced_tensor]))
            coverage = float(torch.isin(union_ref, candidate_tokens).float().mean().item())
            cand_ms = _cuda_event_ms(
                lambda topk_cand=topk_cand: signexp_rank_major_union_from_topk_cuda(
                    topk_cand,
                    selected_tokens,
                    forced_tensor,
                    context_len,
                ),
                repeats=max(3, int(args.repeats) // 2),
            )
            append_speed_row(
                kernel_name=f"candidate_union_{suffix}",
                context_len=context_len,
                selected_tokens=selected_tokens,
                torch_ms=union_torch_ms,
                kernel_ms=cand_ms,
                max_diff=0.0,
                hash_match=bool(torch.equal(union_ref, union_cand)),
                note=f"Candidate-limited union using first {cand_k}/{topk_k} per-head topk entries; M fraction={frac:.2f}.",
                extra={
                    "candidate_count_per_head": cand_k,
                    "candidate_fraction": frac,
                    "candidate_coverage": coverage,
                    "status": "parity_preserving" if torch.equal(union_ref, union_cand) else "approximate_prototype",
                },
            )

        for block_size, local_m in [(256, 32), (512, 32), (512, 64), (1024, 64), (1024, 128)]:
            candidates = torch.unique(torch.cat([block_topm_candidates(scores_for_topk_ref, block_size, local_m), forced_tensor]))
            coverage = float(torch.isin(union_ref, candidates).float().mean().item())
            block_ms = _cuda_event_ms(
                lambda block_size=block_size, local_m=local_m: block_topm_candidates(
                    scores_for_topk_ref,
                    block_size,
                    local_m,
                ),
                repeats=max(3, int(args.repeats) // 2),
            )
            append_speed_row(
                kernel_name=f"block_topM_b{block_size}_m{local_m}",
                context_len=context_len,
                selected_tokens=selected_tokens,
                torch_ms=topk_torch_ms,
                kernel_ms=block_ms,
                max_diff="",
                hash_match=coverage >= 1.0,
                note=f"Prototype block top-M candidate generation; reports candidate coverage, not final selected-token parity.",
                extra={
                    "block_size": block_size,
                    "local_m": local_m,
                    "candidate_count": int(candidates.numel()),
                    "candidate_coverage": coverage,
                    "status": "parity_candidate_coverage_full" if coverage >= 1.0 else "approximate_prototype",
                },
            )

        del query, signexp_key, key_kv, value_kv, selected_idx
        del score_ref, score_tri, key_rep, value_rep, gather_key_ref, gather_value_ref, gather_key_tri, gather_value_tri
        del union_ref, union_cuda_refscore, union_custom_topk, union_deep, topk_ref, topk_tri
        gc.collect()
        torch.cuda.empty_cache()

    for table_name in ["phase2sys5_kernel_numeric_parity.csv", "phase2sys5_stage_numeric_parity.csv"]:
        with (TABLE_DIR / table_name).open("w", newline="", encoding="utf-8") as f:
            fields = list(parity_rows[0].keys()) if parity_rows else []
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(parity_rows)
    with (TABLE_DIR / "phase2sys5_kernel_speedup.csv").open("w", newline="", encoding="utf-8") as f:
        fields = []
        for row in speed_rows:
            for key in row.keys():
                if key not in fields:
                    fields.append(key)
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(speed_rows)
    with (TABLE_DIR / "phase2sys5_kernel_microbench.csv").open("w", newline="", encoding="utf-8") as f:
        fields = [
            "kernel", "context_len", "head_dim", "heads", "budget", "torch_ms",
            "kernel_ms", "speedup", "max_abs_diff", "hash_match",
            "candidate_count_per_head", "candidate_fraction", "candidate_coverage",
            "block_size", "local_m", "candidate_count", "status", "notes",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in speed_rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def run_e2e(args: argparse.Namespace) -> None:
    ensure_dirs()
    assert_gpu7_visible()
    llm = load_llm(max_length=max(max(args.context_lens) + args.gen_len + 8, 130000))
    try:
        for context_len in args.context_lens:
            input_ids, attention_mask = make_synthetic_input(llm.tokenizer, context_len)
            for method_label, attn_type, method_backend in E2E_METHODS:
                if args.methods and method_label not in args.methods:
                    continue
                prefix = "e2e_profile" if args.profile_stages else "e2e"
                safe_label = method_label.replace(" ", "_").replace("-", "").replace(">", "").replace("/", "_")
                raw_path = RAW / f"{prefix}_ctx{context_len}_{safe_label}.json"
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
                        signexp_fast_backend=method_backend,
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


def selected_visible_percentile(obj: dict[str, Any], pct: float) -> Any:
    vals = sorted(float(r.get("visible_tokens")) for r in obj.get("stage_records", []) if isinstance(r.get("visible_tokens"), (int, float)))
    if not vals:
        return ""
    idx = min(len(vals) - 1, max(0, int(round((len(vals) - 1) * float(pct)))))
    return vals[idx]


def write_e2e_tables() -> None:
    ensure_dirs()
    raw_rows = load_raw_e2e()
    out_fields = [
        "method", "context_len", "gen_len", "batch_size", "dtype", "gpu",
        "prefill_ms", "decode_ms", "decode_total_ms", "end2end_ms", "ms_per_token",
        "decode_ms_per_token", "tokens_per_s", "tokens_per_second",
        "speedup_vs_full", "speedup_vs_retro_gpu_only", "speedup_vs_signexp_torch",
        "peak_gpu_mem_gb", "selected_visible_mean", "selected_visible_p50",
        "selected_visible_p95", "paper_table_eligible", "correctness_status", "notes_zh",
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
        elif method == "SignExpGpuOnlyFastPath torch":
            notes = "PyTorch fast path baseline；score/topk/gather 仍为 PyTorch。"
        elif method == "SignExpGpuOnlyFastPath gather_kernel":
            notes = "Triton gather_concat kernel 已接入端到端；score/topk/shared union 仍为 PyTorch。Triton score kernel 只作为 rank-sensitive numeric prototype 保留。"
        elif method == "SignExpGpuOnlyFastPath custom_union_refscore":
            notes = "SYS5 conservative path：torch score/topk + CUDA deterministic union-from-topk；gather/compact attention 仍为 torch。"
        elif method == "SignExpGpuOnlyFastPath custom_union_gather":
            notes = "SYS5 union_gather：torch score/topk + CUDA deterministic union-from-topk + Triton gather；compact attention 为 torch matmul/softmax。"
        elif method == "SignExpGpuOnlyFastPath custom_union_gather_flash":
            notes = "SYS5 union_gather_compact：torch score/topk + CUDA deterministic union-from-topk + Triton gather + FlashAttention compact buffers。"
        elif method == "SignExpDeepFusedKernel":
            notes = "SYS4 experimental deep_triton：Triton score + CUDA/Thrust rank-major union + Triton gather + FlashAttention compact buffers。"
        if not bool(obj.get("_profile_file")):
            decode_ms = decode_s * 1000.0 if status == "ok" else ""
            per_token_ms = (decode_s * 1000.0 / decode_steps) if status == "ok" else ""
            tps = float(timing.get("decode_tokens_per_s") or 0.0) if status == "ok" else ""
            rows.append(
                {
                    "method": method,
                    "context_len": obj.get("context_len", ""),
                    "gen_len": obj.get("gen_len", ""),
                    "batch_size": obj.get("batch_size", ""),
                    "dtype": obj.get("dtype", "bf16"),
                    "gpu": obj.get("gpu", "physical_gpu7_visible_cuda0"),
                    "prefill_ms": prefill_s * 1000.0 if status == "ok" else "",
                    "decode_ms": decode_ms,
                    "decode_total_ms": decode_ms,
                    "end2end_ms": end2end_s * 1000.0 if status == "ok" else "",
                    "ms_per_token": per_token_ms,
                    "decode_ms_per_token": per_token_ms,
                    "tokens_per_s": tps,
                    "tokens_per_second": tps,
                    "speedup_vs_full": "",
                    "speedup_vs_retro_gpu_only": "",
                    "speedup_vs_signexp_torch": "",
                    "peak_gpu_mem_gb": obj.get("peak_gpu_mem_gb", ""),
                    "selected_visible_mean": selected_visible_mean(obj),
                    "selected_visible_p50": selected_visible_percentile(obj, 0.50),
                    "selected_visible_p95": selected_visible_percentile(obj, 0.95),
                    "paper_table_eligible": False,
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

    baseline_table = PHASE2SYS3_RUN / "reports_only" / "results_tables" / "phase2sys3_end2end_throughput_gpu7.csv"
    if baseline_table.exists():
        existing = {(str(r.get("method")), str(r.get("context_len"))) for r in rows}
        method_map = {
            "Full_Flash_Attn": "Full_Flash_Attn",
            "RetroInfer --gpu_only": "RetroInfer --gpu_only",
            "SignExpGlobalSink4CompOptimized": "SignExpGlobalSink4CompOptimized",
            "SignExpGpuOnlyFastPath": "SignExpGpuOnlyFastPath torch",
            "SignExpGpuOnlyFastPath torch": "SignExpGpuOnlyFastPath torch",
            "SignExpGpuOnlyFastPath kernel": "SignExpGpuOnlyFastPath gather_kernel",
        }
        for brow in csv_rows(baseline_table):
            mapped = method_map.get(brow.get("method", ""))
            if not mapped:
                continue
            key = (mapped, str(brow.get("context_len", "")))
            if key in existing:
                continue
            brow = dict(brow)
            brow["method"] = mapped
            brow["decode_total_ms"] = brow.get("decode_total_ms") or brow.get("decode_ms", "")
            brow["decode_ms_per_token"] = brow.get("decode_ms_per_token") or brow.get("ms_per_token", "")
            brow["tokens_per_second"] = brow.get("tokens_per_second") or brow.get("tokens_per_s", "")
            brow["speedup_vs_full"] = ""
            brow["speedup_vs_retro_gpu_only"] = ""
            brow["speedup_vs_signexp_torch"] = ""
            brow["selected_visible_p50"] = brow.get("selected_visible_p50", "")
            brow["selected_visible_p95"] = brow.get("selected_visible_p95", "")
            brow["paper_table_eligible"] = False
            brow["notes_zh"] = (brow.get("notes_zh") or "") + "；复用 Phase2-SYS3 GPU7 同口径主表。"
            rows.append(brow)
            existing.add(key)

    baseline_stage = PHASE2SYS3_RUN / "reports_only" / "results_tables" / "phase2sys3_latency_breakdown_by_stage.csv"
    if baseline_stage.exists():
        method_map = {
            "SignExpGpuOnlyFastPath": "SignExpGpuOnlyFastPath torch",
            "SignExpGpuOnlyFastPath kernel": "SignExpGpuOnlyFastPath gather_kernel",
        }
        existing_stage = {
            (
                str(r.get("method")),
                str(r.get("context_len")),
                str(r.get("layer_idx")),
                str(r.get("decode_step")),
                str(r.get("stage")),
            )
            for r in stage_rows
        }
        for brow in csv_rows(baseline_stage):
            mapped = method_map.get(brow.get("method", ""), brow.get("method", ""))
            if mapped not in {m for m, _, _ in E2E_METHODS}:
                continue
            key = (
                mapped,
                str(brow.get("context_len", "")),
                str(brow.get("layer_idx", "")),
                str(brow.get("decode_step", "")),
                str(brow.get("stage", "")),
            )
            if key in existing_stage:
                continue
            try:
                ms = float(brow.get("ms", ""))
            except Exception:
                continue
            row = {
                "method": mapped,
                "context_len": brow.get("context_len", ""),
                "gen_len": brow.get("gen_len", ""),
                "layer_idx": brow.get("layer_idx", ""),
                "decode_step": brow.get("decode_step", ""),
                "path": brow.get("path", ""),
                "stage": brow.get("stage", ""),
                "ms": ms,
            }
            stage_rows.append(row)
            stage_summary.setdefault((mapped, str(row["stage"])), []).append(ms)
            existing_stage.add(key)

    rows_by_ctx: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        rows_by_ctx.setdefault(str(row.get("context_len", "")), {})[str(row.get("method", ""))] = row
    parity_by_method: dict[str, list[dict[str, str]]] = {}
    for row in csv_rows(TABLE_DIR / "phase2sys5_real_generation_parity.csv"):
        parity_by_method.setdefault(str(row.get("method_fast", "")), []).append(row)
    method_parity_pass = {
        method: bool(items) and all(item.get("status") == "pass" for item in items)
        for method, items in parity_by_method.items()
    }
    for _ctx, methods in rows_by_ctx.items():
        def _tps(name: str) -> float:
            try:
                return float(methods.get(name, {}).get("tokens_per_second") or methods.get(name, {}).get("tokens_per_s") or 0.0)
            except Exception:
                return 0.0

        full_tps = _tps("Full_Flash_Attn")
        retro_tps = _tps("RetroInfer --gpu_only")
        signexp_torch_tps = _tps("SignExpGpuOnlyFastPath torch")
        for row in methods.values():
            try:
                cur_tps = float(row.get("tokens_per_second") or row.get("tokens_per_s") or 0.0)
            except Exception:
                cur_tps = 0.0
            row["speedup_vs_full"] = cur_tps / full_tps if cur_tps and full_tps else ""
            row["speedup_vs_retro_gpu_only"] = cur_tps / retro_tps if cur_tps and retro_tps else ""
            row["speedup_vs_signexp_torch"] = cur_tps / signexp_torch_tps if cur_tps and signexp_torch_tps else ""
            method_name = str(row.get("method", ""))
            if method_name in PAPER_CANDIDATE_METHODS:
                row["paper_table_eligible"] = bool(
                    method_parity_pass.get(method_name, False)
                    and row.get("speedup_vs_retro_gpu_only") != ""
                    and float(row.get("speedup_vs_retro_gpu_only") or 0.0) > 1.0
                )

    stage_alias = {
        "selector_score_ms": "score",
        "fixed_merge_ms": "proxy_or_lut_prepare",
        "selector_topk_ms": "topk",
        "gather_concat_ms": "gather_kv",
        "flash_decode_ms": "compact_attention",
    }
    total_decode_by_method_ctx: dict[tuple[str, str], float] = {}
    for row in rows:
        try:
            total_decode_by_method_ctx[(str(row.get("method", "")), str(row.get("context_len", "")))] = float(
                row.get("decode_total_ms") or row.get("decode_ms") or 0.0
            )
        except Exception:
            pass
    summary_vals: dict[tuple[str, str, str], list[float]] = {}
    backend_by_method = {
        "SignExpDeepFusedKernel": "deep_triton",
        "SignExpGpuOnlyFastPath custom_union_refscore": "custom_union_refscore",
        "SignExpGpuOnlyFastPath custom_union_gather": "custom_union_gather",
        "SignExpGpuOnlyFastPath custom_union_gather_flash": "custom_union_gather_flash",
        "SignExpGpuOnlyFastPath gather_kernel": "triton_gather",
        "SignExpGpuOnlyFastPath torch": "torch",
        "RetroInfer --gpu_only": "retroinfer_gpu_only",
    }
    for row in stage_rows:
        alias = stage_alias.get(str(row.get("stage", "")))
        if alias is None:
            continue
        summary_vals.setdefault(
            (str(row.get("method", "")), str(row.get("context_len", "")), alias),
            [],
        ).append(float(row.get("ms", 0.0)))
    summary_rows = []
    for (method, context_len, stage), vals in sorted(summary_vals.items()):
        vals_sorted = sorted(vals)
        total_decode = total_decode_by_method_ctx.get((method, context_len), 0.0)
        mean_ms = mean(vals)
        summary_rows.append(
            {
                "method": method,
                "context_len": context_len,
                "stage": stage,
                "mean_ms": mean_ms,
                "p50_ms": vals_sorted[len(vals_sorted) // 2],
                "p95_ms": vals_sorted[min(len(vals_sorted) - 1, int(round((len(vals_sorted) - 1) * 0.95)))],
                "percent_of_decode": (mean_ms / total_decode * 100.0) if total_decode > 0 else "",
                "backend": backend_by_method.get(method, ""),
                "is_fused_kernel": stage in {"score", "topk", "gather_kv", "compact_attention"} and method in ({"SignExpDeepFusedKernel"} | PAPER_CANDIDATE_METHODS),
            }
        )
    for row in rows:
        summary_rows.append(
            {
                "method": row.get("method", ""),
                "context_len": row.get("context_len", ""),
                "stage": "total_decode",
                "mean_ms": row.get("decode_total_ms") or row.get("decode_ms") or "",
                "p50_ms": row.get("decode_total_ms") or row.get("decode_ms") or "",
                "p95_ms": row.get("decode_total_ms") or row.get("decode_ms") or "",
                "percent_of_decode": 100.0 if row.get("decode_total_ms") or row.get("decode_ms") else "",
                "backend": backend_by_method.get(str(row.get("method", "")), ""),
                "is_fused_kernel": False,
            }
        )

    rows.sort(key=lambda r: (int(float(r.get("context_len") or 0)), str(r.get("method"))))
    with (TABLE_DIR / "phase2sys5_end2end_throughput_gpu67.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(rows)
    with (TABLE_DIR / "phase2sys5_latency_breakdown_raw_stage.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["method", "context_len", "gen_len", "layer_idx", "decode_step", "path", "stage", "ms"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(stage_rows)
    with (TABLE_DIR / "phase2sys5_latency_breakdown_by_stage.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["method", "context_len", "stage", "mean_ms", "p50_ms", "p95_ms", "percent_of_decode", "backend", "is_fused_kernel"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)
    with (TABLE_DIR / "phase2sys5_latency_breakdown_by_method.csv").open("w", newline="", encoding="utf-8") as f:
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
    with (TABLE_DIR / "phase2sys5_environment_audit.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def write_kernel_table() -> None:
    speedup = {
        (row.get("kernel_name") or row.get("kernel"), row.get("context_len")): row.get("speedup_vs_torch") or row.get("speedup", "")
        for row in csv_rows(TABLE_DIR / "phase2sys5_kernel_speedup.csv")
    }
    e2e_ok = {
        row.get("method")
        for row in csv_rows(TABLE_DIR / "phase2sys5_end2end_throughput_gpu67.csv")
        if row.get("prefill_ms")
    }
    deep_e2e = "SignExpDeepFusedKernel" in e2e_ok
    custom_union_e2e = bool(PAPER_CANDIDATE_METHODS & e2e_ok)
    rows = [
        {
            "kernel_name": "score",
            "implementation_type": "Triton full score kernel",
            "file": "attn_hub/signexp_gpu_attn.py",
            "compiled": True,
            "used_in_end2end": deep_e2e,
            "speedup_vs_torch": speedup.get(("score", "32768"), speedup.get(("score", "16384"), "")),
            "correctness_status": "rank parity measured in phase2sys5_stage_numeric_parity.csv",
            "notes_zh": "deep_triton backend 默认启用 Triton score；是否可作为论文主路径取决于真实 selected hash parity。",
        },
        {
            "kernel_name": "block_topM",
            "implementation_type": "torch prototype candidate coverage only",
            "file": "scripts/phase2sys5_system_eval.py",
            "compiled": True,
            "used_in_end2end": False,
            "speedup_vs_torch": speedup.get(("block_topM_b1024_m128", "32768"), speedup.get(("block_topM_b512_m64", "16384"), "")),
            "correctness_status": "prototype_coverage_only",
            "notes_zh": "本轮实现 block top-M microbench/coverage 探索，但未接入端到端 selector，也不是 custom CUDA kernel。",
        },
        {
            "kernel_name": "candidate_merge_topK",
            "implementation_type": "candidate-limited union prototype",
            "file": "scripts/phase2sys5_system_eval.py; attn_hub/signexp_deep_fused_ext.cu",
            "compiled": True,
            "used_in_end2end": False,
            "speedup_vs_torch": speedup.get(("candidate_union_M100", "32768"), speedup.get(("candidate_union_M100", "16384"), "")),
            "correctness_status": "M<100 approximate unless selected hash matches",
            "notes_zh": "本轮测试 M=0.25/0.50/0.75/1.00 的 candidate-limited union；M<100 若 selected hash mismatch 只能作为 prototype。",
        },
        {
            "kernel_name": "shared_union_sys4_fullsort",
            "implementation_type": "CUDA/Thrust per-head sort + rank-major union",
            "file": "attn_hub/signexp_deep_fused_ext.cu; attn_hub/signexp_deep_fused_cuda.py",
            "compiled": True,
            "used_in_end2end": deep_e2e,
            "speedup_vs_torch": speedup.get(("shared_union_sys4_fullsort", "32768"), speedup.get(("shared_union_sys4_fullsort", "16384"), "")),
            "correctness_status": "hash parity measured in phase2sys5_stage_numeric_parity.csv and real generation parity",
            "notes_zh": "SYS4 对照路线：不调用 PyTorch topk/unique，但 full sort 太慢且 Triton score path selected hash 未通过。",
        },
        {
            "kernel_name": "shared_union_custom_from_topk",
            "implementation_type": "CUDA deterministic rank-major union over reference topk indices",
            "file": "attn_hub/signexp_deep_fused_ext.cu; attn_hub/signexp_deep_fused_cuda.py",
            "compiled": True,
            "used_in_end2end": custom_union_e2e,
            "speedup_vs_torch": speedup.get(("shared_union_custom_from_topk", "32768"), speedup.get(("shared_union_custom_from_topk", "16384"), "")),
            "correctness_status": "selected-token parity required; numeric microbench reports shared_union_match_custom_topk",
            "notes_zh": "SYS5 主路线：score/topk 仍为 reference torch，只替换跨 head union，不做 full score sort。",
        },
        {
            "kernel_name": "gather_concat",
            "implementation_type": "Triton gather_concat kernel",
            "file": "attn_hub/signexp_gpu_attn.py",
            "compiled": True,
            "used_in_end2end": bool({"SignExpGpuOnlyFastPath gather_kernel", "SignExpGpuOnlyFastPath custom_union_gather", "SignExpGpuOnlyFastPath custom_union_gather_flash", "SignExpDeepFusedKernel"} & e2e_ok),
            "speedup_vs_torch": speedup.get(("gather_concat", "32768"), speedup.get(("gather_concat", "16384"), "")),
            "correctness_status": "numeric_parity_exact; real_generation_parity_required",
            "notes_zh": "已在 SignExpGpuOnlyFastPath kernel backend 的端到端路径中替代 repeat+index_select。",
        },
        {
            "kernel_name": "compact_attention",
            "implementation_type": "FlashAttention compact-buffer path",
            "file": "attn_hub/signexp_gpu_attn.py",
            "compiled": True,
            "used_in_end2end": bool({"SignExpGpuOnlyFastPath custom_union_gather_flash", "SignExpDeepFusedKernel"} & e2e_ok),
            "speedup_vs_torch": speedup.get(("compact_attention", "32768"), speedup.get(("compact_attention", "16384"), "")),
            "correctness_status": "numeric parity measured against torch compact attention",
            "notes_zh": "deep_triton 和 custom_union_gather_flash 使用 FlashAttention over compact per-query-head buffers。",
        },
        {
            "kernel_name": "score_topk_union_custom_refscore",
            "implementation_type": "Torch score/topk + CUDA custom union composition",
            "file": "attn_hub/signexp_gpu_attn.py; attn_hub/signexp_deep_fused_ext.cu",
            "compiled": True,
            "used_in_end2end": custom_union_e2e,
            "speedup_vs_torch": speedup.get(("score_topk_union_custom_refscore", "32768"), speedup.get(("score_topk_union_custom_refscore", "16384"), "")),
            "correctness_status": "not monolithic; selected hash parity measured",
            "notes_zh": "这是保守组合路径，不是单个 monolithic kernel；优势来自替换 union 而非替换 score/topk。",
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
    with (TABLE_DIR / "phase2sys5_kernel_implementation_status.csv").open("w", newline="", encoding="utf-8") as f:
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

    parity = csv_rows(TABLE_DIR / "phase2sys5_real_generation_parity.csv")
    numeric = csv_rows(TABLE_DIR / "phase2sys5_kernel_numeric_parity.csv")
    speedup = csv_rows(TABLE_DIR / "phase2sys5_kernel_speedup.csv")
    e2e = csv_rows(TABLE_DIR / "phase2sys5_end2end_throughput_gpu67.csv")
    kernels = csv_rows(TABLE_DIR / "phase2sys5_kernel_implementation_status.csv")
    parity_by_method: dict[str, list[dict[str, str]]] = {}
    for row in parity:
        parity_by_method.setdefault(str(row.get("method_fast", "")), []).append(row)
    method_parity_pass = {
        method: bool(items) and all(item.get("status") == "pass" for item in items)
        for method, items in parity_by_method.items()
    }
    paper_candidate_parity_pass = any(method_parity_pass.get(method, False) for method in PAPER_CANDIDATE_METHODS)
    all_paper_candidates_parity_pass = bool(PAPER_CANDIDATE_METHODS & set(method_parity_pass)) and all(
        method_parity_pass.get(method, False)
        for method in sorted(PAPER_CANDIDATE_METHODS & set(method_parity_pass))
    )
    numeric_pass = bool(numeric) and all(
        row.get("gather_status") == "pass"
        and row.get("attention_status") == "pass"
        and str(row.get("shared_union_match_custom_topk")).lower() == "true"
        for row in numeric
    )
    e2e_required = {m for m, _, _ in E2E_METHODS}
    e2e_ok_methods = {row.get("method") for row in e2e if row.get("prefill_ms")}
    score_kernel_e2e = any(row.get("kernel_name") == "score" and str(row.get("used_in_end2end")).lower() == "true" for row in kernels)
    topk_union_kernel_e2e = any(row.get("kernel_name") == "shared_union_custom_from_topk" and str(row.get("used_in_end2end")).lower() == "true" for row in kernels)
    gather_kernel_e2e = any(row.get("kernel_name") == "gather_concat" and str(row.get("used_in_end2end")).lower() == "true" for row in kernels)
    compact_attention_kernel_e2e = any(row.get("kernel_name") == "compact_attention" and str(row.get("used_in_end2end")).lower() == "true" for row in kernels)
    custom_union_e2e_ok = bool(PAPER_CANDIDATE_METHODS & e2e_ok_methods)

    by_ctx: dict[str, dict[str, dict[str, str]]] = {}
    for row in e2e:
        by_ctx.setdefault(str(row.get("context_len", "")), {})[str(row.get("method", ""))] = row

    def _row_tps(row: dict[str, str] | None) -> float:
        if not row:
            return 0.0
        try:
            return float(row.get("tokens_per_second") or row.get("tokens_per_s") or 0.0)
        except Exception:
            return 0.0

    beats_by_method: dict[str, dict[str, bool]] = {}
    avg_tps_by_method: dict[str, float] = {}
    for method in PAPER_CANDIDATE_METHODS:
        tps_vals = []
        for ctx in ["16384", "32768"]:
            methods = by_ctx.get(ctx, {})
            tps = _row_tps(methods.get(method))
            if tps > 0:
                tps_vals.append(tps)
            retro_tps = _row_tps(methods.get("RetroInfer --gpu_only"))
            beats_by_method.setdefault(method, {})[ctx] = bool(tps > 0 and retro_tps > 0 and tps > retro_tps)
        if tps_vals:
            avg_tps_by_method[method] = sum(tps_vals) / len(tps_vals)
    fastest_raw_sys5_method = max(avg_tps_by_method, key=avg_tps_by_method.get) if avg_tps_by_method else "无"
    avg_tps_parity_pass = {
        method: tps for method, tps in avg_tps_by_method.items()
        if method_parity_pass.get(method, False)
    }
    fastest_sys5_method = max(avg_tps_parity_pass, key=avg_tps_parity_pass.get) if avg_tps_parity_pass else fastest_raw_sys5_method
    beats_retro_gpu_only_16k = bool(beats_by_method.get(fastest_sys5_method, {}).get("16384", False))
    beats_retro_gpu_only_32k = bool(beats_by_method.get(fastest_sys5_method, {}).get("32768", False))
    paper_ready_methods = [
        method for method in PAPER_CANDIDATE_METHODS
        if method_parity_pass.get(method, False)
        and beats_by_method.get(method, {}).get("16384", False)
        and beats_by_method.get(method, {}).get("32768", False)
    ]
    for ctx in ["16384", "32768"]:
        methods = by_ctx.get(ctx, {})
        for method in paper_ready_methods:
            if method in methods:
                methods[method]["paper_table_eligible"] = True

    if paper_ready_methods and e2e_required.issubset(e2e_ok_methods) and topk_union_kernel_e2e:
        run_status = "paper_ready_candidate"
    elif custom_union_e2e_ok or numeric or speedup:
        run_status = "kernel_partial_candidate"
    elif not e2e_ok_methods and not numeric and not kernels:
        run_status = "failed_or_waiting"
    else:
        run_status = "engineering_prototype_only"

    blocking = []
    if not paper_candidate_parity_pass:
        blocking.append("SYS5 paper 候选真实 LongBench selected-token/generation parity 未通过或尚未完成")
    if not numeric_pass:
        blocking.append("kernel numeric parity 未完成或未全部通过")
    if not e2e_required.issubset(e2e_ok_methods):
        missing = sorted(e2e_required - e2e_ok_methods)
        blocking.append("端到端吞吐主表缺少方法：" + ",".join(missing))
    if not topk_union_kernel_e2e:
        blocking.append("SYS5 custom shared union kernel 未进入端到端路径")
    if not gather_kernel_e2e:
        blocking.append("Triton gather kernel 未进入任何已完成 SYS5/SignExp 端到端路径")
    if not paper_ready_methods:
        blocking.append("没有同一 SYS5 方法同时满足 parity、16K 超过 RetroInfer、32K 超过 RetroInfer")
    if not blocking:
        blocking.append("无核心阻塞")

    speedup_lines = []
    for row in speedup:
        try:
            sp = float(row.get("speedup_vs_torch") or 0.0)
        except Exception:
            sp = 0.0
        if sp:
            speedup_lines.append(f"{row.get('kernel_name')}@{row.get('context_len')}: {sp:.3f}x")
        else:
            speedup_lines.append(f"{row.get('kernel_name')}@{row.get('context_len')}: n/a")

    e2e_speedup_lines = []
    for ctx, methods in sorted(by_ctx.items(), key=lambda kv: int(float(kv[0] or 0))):
        torch_row = methods.get("SignExpGpuOnlyFastPath torch")
        retro_row = methods.get("RetroInfer --gpu_only")
        if not torch_row:
            continue
        torch_tps = _row_tps(torch_row)
        retro_tps = _row_tps(retro_row)
        for method in sorted(PAPER_CANDIDATE_METHODS):
            kernel_row = methods.get(method)
            if not kernel_row:
                continue
            kernel_tps = _row_tps(kernel_row)
            if kernel_tps <= 0:
                continue
            ratio = kernel_tps / torch_tps if torch_tps > 0 else 0.0
            retro_txt = f", /retro={kernel_tps / retro_tps:.3f}x" if retro_tps > 0 else ""
            e2e_speedup_lines.append(f"{ctx}: {method}/torch={ratio:.3f}x{retro_txt} ({kernel_tps:.3f} vs {torch_tps:.3f} tok/s)")

    state = {
        "run_id": RUN.name,
        "status": run_status,
        "paper_ready_candidate": run_status == "paper_ready_candidate",
        "gpu": "physical_gpu7_only",
        "python": sys.executable,
        "paper_candidate_parity_pass_any": paper_candidate_parity_pass,
        "paper_candidate_parity_pass_all_completed": all_paper_candidates_parity_pass,
        "method_parity_pass": method_parity_pass,
        "beats_retro_gpu_only_16k": beats_retro_gpu_only_16k,
        "beats_retro_gpu_only_32k": beats_retro_gpu_only_32k,
        "fastest_sys5_method": fastest_sys5_method,
        "fastest_raw_sys5_method": fastest_raw_sys5_method,
        "paper_ready_methods": paper_ready_methods,
        "score_kernel_e2e": score_kernel_e2e,
        "topk_union_kernel_e2e": topk_union_kernel_e2e,
        "gather_kernel_e2e": gather_kernel_e2e,
        "compact_attention_kernel_e2e": compact_attention_kernel_e2e,
        "end2end_methods_completed": sorted(e2e_ok_methods),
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
        f"- paper_candidate_parity_pass_any: `{str(paper_candidate_parity_pass).lower()}`",
        f"- paper_candidate_parity_pass_all_completed: `{str(all_paper_candidates_parity_pass).lower()}`",
        f"- kernel_numeric_pass: `{str(numeric_pass).lower()}`",
        f"- fastest_sys5_method: `{fastest_sys5_method}`",
        f"- fastest_raw_sys5_method: `{fastest_raw_sys5_method}`",
        f"- paper_ready_methods: `{', '.join(paper_ready_methods) if paper_ready_methods else 'none'}`",
        f"- score_kernel_e2e: `{str(score_kernel_e2e).lower()}`",
        f"- topk_union_kernel_e2e: `{str(topk_union_kernel_e2e).lower()}`",
        f"- gather_kernel_e2e: `{str(gather_kernel_e2e).lower()}`",
        f"- compact_attention_kernel_e2e: `{str(compact_attention_kernel_e2e).lower()}`",
        f"- beats_retro_gpu_only_16k: `{str(beats_retro_gpu_only_16k).lower()}`",
        f"- beats_retro_gpu_only_32k: `{str(beats_retro_gpu_only_32k).lower()}`",
        f"- e2e_methods_completed: `{', '.join(sorted(e2e_ok_methods)) or 'none'}`",
        f"- kernel_speedup: {'；'.join(speedup_lines) if speedup_lines else '尚无 microbench'}",
        f"- e2e_kernel_speedup: {'；'.join(e2e_speedup_lines) if e2e_speedup_lines else '尚无 kernel/torch 端到端对比'}",
        f"- core_blockers: {'；'.join(blocking)}",
        "",
    ]
    for summary_path in [RUN / "RESULT_SUMMARY_zh.md", REPORT / "RESULT_SUMMARY_zh.md"]:
        summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    fastest_selected_parity = bool(method_parity_pass.get(fastest_sys5_method, False))
    main_bottleneck = (
        "reference score/topk + 逐层 selector 调用；custom union 变快但不足以抵消端到端 selector 成本"
        if not paper_ready_methods
        else "无"
    )
    retained_components = "SYS5 custom union-from-topk；SYS3 Triton gather；SYS4 deep_triton 仅作对照"
    final = [
        "# Final Report",
        "",
        "## 第一屏结论",
        "",
        "| 问题 | 回答 |",
        "|---|---|",
        f"| 本轮是否完成 | {'是' if run_status == 'paper_ready_candidate' else '否'} |",
        "| 使用了哪张物理 GPU | GPU7 |",
        f"| 是否 paper-ready | {'是' if run_status == 'paper_ready_candidate' else '否'} |",
        f"| 是否通过 selected-token parity | {'是' if fastest_selected_parity else '否'} |",
        f"| 是否 16K 超过 RetroInfer GPU-only | {'是' if beats_retro_gpu_only_16k else '否'} |",
        f"| 是否 32K 超过 RetroInfer GPU-only | {'是' if beats_retro_gpu_only_32k else '否'} |",
        f"| 最快 SYS5 方法是什么 | {fastest_sys5_method} |",
        f"| 哪个 kernel 是主要瓶颈 | {main_bottleneck} |",
        f"| 哪些组件值得保留 | {retained_components} |",
        "| 下一轮应该做什么 | 若未 paper-ready，优先优化 reference topk/score 或 block top-M final merge，并扩大真实 parity 样本。 |",
        "",
        f"本轮 Phase2-SYS5 的结论是：最快 parity-preserving SYS5 方法 `{fastest_sys5_method}` 当前状态为 `{run_status}`，paper_ready_candidate={str(run_status == 'paper_ready_candidate').lower()}。raw fastest 为 `{fastest_raw_sys5_method}`，若 parity 失败则不能进入 paper-ready 主结论。最终依据是 selected-token parity、真实 generation smoke、16K/32K 对 RetroInfer GPU-only 的端到端吞吐。",
        "",
        "## 问题回答",
        "",
        f"1. 本实验是否完成：{'达到最终目标' if run_status == 'paper_ready_candidate' else '未达到最终 paper-ready 目标'}。",
        f"2. 结论：`{run_status}`；kernel 证据为 custom_union={topk_union_kernel_e2e}, gather={gather_kernel_e2e}, compact_attention={compact_attention_kernel_e2e}, triton_score_deep_control={score_kernel_e2e}。",
        f"3. 是否支持需求文件假设：{'支持' if run_status == 'paper_ready_candidate' else '不支持或证据不足'}。",
        "4. 核心代码修改：`attn_hub/signexp_gpu_attn.py`、`attn_hub/signexp_deep_fused_ext.cu`、`attn_hub/signexp_deep_fused_cuda.py`、`config/config.py`、`scripts/phase2sys5_system_eval.py`。",
        "5. 可能影响结论的修改：SYS5 custom union 改变 selector/attention 路径，必须由 selected-token parity 约束；candidate M<100 与 block top-M 是 prototype；FlashAttention compact buffer 可能带来数值差异。",
        "6. 下一步建议：若 parity 或吞吐未达标，优先把 reference topk 降本，或实现 block top-M + final merge 并保持 selected hash parity。",
        "",
        "## 核心阻塞",
        "",
        "；".join(blocking) + "。",
        "",
        "## 结果文件",
        "",
        "- `reports_only/results_tables/phase2sys5_real_generation_parity.csv`",
        "- `reports_only/results_tables/phase2sys5_selected_token_parity.csv`",
        "- `reports_only/results_tables/phase2sys5_kernel_numeric_parity.csv`",
        "- `reports_only/results_tables/phase2sys5_end2end_throughput_gpu67.csv`",
        "- `reports_only/results_tables/phase2sys5_latency_breakdown_by_method.csv`",
        "- `reports_only/results_tables/phase2sys5_latency_breakdown_by_stage.csv`",
        "- `reports_only/results_tables/phase2sys5_kernel_speedup.csv`",
        "- `reports_only/results_tables/phase2sys5_kernel_implementation_status.csv`",
    ]
    (REPORT / "FINAL_REPORT_zh.md").write_text("\n".join(final) + "\n", encoding="utf-8")
    (REPORT / "ENVIRONMENT_AUDIT_zh.md").write_text(
        "# Environment Audit\n\n环境 CSV 已生成：`results_tables/phase2sys5_environment_audit.csv`。\n",
        encoding="utf-8",
    )
    (REPORT / "PARITY_AUDIT_zh.md").write_text(
        "# Parity Audit\n\n真实 parity 表已生成：`results_tables/phase2sys5_real_generation_parity.csv`、`phase2sys5_selected_token_parity.csv`。kernel 数值 parity 表已生成：`phase2sys5_kernel_numeric_parity.csv`。\n",
        encoding="utf-8",
    )
    (REPORT / "END2END_THROUGHPUT_zh.md").write_text(
        "# End-to-End Throughput\n\n端到端吞吐表已生成：`results_tables/phase2sys5_end2end_throughput_gpu67.csv`。SYS2/SYS3 baseline 行在同 GPU7/同模型/同 dtype/同 gen_len 口径下复用时已在 notes 标注；`SignExpDeepFusedKernel` 必须来自本轮 raw_results。\n",
        encoding="utf-8",
    )
    (REPORT / "LATENCY_BREAKDOWN_zh.md").write_text(
        "# Latency Breakdown\n\n分阶段 latency 表已生成：`results_tables/phase2sys5_latency_breakdown_by_method.csv` 和 `phase2sys5_latency_breakdown_by_stage.csv`。\n",
        encoding="utf-8",
    )
    (REPORT / "KERNEL_IMPLEMENTATION_zh.md").write_text(
        "# Kernel Implementation\n\nSYS5 新增 `custom_union_refscore` 系列后端：score 和 per-head topk 保持 reference torch 语义，只把跨 head rank-major shared union 替换为 CUDA `rank_major_union_from_topk`。`custom_union_gather` 叠加 SYS3 Triton gather；`custom_union_gather_flash` 进一步叠加 FlashAttention compact buffer。SYS4 `deep_triton` 保留为对照，不作为 paper-ready 主路径。\n",
        encoding="utf-8",
    )
    (REPORT / "KERNEL_SPEEDUP_zh.md").write_text(
        "# Kernel Speedup\n\nmicrobench 表已生成：`results_tables/phase2sys5_kernel_microbench.csv` 和 `phase2sys5_kernel_speedup.csv`。重点比较 `shared_union_sys4_fullsort` 与 `shared_union_custom_from_topk`，candidate/block top-M 行只作为 prototype/coverage 证据。\n",
        encoding="utf-8",
    )
    fairness = [
        "# Retro/SignExp Fairness Audit",
        "",
        "- 所有已完成吞吐实验固定 `CUDA_VISIBLE_DEVICES=7`，Python 内部仅 `cuda:0`。",
        "- 模型固定 `/models/Llama-3.1-8B-Instruct`，dtype 固定 bf16，batch_size=1，ignore_eos=true。",
        "- synthetic throughput 使用相同 token ids；真实 parity 使用本地 LongBench qasper/hotpotqa/triviaqa 指定样本。",
        "- SYS2/SYS3 baseline 行只在同 GPU7 同脚本口径下复用，并在 notes 标注；SYS5 custom 方法来自本轮 raw_results。",
        "- `custom_union_refscore` 不改变 score/topk 语义，只改变 union 实现；candidate M<100 和 block top-M 不混入 paper-ready 主结论。",
    ]
    (REPORT / "RETRO_SIGNEXP_FAIRNESS_AUDIT_zh.md").write_text("\n".join(fairness) + "\n", encoding="utf-8")
    paper = [
        "# Paper Readiness Audit",
        "",
        f"- final_status: `{run_status}`",
        f"- paper_ready_candidate: `{str(run_status == 'paper_ready_candidate').lower()}`",
        f"- score kernel end-to-end: `{str(score_kernel_e2e).lower()}`",
        f"- topk/shared union kernel end-to-end: `{str(topk_union_kernel_e2e).lower()}`",
        f"- gather kernel end-to-end: `{str(gather_kernel_e2e).lower()}`",
        f"- compact attention kernel end-to-end: `{str(compact_attention_kernel_e2e).lower()}`",
        f"- beats RetroInfer GPU-only 16K: `{str(beats_retro_gpu_only_16k).lower()}`",
        f"- beats RetroInfer GPU-only 32K: `{str(beats_retro_gpu_only_32k).lower()}`",
        "",
        "判定：只有同一 SYS5 方法 parity 通过、真实 generation smoke 无异常、且 16K/32K 都超过 RetroInfer GPU-only，才可写作 paper-ready。",
    ]
    (REPORT / "PAPER_READINESS_AUDIT_zh.md").write_text("\n".join(paper) + "\n", encoding="utf-8")
    next_actions = [
        "# Next Actions",
        "",
        "1. 如果 `custom_union_refscore` parity 通过但端到端仍慢，优先优化 reference topk 或实现 block top-M + final merge。",
        "2. 如果 `custom_union_gather_flash` 输出 parity 异常，保留 `custom_union_gather`，不要把 FlashAttention compact 混入 paper-ready 主结论。",
        "3. 扩展 LongBench parity 样本到 multifieldqa_en/narrativeqa 后再考虑 paper-ready 主结论。",
        "4. 若 block top-M coverage 达到 1.0，再实现真正 final merge kernel 并重跑 16K/32K。",
    ]
    (REPORT / "NEXT_ACTIONS_zh.md").write_text("\n".join(next_actions) + "\n", encoding="utf-8")

    changelog = [
        "# Code Changelog",
        "",
        "- `attn_hub/signexp_gpu_attn.py`: 新增 `custom_union_refscore/custom_union_gather/custom_union_gather_flash` 后端。",
        "- `attn_hub/signexp_deep_fused_ext.cu`: 新增 CUDA `rank_major_union_from_topk`。",
        "- `attn_hub/signexp_deep_fused_cuda.py`: 新增 SYS5 wrapper 并改用 SYS5 extension 名称。",
        "- `config/config.py`: `--signexp_fast_backend` 增加 SYS5 custom/candidate union 选项。",
        "- `scripts/phase2sys5_system_eval.py`: 新增 SYS5 parity、microbench、e2e 和报告生成。",
    ]
    commands = [
        "# Commands And Env",
        "",
        "- Python: `/tmp/retroinfer-venv-ssp/bin/python`",
        "- GPU: `CUDA_VISIBLE_DEVICES=7`",
        "- 关键命令：",
        "  - `CUDA_VISIBLE_DEVICES=7 PHASE2SYS5_PHYSICAL_GPU=7 /tmp/retroinfer-venv-ssp/bin/python scripts/phase2sys5_system_eval.py kernel_numeric --context-lens 16384,32768`",
        "  - `CUDA_VISIBLE_DEVICES=7 PHASE2SYS5_PHYSICAL_GPU=7 /tmp/retroinfer-venv-ssp/bin/python scripts/phase2sys5_system_eval.py parity --parity-gen-len 32`",
        "  - `CUDA_VISIBLE_DEVICES=7 PHASE2SYS5_PHYSICAL_GPU=7 /tmp/retroinfer-venv-ssp/bin/python scripts/phase2sys5_system_eval.py e2e --context-lens 16384,32768 --gen-len 100`",
        "  - `CUDA_VISIBLE_DEVICES=7 PHASE2SYS5_PHYSICAL_GPU=7 /tmp/retroinfer-venv-ssp/bin/python scripts/phase2sys5_system_eval.py reports`",
    ]
    for path, lines in [
        (REPORT / "CODE_CHANGELOG_zh.md", changelog),
        (REPORT / "COMMANDS_AND_ENV_zh.md", commands),
    ]:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("parity")
    p.add_argument("--parity-gen-len", type=int, default=32)
    e = sub.add_parser("e2e")
    e.add_argument("--context-lens", type=lambda s: [int(x) for x in s.split(",") if x], default=[16384, 32768])
    e.add_argument("--gen-len", type=int, default=100)
    e.add_argument("--methods", type=lambda s: [x.strip() for x in s.split(",") if x.strip()], default=None)
    e.add_argument("--signexp-fast-backend", choices=[
        "torch",
        "flash",
        "triton",
        "deep_triton",
        "custom_union_refscore",
        "custom_union_gather",
        "custom_union_gather_flash",
        "candidate_union_m025",
        "candidate_union_m050",
        "candidate_union_m075",
        "candidate_union_m100",
    ], default="torch")
    e.add_argument("--profile-stages", action="store_true")
    k = sub.add_parser("kernel_numeric")
    k.add_argument("--context-lens", type=lambda s: [int(x) for x in s.split(",") if x], default=[16384, 32768])
    k.add_argument("--repeats", type=int, default=20)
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
    elif args.mode == "kernel_numeric":
        run_kernel_numeric(args)
    elif args.mode == "reports":
        write_reports()
    elif args.mode == "env":
        assert_gpu7_visible()
        write_environment_table()


if __name__ == "__main__":
    main()
