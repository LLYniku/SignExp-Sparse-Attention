#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import pandas as pd
from transformers import AutoTokenizer


SCRIPT_PATH = Path(__file__).resolve()
RETRO_ROOT = SCRIPT_PATH.parents[1]
REPO_ROOT = RETRO_ROOT.parent
REASONING_DIR = RETRO_ROOT / "benchmark" / "reasoning"
RULER_DIR = RETRO_ROOT / "benchmark" / "ruler"

sys.path.insert(0, str(RETRO_ROOT))
sys.path.insert(0, str(REASONING_DIR))
sys.path.insert(0, str(REASONING_DIR / "latex2sympy"))

from config import generate_config  # noqa: E402
from data_loader import load_data as load_reasoning_data  # noqa: E402
from parser import parse_ground_truth, parse_question  # noqa: E402
from utils import construct_prompt  # noqa: E402
from attn_hub.signexpglobal_attn import (  # noqa: E402
    _retro_default_budget_components,
    _signexpglobal_retro_default_forced_indices_and_budget,
)


ABS_TOL = 100
REL_TOL = 0.03
RETRO_STATIC_TOTAL = 68
RETRO_UPDATE_SEGMENT = 1024
RETRO_AVG_CLUSTER_SIZE = 16


@dataclass(frozen=True)
class MethodSpec:
    label: str
    attn_type: str
    estimation_budget: float = 0.0
    retro_default_budget_match: bool = True
    preserve_mode: str | None = None
    is_full: bool = False
    is_retro: bool = False
    is_quest: bool = False


METHODS = [
    MethodSpec("Full", "Full_Flash_Attn", is_full=True, retro_default_budget_match=False),
    MethodSpec("Retro(est)", "RetroInfer", estimation_budget=0.232, is_retro=True, retro_default_budget_match=False),
    MethodSpec("Retro(no-est)", "RetroInfer", estimation_budget=0.0, is_retro=True, retro_default_budget_match=False),
    MethodSpec("Native SignExpGlobalNoStaticOptimized", "SignExpGlobalNoStaticOptimized", preserve_mode="retro_no_static_gen"),
    MethodSpec("Native SignExpGlobalSteadyOptimized", "SignExpGlobalSteadyOptimized", preserve_mode="retro_steady_gen"),
    MethodSpec("Native SignExpGlobalSink4CompOptimized", "SignExpGlobalSink4CompOptimized", preserve_mode="retro_sink4_comp_gen"),
    MethodSpec("Quest optimized", "QuestNativeLikeLastPage", is_quest=True),
    MethodSpec("ExactTopK optimized", "ExactTopKOptimized", preserve_mode="retro_no_static_gen"),
    MethodSpec("Native PerHead SignExp Sink4Comp", "SignExpGlobalSink4CompPerHeadOptimized", preserve_mode="retro_sink4_comp_gen"),
    MethodSpec("Native Shared ExactTopK Sink4Comp", "SharedExactTopKSink4CompOptimized", preserve_mode="retro_sink4_comp_gen"),
    MethodSpec(
        "Native SignExpGlobalSteady64ExtraToRetrievalOptimized",
        "SignExpGlobalSteady64ExtraToRetrievalOptimized",
        preserve_mode="retro_steady64_extra_retrieval",
    ),
    MethodSpec(
        "Native SignExpGlobalSink4CompExtraToRetrievalOptimized",
        "SignExpGlobalSink4CompExtraToRetrievalOptimized",
        preserve_mode="retro_sink4_comp_extra_retrieval",
    ),
    MethodSpec(
        "Native PerHead SignExp Sink4CompExtraToRetrievalOptimized",
        "SignExpGlobalSink4CompPerHeadExtraToRetrievalOptimized",
        preserve_mode="retro_sink4_comp_perhead_extra_retrieval",
    ),
]


def sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    for row in rows[1:]:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def update_retrieval_tokens(ratio: float) -> int:
    update_centroids = max(round(RETRO_UPDATE_SEGMENT / RETRO_AVG_CLUSTER_SIZE) // 8 * 8, 8)
    update_nprobe = max(round(update_centroids * float(ratio)), 1)
    return int(update_nprobe * RETRO_AVG_CLUSTER_SIZE)


def clustered_budget_tokens(prompt_len: int, ratio: float) -> int:
    clustered = max(int(prompt_len) - RETRO_STATIC_TOTAL, 0)
    if clustered <= 0:
        return 0
    n_centroids = clustered / float(RETRO_AVG_CLUSTER_SIZE)
    nprobe = max(round(n_centroids * float(ratio)), 1)
    return int(nprobe * RETRO_AVG_CLUSTER_SIZE)


def retro_estimated_tokens(prompt_len: int, cur_len: int, estimation_budget: float) -> int:
    if estimation_budget <= 0:
        return 0
    components = _retro_default_budget_components(prompt_len, cur_len, retrieval_budget=0.018)
    if bool(components["is_full_fallback"]):
        return 0
    update_segments = int(components["update_segments"])
    return clustered_budget_tokens(prompt_len, estimation_budget) + update_segments * update_retrieval_tokens(estimation_budget)


def quest_visible_range(prompt_len: int, cur_len: int, retrieval_budget: float, chunk_size: int = 16) -> tuple[int, int, int]:
    components = _retro_default_budget_components(prompt_len, cur_len, retrieval_budget)
    if bool(components["is_full_fallback"]):
        return cur_len, cur_len, cur_len
    gen_count = max(0, cur_len - prompt_len)
    keep_gen = min(gen_count, int(components["extra_unindexed_tokens"]))
    target = int(components["target_visible_count"])
    prompt_budget = max(0, target - keep_gen)
    num_pages = math.ceil(prompt_len / chunk_size) if prompt_len > 0 else 0
    if prompt_budget <= 0 or num_pages <= 0:
        return keep_gen, keep_gen, target
    page_budget = min(max(1, math.ceil(prompt_budget / chunk_size)), num_pages)
    lower = min(prompt_len, page_budget * chunk_size) + keep_gen
    upper = min(prompt_len, (page_budget + 1) * chunk_size) + keep_gen
    return min(cur_len, lower), min(cur_len, upper), target


def method_visible(method: MethodSpec, prompt_len: int, step_idx: int, retrieval_budget: float) -> dict:
    cur_len = int(prompt_len) + int(step_idx) + 1
    components = _retro_default_budget_components(prompt_len, cur_len, retrieval_budget)
    target = int(components["target_visible_count"])
    row = {
        "kv_len": cur_len,
        "is_full_fallback": bool(components["is_full_fallback"]),
        "retro_target_visible": target,
        "retro_retrieval_tokens": int(components["retrieval_tokens"]),
        "retro_extra_unindexed_tokens": int(components["extra_unindexed_tokens"]),
        "update_segments": int(components["update_segments"]),
        "visible_tokens": target,
        "visible_lower_bound": target,
        "visible_upper_bound": target,
        "estimated_tokens": 0,
        "total_visible_plus_estimated": target,
    }
    if method.is_full:
        row.update(
            visible_tokens=cur_len,
            visible_lower_bound=cur_len,
            visible_upper_bound=cur_len,
            total_visible_plus_estimated=cur_len,
        )
        return row
    if method.is_retro:
        estimated = retro_estimated_tokens(prompt_len, cur_len, method.estimation_budget)
        row.update(
            estimated_tokens=estimated,
            total_visible_plus_estimated=target + estimated,
        )
        return row
    if method.is_quest:
        lower, upper, target_for_quest = quest_visible_range(prompt_len, cur_len, retrieval_budget)
        row.update(
            visible_tokens=target_for_quest,
            visible_lower_bound=lower,
            visible_upper_bound=upper,
            total_visible_plus_estimated=target_for_quest,
        )
        return row
    if method.preserve_mode is not None:
        _, effective_budget, _, gen_visible, _, exact_components = _signexpglobal_retro_default_forced_indices_and_budget(
            prompt_len=prompt_len,
            cur_len=cur_len,
            retrieval_budget=retrieval_budget,
            preserve_mode=method.preserve_mode,
        )
        row.update(
            visible_tokens=int(effective_budget),
            visible_lower_bound=int(effective_budget),
            visible_upper_bound=int(effective_budget),
            total_visible_plus_estimated=int(effective_budget),
            retro_extra_unindexed_tokens=int(exact_components["extra_unindexed_tokens"]),
            gen_visible_tokens=int(gen_visible),
        )
        return row
    return row


def load_reasoning_prompts(tokenizer, model_path: str, num_samples: int) -> list[dict]:
    args = SimpleNamespace(
        prompt_type="orz",
        num_shots=0,
        adapt_few_shot=False,
    )
    prompts = []
    for data_name in ["aime24", "gpqa"]:
        examples = load_reasoning_data(data_name, "test", str(REASONING_DIR / "data"), args)
        for example in examples[:num_samples]:
            example["question"] = parse_question(example, data_name)
            _, gt_ans = parse_ground_truth(example, data_name)
            example["gt_ans"] = gt_ans
            prompt = construct_prompt(example, data_name, args)
            token_ids = tokenizer(prompt, return_tensors=None, add_special_tokens=True).input_ids
            prompts.append(
                {
                    "suite": "reasoning",
                    "task": data_name,
                    "sample_id": int(example.get("idx", len(prompts))),
                    "prompt": prompt,
                    "prompt_hash": sha16(prompt),
                    "prompt_tokens": len(token_ids),
                    "model_path": model_path,
                }
            )
    return prompts


def prepare_ruler_task(output_dir: Path, task: str, context_len: int, tokenizer_path: str) -> Path | None:
    data_dir = output_dir / "ruler_prepared_data"
    cmd = [
        sys.executable,
        str(RULER_DIR / "data" / "prepare.py"),
        "--save_dir",
        str(data_dir),
        "--benchmark",
        "synthetic",
        "--task",
        task,
        "--tokenizer_path",
        tokenizer_path,
        "--tokenizer_type",
        "hf",
        "--max_seq_length",
        str(context_len),
        "--model_template_type",
        "meta-chat",
        "--num_samples",
        "1",
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{RULER_DIR / 'data'}:{env.get('PYTHONPATH', '')}"
    result = subprocess.run(cmd, cwd=str(RULER_DIR), env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    log_path = output_dir / "ruler_prepare.log"
    with log_path.open("a", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.write(result.stdout)
        f.write(result.stderr)
        f.write("\n")
    if result.returncode != 0:
        return None
    path = data_dir / task / "validation.jsonl"
    return path if path.exists() else None


def load_ruler_prompts(tokenizer, model_path: str, output_dir: Path) -> list[dict]:
    prompts = []
    tasks = [("niah_single_1", 4096), ("vt", 8192)]
    for task, context_len in tasks:
        data_file = prepare_ruler_task(output_dir, task, context_len, model_path)
        if data_file is None:
            fallback = (
                "[INST] Memorize this synthetic context. "
                + ("alpha beta gamma delta " * (context_len // 5))
                + f" What value is associated with {task}? [/INST]"
            )
            token_ids = tokenizer(fallback, return_tensors=None, add_special_tokens=True).input_ids
            prompts.append(
                {
                    "suite": "ruler",
                    "task": task,
                    "sample_id": 0,
                    "prompt": fallback,
                    "prompt_hash": sha16(fallback),
                    "prompt_tokens": min(len(token_ids), context_len),
                    "model_path": model_path,
                    "note": "fallback_prompt_prepare_failed",
                }
            )
            continue
        with data_file.open("r", encoding="utf-8") as f:
            row = json.loads(next(f))
        prompt = row["input"]
        token_ids = tokenizer(prompt, return_tensors=None, add_special_tokens=True).input_ids
        prompts.append(
            {
                "suite": "ruler",
                "task": task,
                "sample_id": int(row.get("index", 0)),
                "prompt": prompt,
                "prompt_hash": sha16(prompt),
                "prompt_tokens": len(token_ids),
                "model_path": model_path,
                "context_len": context_len,
            }
        )
    return prompts


def build_config_dump(reasoning_model: str, ruler_model: str, output_dir: Path) -> None:
    rows = {}
    for suite, model, context_len in [
        ("reasoning", reasoning_model, 65536),
        ("ruler", ruler_model, 8192),
    ]:
        rows[suite] = {}
        for method in METHODS:
            rows[suite][method.label] = generate_config(
                model,
                context_len,
                method.attn_type,
                retrieval_budget=0.018,
                estimation_budget=method.estimation_budget,
                gpu_only=False,
                force_sparse_short_input=False,
                signexp_keep_bits=2,
                signexp_gen_keep=1024,
                quest_chunk_size=16,
                quest_gen_keep=1024,
                retro_default_budget_match=method.retro_default_budget_match,
            ).get(method.attn_type, {})
    (output_dir / "preflight_config_dump.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def make_plot(csv_path: Path, output_path: Path) -> None:
    df = pd.read_csv(csv_path)
    if df.empty:
        return
    sample_key = df["suite"].astype(str) + "/" + df["task"].astype(str)
    first_sample = sample_key.iloc[0]
    view = df[sample_key == first_sample].copy()
    plt.figure(figsize=(12, 7))
    for label, group in view.groupby("method"):
        if label == "Full":
            continue
        if label.startswith("Native ") or label.startswith("Retro") or label.startswith("Quest") or label.startswith("Exact"):
            plt.plot(group["decode_step"], group["visible_tokens"], label=label, linewidth=1.3)
    plt.title(f"Preflight visible-token schedule: {first_sample}")
    plt.xlabel("decode step")
    plt.ylabel("visible tokens")
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="/tmp/reasoning_ruler_13alg_retrodefault_20260511/preflight")
    parser.add_argument("--reasoning_model", default="/workspace/datasets/models/DeepSeek-R1-Distill-Llama-8B")
    parser.add_argument("--ruler_model", default="/models/Llama-3.1-8B-Instruct")
    parser.add_argument("--reasoning_samples_per_task", type=int, default=1)
    parser.add_argument("--max_steps", type=int, default=128)
    parser.add_argument("--long_output_steps", type=int, default=1152)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reasoning_tokenizer = AutoTokenizer.from_pretrained(args.reasoning_model, trust_remote_code=True)
    ruler_tokenizer = AutoTokenizer.from_pretrained(args.ruler_model, trust_remote_code=True)

    samples = []
    samples.extend(load_reasoning_prompts(reasoning_tokenizer, args.reasoning_model, args.reasoning_samples_per_task))
    samples.extend(load_ruler_prompts(ruler_tokenizer, args.ruler_model, output_dir))

    prompt_rows = []
    for sample in samples:
        for method in METHODS:
            prompt_rows.append(
                {
                    "suite": sample["suite"],
                    "task": sample["task"],
                    "sample_id": sample["sample_id"],
                    "method": method.label,
                    "attn_type": method.attn_type,
                    "model_path": sample["model_path"],
                    "prompt_hash": sample["prompt_hash"],
                    "prompt_tokens": sample["prompt_tokens"],
                    "note": sample.get("note", ""),
                }
            )
    write_csv(output_dir / "preflight_prompt_check.csv", prompt_rows)

    step_rows = []
    steps = list(range(args.max_steps))
    if args.long_output_steps > args.max_steps:
        steps.extend([255, 511, 767, 1023, 1024, args.long_output_steps - 1])
    steps = sorted(set(x for x in steps if x >= 0))
    for sample in samples:
        for step_idx in steps:
            for method in METHODS:
                visible = method_visible(method, int(sample["prompt_tokens"]), step_idx, retrieval_budget=0.018)
                step_rows.append(
                    {
                        "suite": sample["suite"],
                        "task": sample["task"],
                        "sample_id": sample["sample_id"],
                        "method": method.label,
                        "attn_type": method.attn_type,
                        "decode_step": step_idx,
                        "prompt_tokens": int(sample["prompt_tokens"]),
                        **visible,
                    }
                )
    visible_csv = output_dir / "preflight_visible_by_step.csv"
    write_csv(visible_csv, step_rows)

    df = pd.DataFrame(step_rows)
    baseline = df[df["method"] == "Retro(no-est)"][
        ["suite", "task", "sample_id", "decode_step", "visible_tokens"]
    ].rename(columns={"visible_tokens": "retro_no_est_visible_tokens"})
    merged = df.merge(baseline, on=["suite", "task", "sample_id", "decode_step"], how="left")
    merged["abs_diff"] = (merged["visible_tokens"] - merged["retro_no_est_visible_tokens"]).abs()
    merged["rel_diff"] = merged["abs_diff"] / merged["retro_no_est_visible_tokens"].clip(lower=1)
    merged["within_tolerance"] = (merged["abs_diff"] <= ABS_TOL) | (merged["rel_diff"] <= REL_TOL)
    match_cols = [
        "suite",
        "task",
        "sample_id",
        "method",
        "decode_step",
        "prompt_tokens",
        "visible_tokens",
        "visible_lower_bound",
        "visible_upper_bound",
        "retro_no_est_visible_tokens",
        "abs_diff",
        "rel_diff",
        "within_tolerance",
    ]
    merged[match_cols].to_csv(output_dir / "preflight_visible_match.csv", index=False)

    summary = (
        merged.groupby(["suite", "task", "method"], as_index=False)
        .agg(
            mean_visible=("visible_tokens", "mean"),
            p50_visible=("visible_tokens", "median"),
            mean_abs_diff=("abs_diff", "mean"),
            p50_abs_diff=("abs_diff", "median"),
            p75_abs_diff=("abs_diff", lambda x: float(x.quantile(0.75))),
            p95_abs_diff=("abs_diff", lambda x: float(x.quantile(0.95))),
            max_abs_diff=("abs_diff", "max"),
            mean_rel_diff=("rel_diff", "mean"),
            pass_rate=("within_tolerance", "mean"),
        )
    )
    summary.to_csv(output_dir / "preflight_visible_by_step_summary.csv", index=False)

    gen_rows = [
        {
            "suite": sample["suite"],
            "task": sample["task"],
            "sample_id": sample["sample_id"],
            "preflight_steps": args.max_steps,
            "long_schedule_checked_to_step": max(steps),
            "prompt_tokens": sample["prompt_tokens"],
        }
        for sample in samples
    ]
    write_csv(output_dir / "preflight_generation_length.csv", gen_rows)

    build_config_dump(args.reasoning_model, args.ruler_model, output_dir)
    make_plot(visible_csv, output_dir / "preflight_visible_by_step.png")

    failing = summary[(summary["pass_rate"] < 1.0) & (~summary["method"].isin(["Full", "Retro(est)"]))]
    lines = [
        "# Reasoning/RULER 13-row preflight summary",
        "",
        f"- Output root: `{output_dir}`",
        f"- Methods: {len(METHODS)} rows = Full + 12 non-Full",
        f"- Tolerance: abs diff <= {ABS_TOL} OR rel diff <= {REL_TOL:.0%}",
        f"- Samples checked: {len(samples)}",
        f"- Decode steps checked: {len(steps)}; max step={max(steps)}",
        f"- Failing non-Full/non-Retro-est summary rows: {len(failing)}",
        "",
        "## Files",
        "",
        "- `preflight_prompt_check.csv`: prompt hash/token length by sample and method.",
        "- `preflight_visible_by_step.csv`: expected visible-token schedule by sample/method/step.",
        "- `preflight_visible_match.csv`: per-step diff against Retro(no-est).",
        "- `preflight_visible_by_step_summary.csv`: mean/p50/p75/p95 visible-token diff summary.",
        "- `preflight_generation_length.csv`: planned preflight generation length checks.",
        "- `preflight_config_dump.json`: generated config for each method.",
        "- `preflight_visible_by_step.png`: visible-token curve for the first sample.",
        "",
        "## Gate",
        "",
    ]
    if len(failing) == 0:
        lines.append("PASS: all checked non-Full methods are within visible-token tolerance against Retro(no-est).")
    else:
        lines.append("FAIL: some method/task rows exceed visible-token tolerance; inspect `preflight_visible_by_step_summary.csv`.")
    (output_dir / "preflight_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
