import os
import sys
import torch
import json
from tqdm import tqdm
import numpy as np
import random
import argparse
import math

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.append(PROJECT_ROOT)
from model_hub import LlamaModel, QwenModel, add_model_args
from model_hub.LLM import collect_active_eos_ids, decode_token_texts

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from config import add_config_args, generate_config

LOCAL_LONGBENCH_ROOT = os.environ.get("LONGBENCH_LOCAL_ROOT", "/workspace/datasets/longbench/data")
RESULT_ROOT = os.environ.get("RETRO_LONGBENCH_RESULT_ROOT", "results")


model2path = json.load(open("config/model2path.json", "r"))
model2maxlen = json.load(open("config/model2maxlen.json", "r"))
# we design specific prompt format and max generation length for each task, feel free to modify them to optimize model output
dataset2prompt = json.load(open("config/dataset2prompt.json", "r"))
dataset2maxlen = json.load(open("config/dataset2maxlen.json", "r"))

NOZH16_DATASETS = [
    "qasper",
    "multifieldqa_en",
    "narrativeqa",
    "hotpotqa",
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

TEXT_STOP_MARKERS = [
    "</s>",
    "<|end_of_text|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<|im_end|>",
    "<|endoftext|>",
    "user:",
    "assistant:",
    "USER:",
    "ASSISTANT:",
]


FULL_SELECTOR_METHOD_SPECS = {
    "retro_no_est": {
        "output_slug": "retro_no_est_approx",
        "label": "Retro(no-est) approx",
        "attn_type": "RetroInfer",
        "approx": True,
    },
    "quest_optimized": {
        "output_slug": "quest_optimized",
        "label": "Quest optimized",
        "attn_type": "QuestNativeLikeLastPage",
        "approx": False,
    },
    "exact_topk_optimized": {
        "output_slug": "exact_topk_optimized",
        "label": "ExactTopK optimized",
        "attn_type": "ExactTopKOptimized",
        "approx": False,
    },
    "signexp_global_steady": {
        "output_slug": "signexp_global_steady",
        "label": "Native SignExpGlobalSteadyOptimized",
        "attn_type": "SignExpGlobalSteadyOptimized",
        "approx": False,
    },
    "signexp_global_sink4comp": {
        "output_slug": "signexp_global_sink4comp",
        "label": "Native SignExpGlobalSink4CompOptimized",
        "attn_type": "SignExpGlobalSink4CompOptimized",
        "approx": False,
    },
    "signexp_perhead_sink4comp": {
        "output_slug": "signexp_perhead_sink4comp",
        "label": "Native PerHead SignExp Sink4Comp",
        "attn_type": "SignExpGlobalSink4CompPerHeadOptimized",
        "approx": False,
    },
}

ANSWER_ORACLE_ATTN_TYPES = {
    "AnswerOracleLowMassShared",
    "AnswerOracleHighMassNonanswerShared",
    "AnswerOracleRandomMatchedShared",
    "AnswerOracleRandomPerHeadStatic",
    "AnswerOracleRandomGlobalShared",
    "AnswerOracleRandomLayerShared",
    "AnswerShareSumMinShared",
    "AnswerShareMeanMaxMinSharedLam1p00",
}


def normalize_answers(answers) -> list[str]:
    if answers is None:
        return []
    if isinstance(answers, str):
        return [answers]
    normalized = []
    for answer in answers:
        if isinstance(answer, str):
            normalized.append(answer)
        elif isinstance(answer, (list, tuple)):
            normalized.extend(str(x) for x in answer if str(x))
        elif answer is not None:
            normalized.append(str(answer))
    return [x for x in normalized if x]


def eos_value_to_jsonable(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        return [eos_value_to_jsonable(item) for item in value]
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def count_text_stop_markers(text: str) -> dict[str, int]:
    return {marker: int(str(text).count(marker)) for marker in TEXT_STOP_MARKERS}


def prediction_token_len(tokenizer, text: str) -> int:
    try:
        return int(len(tokenizer(str(text), add_special_tokens=False)["input_ids"]))
    except Exception:
        return -1


def locate_answer_token_positions(tokenizer, prompt: str, answers) -> dict:
    answer_strings = normalize_answers(answers)
    matches = []
    for answer in answer_strings:
        start = 0
        while True:
            idx = prompt.find(answer, start)
            if idx < 0:
                break
            matches.append(
                {
                    "answer": answer,
                    "char_start": int(idx),
                    "char_end": int(idx + len(answer)),
                }
            )
            start = idx + max(len(answer), 1)
    if not matches:
        prompt_lower = prompt.lower()
        for answer in answer_strings:
            answer_lower = answer.lower()
            idx = prompt_lower.find(answer_lower)
            if idx >= 0:
                matches.append(
                    {
                        "answer": answer,
                        "char_start": int(idx),
                        "char_end": int(idx + len(answer)),
                        "casefold_match": True,
                    }
                )
                break
    if not matches:
        raise RuntimeError(f"Could not align any gold answer in prompt: {answer_strings}")

    chosen = matches[0]
    char_start = int(chosen["char_start"])
    char_end = int(chosen["char_end"])
    try:
        encoded = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=True)
        alignment_method = "offset_mapping"
        offsets = encoded["offset_mapping"]
        input_ids = encoded["input_ids"]
        answer_positions = []
        answer_token_ids = []
        for pos, span in enumerate(offsets):
            start, end = int(span[0]), int(span[1])
            if end <= start:
                continue
            if start < char_end and end > char_start:
                answer_positions.append(int(pos))
                answer_token_ids.append(int(input_ids[pos]))
    except Exception:
        prefix_ids = tokenizer(prompt[:char_start], add_special_tokens=True)["input_ids"]
        answer_ids = tokenizer(prompt[char_start:char_end], add_special_tokens=False)["input_ids"]
        start_pos = len(prefix_ids)
        answer_positions = list(range(start_pos, start_pos + len(answer_ids)))
        answer_token_ids = [int(x) for x in answer_ids]
        alignment_method = "prefix_fallback"

    if not answer_positions:
        raise RuntimeError(f"Gold answer matched chars {char_start}:{char_end}, but no tokenizer positions were found")
    return {
        "answers": answer_strings,
        "chosen_answer": chosen["answer"],
        "exact_match_count": int(len(matches)),
        "char_start": char_start,
        "char_end": char_end,
        "answer_positions": answer_positions,
        "answer_token_ids": answer_token_ids,
        "answer_token_text": [
            tokenizer.decode([token_id], skip_special_tokens=False)
            for token_id in answer_token_ids
        ],
        "alignment_method": alignment_method,
        "all_matches": matches,
    }


def build_c21_token_priors(tokenizer, input_ids: torch.Tensor) -> dict[str, list[float]]:
    ids = [int(x) for x in input_ids.detach().cpu().tolist()]
    counts: dict[int, int] = {}
    for token_id in ids:
        counts[token_id] = counts.get(token_id, 0) + 1
    noise_prior: list[float] = []
    generic_prior: list[float] = []
    for token_id in ids:
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        stripped = text.strip()
        noise = 0.0
        if not stripped:
            noise += 1.5
        if stripped and all(not ch.isalnum() for ch in stripped):
            noise += 1.2
        if stripped.isdigit():
            noise += 0.8
        if len(stripped) == 1 and not stripped.isalnum():
            noise += 0.6
        if stripped.lower() in {"title", "passage", "question", "answer", "context"}:
            noise += 0.5
        freq = counts.get(token_id, 1)
        generic = math.log1p(float(freq))
        if freq >= 3:
            noise += min(2.0, math.log(float(freq)))
        noise_prior.append(float(noise))
        generic_prior.append(float(generic))
    return {
        "noise_prior": noise_prior,
        "generic_prior": generic_prior,
    }


def parse_full_selector_methods(value: str) -> list[str]:
    value = str(value or "all").strip()
    if not value or value == "all":
        return list(FULL_SELECTOR_METHOD_SPECS)
    methods = []
    for part in value.split(","):
        method = part.strip()
        if not method:
            continue
        if method not in FULL_SELECTOR_METHOD_SPECS:
            raise ValueError(f"Unsupported full selector method: {method}")
        methods.append(method)
    if not methods:
        raise ValueError("Expected at least one --full_selector_methods entry")
    return methods


def build_full_selector_method_configs(args, model_name: str, context_len: int) -> dict:
    method_configs = {}
    for source_method in args._full_selector_methods:
        spec = FULL_SELECTOR_METHOD_SPECS[source_method]
        selector_attn_type = spec["attn_type"]
        if source_method == "retro_no_est":
            selector_config = {
                "retrieval_budget": 0.018,
                "estimation_budget": 0.0,
                "force_sparse_short_input": True,
            }
        else:
            selector_full_config = generate_config(
                model2path[model_name],
                context_len,
                selector_attn_type,
                retrieval_budget=0.018,
                estimation_budget=0.0,
                force_sparse_short_input=True,
                signexp_keep_bits=2,
                signexp_gen_keep=1024,
                quest_chunk_size=16,
                quest_gen_keep=1024,
                retro_default_budget_match=True,
            )
            selector_config = selector_full_config.get(selector_attn_type, {})
        method_configs[spec["output_slug"]] = {
            "source_method": source_method,
            "label": spec["label"],
            "attn_type": selector_attn_type,
            "approx": bool(spec["approx"]),
            "config": selector_config,
        }
    return method_configs


def parse_args(args=None):
    parser = argparse.ArgumentParser()
    # overwrite model_name argument
    parser.add_argument('--model', type=str, default="llama-3-8b-1048k", 
                        choices=["llama-3-8b-1048k", "qwen2.5-7b", "llama-3.1-8b", "qwen2.5-72b"])
    parser.add_argument('--e', action='store_true', help="Evaluate on LongBench-E")
    parser.add_argument('--task', type=str, required=True,
                        help="task name, comma-separated tasks, or all_nozh16. work when --e is false")
    parser.add_argument("--num_examples", type=int, default=-1, help="num of example to evaluate. -1 for all.")
    parser.add_argument("--sample_ids", type=str, default="",
                        help="Comma-separated original dataset sample ids to run. Keeps isolated audit runs from touching full-task outputs.")
    parser.add_argument("--extract_budget_stats", action="store_true",
                        help="Extract per-sample exact and estimated token budgets from the original RetroInfer implementation.")
    parser.add_argument("--budget_stats_dir", type=str, default="results/budget",
                        help="Output root for per-sample budget extraction.")
    parser.add_argument("--topk_overlap_stat", action="store_true",
                        help="Record exact-topk overlap/mass statistics from the native RetroInfer cache.")
    parser.add_argument("--topk_overlap_dir", type=str, default="results/topk_overlap",
                        help="Output root for native RetroInfer topk-overlap statistics.")
    parser.add_argument("--topk_overlap_gen_keep", type=int, default=1024,
                        help="Generated tokens forced visible for topk-overlap accounting.")
    parser.add_argument("--topk_overlap_method_name", type=str, default="retro_no_est_native",
                        help="Method name used in topk-overlap output paths.")
    parser.add_argument("--selector_probe", action="store_true",
                        help="Analysis-only selector probe for sign-only and SignExp bit sweeps on the native RetroInfer trajectory.")
    parser.add_argument("--selector_probe_dir", type=str, default="results/selector_probe",
                        help="Output root for selector-probe summaries.")
    parser.add_argument("--selector_probe_bits", type=str, default="2,3,4",
                        help="Comma-separated SignExp keep-bit values to probe, e.g. 2,3,4.")
    parser.add_argument("--selector_probe_candidate_multipliers", type=str, default="1,2,4",
                        help="Comma-separated candidate multipliers against the reference exact top-k size.")
    parser.add_argument("--selector_probe_signexp_dtype", type=str, default="fp16",
                        choices=["fp16", "bf16", "both"],
                        help="Bit format to probe for SignExp truncation. Default matches the current native SignExp implementation.")
    parser.add_argument("--selector_probe_gen_keep", type=int, default=1024,
                        help="Generated tokens treated as forced-visible and excluded from prompt-side selector quality accounting.")
    parser.add_argument("--selector_probe_method_name", type=str, default="retro_native_selector_probe",
                        help="Method name used in selector-probe output paths.")
    parser.add_argument("--selector_lut_compare", action="store_true",
                        help="Analysis-only comparison of direct ternary LUT and A/S LUT SignExp-b2 selectors.")
    parser.add_argument("--selector_lut_dir", type=str, default="results/selector_lut",
                        help="Output root for selector LUT comparison summaries.")
    parser.add_argument("--selector_lut_group_sizes", type=str, default="4,8",
                        help="Comma-separated LUT group sizes, e.g. 4,8.")
    parser.add_argument("--selector_lut_methods", type=str, default="direct_ternary,as",
                        help="Comma-separated LUT methods: direct_ternary,as.")
    parser.add_argument("--selector_lut_timing_records", type=int, default=64,
                        help="Number of native record calls per sample to CUDA-synchronize and time for LUT scoring.")
    parser.add_argument("--selector_lut_method_name", type=str, default="retro_native_selector_lut_compare",
                        help="Method name used in selector-LUT output paths.")
    parser.add_argument("--selector_fixed_sink_keep", type=int, default=0,
                        help="Analysis mode: always keep the first N sink prompt tokens, and use the remaining budget on non-sink tokens.")
    parser.add_argument("--stop_on_eos", action="store_true",
                        help="Stop generation on EOS. Default preserves the original native runner ignore_eos=True behavior.")
    parser.add_argument("--visible_audit", action="store_true",
                        help="Write analysis-only visible-token audit records.")
    parser.add_argument("--visible_audit_dir", type=str, default="results/visible_audit",
                        help="Output root for analysis-only visible-token audit records.")
    parser.add_argument("--visible_audit_manifest", type=str, default="",
                        help="Manifest JSONL with task/sample_id/target_decode_steps for visible-token audit.")
    parser.add_argument("--visible_audit_method_name", type=str, default="",
                        help="Optional method label used in visible-token audit output paths.")
    parser.add_argument("--visible_audit_compact", action="store_true",
                        help="Store per-record split counts/masses without large token-level audit arrays.")
    parser.add_argument("--full_selector_audit", action="store_true",
                        help="When using Full_Flash_Attn, audit sparse selectors on the Full trajectory without changing outputs.")
    parser.add_argument("--full_selector_methods", type=str, default="all",
                        help="Comma-separated Full trajectory selector slugs, or all.")
    parser.add_argument("--full_selector_audit_dir", type=str, default="results/full_selector_audit",
                        help="Output root for Full trajectory selector audit records.")
    parser.add_argument("--full_selector_audit_compact", action="store_true",
                        help="Store Full selector audit without token-level detail arrays.")
    parser.add_argument("--full_selector_probe", action="store_true",
                        help="When using Full_Flash_Attn, run the native selector probe on the Full trajectory without changing outputs.")
    parser.add_argument("--full_selector_probe_dir", type=str, default="results/full_selector_probe",
                        help="Output root for Full trajectory selector-probe summaries.")
    parser.add_argument("--full_selector_probe_method_name", type=str, default="full_trajectory_selector_probe",
                        help="Method name used in Full trajectory selector-probe output paths.")
    parser.add_argument("--max_new_tokens_override", type=int, default=-1,
                        help="Analysis-only override for max_new_tokens. Default keeps dataset2maxlen unchanged.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for repeatability checks.")
    parser.add_argument("--c25_mass_dump", action="store_true",
                        help="Dump Full attention step0 prompt-token probabilities for Phase2-C25.")
    parser.add_argument("--c25_mass_dump_dir", type=str, default="results/c25_mass_dump",
                        help="Output directory for Phase2-C25 Full step0 mass dump.")

    parser = add_model_args(parser)
    parser = add_config_args(parser)

    return parser.parse_args(args)


def get_pred(llm, data, max_new_tokens, prompt_format, model_name, out_path, args, dataset_name, sample_offset=0):
    for local_idx, json_obj in enumerate(tqdm(data)):
        sample_id = int(json_obj.get("_audit_sample_id", sample_offset + local_idx))
        prompt = prompt_format.format(**json_obj)
        answer_alignment = None

        inputs = llm.tokenizer([prompt], return_tensors="pt", padding=True)
        input_ids = inputs.input_ids
        attention_masks = inputs.attention_mask
        active_eos_ids = collect_active_eos_ids(
            tokenizer=llm.tokenizer,
            config=getattr(llm, "config", None),
            generation_config=getattr(llm, "generation_config", None),
        )
        active_eos_texts = decode_token_texts(llm.tokenizer, active_eos_ids)
        if local_idx == 0:
            print(
                "Active EOS ids/texts:",
                list(zip(active_eos_ids, active_eos_texts)),
                "tokenizer=",
                eos_value_to_jsonable(getattr(llm.tokenizer, "eos_token_id", None)),
                "config=",
                eos_value_to_jsonable(getattr(getattr(llm, "config", None), "eos_token_id", None)),
                "generation_config=",
                eos_value_to_jsonable(getattr(getattr(llm, "generation_config", None), "eos_token_id", None)),
            )

        attn_config = generate_config(
            model2path[model_name], 
            input_ids.shape[1], 
            attn_type,
            retrieval_budget=args.retrieval_budget,
            estimation_budget=args.estimation_budget,
            force_sparse_short_input=args.force_sparse_short_input,
            signexp_keep_bits=args.signexp_keep_bits,
            signexp_gen_keep=args.signexp_gen_keep,
            quest_chunk_size=args.quest_chunk_size,
            quest_gen_keep=args.quest_gen_keep,
            retro_default_budget_match=args.retro_default_budget_match,
            c21_selector_rule=args.c21_selector_rule,
            c21_selector_alpha=args.c21_selector_alpha,
            c21_selector_beta=args.c21_selector_beta,
            c21_selector_gamma=args.c21_selector_gamma,
            c21_selector_anchor_frac=args.c21_selector_anchor_frac,
            c21_selector_halo_width=args.c21_selector_halo_width,
            c21_selector_use_idf=args.c21_selector_use_idf,
            c21_signexp_score_mode=args.c21_signexp_score_mode,
            answer_oracle_random_seed=args.answer_oracle_random_seed,
            selfindex_normalize=args.selfindex_normalize,
            selfindex_full_precision_tokens=args.selfindex_full_precision_tokens,
            c25_selection_file=args.c25_selection_file,
        )
        if args.visible_audit or attn_type in ANSWER_ORACLE_ATTN_TYPES:
            answer_alignment = locate_answer_token_positions(
                llm.tokenizer,
                prompt,
                json_obj.get("answers"),
            )
        if attn_type == "SignExpC21SweepSink4CompOptimized":
            priors = build_c21_token_priors(llm.tokenizer, input_ids[0])
            signexp_config = attn_config.setdefault(attn_type, {})
            signexp_config.update(
                {
                    "selector_noise_prior_by_sample": [priors["noise_prior"]],
                    "selector_generic_prior_by_sample": [priors["generic_prior"]],
                    "dataset": dataset_name,
                    "model_name": model_name,
                    "sample_id": sample_id,
                    "sample_ids": [sample_id],
                }
            )
        if attn_type in ANSWER_ORACLE_ATTN_TYPES:
            oracle_config = attn_config.setdefault(attn_type, {})
            oracle_config.update(
                {
                    "answer_positions": answer_alignment["answer_positions"],
                    "answer_alignment": answer_alignment,
                    "dataset": dataset_name,
                    "model_name": model_name,
                    "sample_id": sample_id,
                    "sample_ids": [sample_id],
                }
            )
        if args.signexp_layer_step_log and attn_type.startswith("SignExpGlobal"):
            signexp_config = attn_config.setdefault(attn_type, {})
            signexp_config.update(
                {
                    "layer_step_log": True,
                    "layer_step_log_dir": args.signexp_layer_step_log_dir,
                    "dataset": dataset_name,
                    "model_name": model_name,
                    "method_name": attn_type,
                    "sample_id": sample_id,
                    "sample_ids": [sample_id],
                }
            )

        llm.budget_context = None
        if args.extract_budget_stats and attn_type == "RetroInfer":
            llm.budget_context = {
                "output_root": os.path.join(args.budget_stats_dir, model_name, dataset_name, attn_type),
                "dataset": dataset_name,
                "model_name": model_name,
                "attn_type": attn_type,
                "sample_id": sample_id,
                "prompt_tokens": int(input_ids.shape[1]),
                "extra": {
                    "answers": json_obj.get("answers"),
                    "length": json_obj.get("length"),
                    "all_classes": json_obj.get("all_classes"),
                },
            }
        llm.topk_overlap_context = None
        if args.topk_overlap_stat and attn_type == "RetroInfer":
            llm.topk_overlap_context = {
                "output_root": args.topk_overlap_dir,
                "method_name": args.topk_overlap_method_name,
                "dataset": dataset_name,
                "model_name": model_name,
                "sample_id": sample_id,
                "prompt_tokens": int(input_ids.shape[1]),
                "gen_keep": int(args.topk_overlap_gen_keep),
                "extra": {
                    "answers": json_obj.get("answers"),
                    "length": json_obj.get("length"),
                    "all_classes": json_obj.get("all_classes"),
                },
            }
        llm.selector_probe_context = None
        if (args.selector_probe or args.selector_lut_compare) and attn_type == "RetroInfer":
            selector_output_root = (
                args.selector_lut_dir if args.selector_lut_compare else args.selector_probe_dir
            )
            selector_method_name = (
                args.selector_lut_method_name
                if args.selector_lut_compare
                else args.selector_probe_method_name
            )
            llm.selector_probe_context = {
                "output_root": selector_output_root,
                "method_name": selector_method_name,
                "dataset": dataset_name,
                "model_name": model_name,
                "sample_id": sample_id,
                "prompt_tokens": int(input_ids.shape[1]),
                "signexp_bits": args._selector_probe_bits,
                "candidate_multipliers": args._selector_probe_candidate_multipliers,
                "signexp_dtypes": args._selector_probe_signexp_dtypes,
                "gen_keep": int(args.selector_probe_gen_keep),
                "selector_lut_compare": bool(args.selector_lut_compare),
                "selector_lut_group_sizes": args._selector_lut_group_sizes,
                "selector_lut_methods": args._selector_lut_methods,
                "selector_lut_timing_records": int(args.selector_lut_timing_records),
                "fixed_sink_keep": int(args.selector_fixed_sink_keep),
                "extra": {
                    "answers": json_obj.get("answers"),
                    "length": json_obj.get("length"),
                    "all_classes": json_obj.get("all_classes"),
                    "selector_probe_note": (
                        "Analysis-only probe on the same native RetroInfer trajectory; "
                        "does not alter attention outputs."
                    ),
                    "selector_lut_compare": bool(args.selector_lut_compare),
                    "fixed_sink_keep": int(args.selector_fixed_sink_keep),
                },
            }
        llm.visible_audit_context = None
        if args.visible_audit:
            target_steps = getattr(args, "_visible_audit_steps", {}).get(
                (dataset_name, sample_id),
                [],
            )
            llm.visible_audit_context = {
                "output_root": args.visible_audit_dir,
                "method_name": args.visible_audit_method_name or attn_type,
                "dataset": dataset_name,
                "model_name": model_name,
                "sample_id": sample_id,
                "prompt_tokens": int(input_ids.shape[1]),
                "target_steps": target_steps,
                "store_token_details": not bool(args.visible_audit_compact),
                "extra": {
                    "answers": json_obj.get("answers"),
                    "length": json_obj.get("length"),
                    "all_classes": json_obj.get("all_classes"),
                    "target_steps": target_steps,
                    "visible_audit_compact": bool(args.visible_audit_compact),
                    "answer_alignment": answer_alignment,
                },
            }
        llm.full_selector_audit_context = None
        if args.full_selector_audit:
            target_steps = getattr(args, "_visible_audit_steps", {}).get(
                (dataset_name, sample_id),
                [],
            )
            llm.full_selector_audit_context = {
                "output_root": args.full_selector_audit_dir,
                "method_configs": build_full_selector_method_configs(
                    args,
                    model_name,
                    int(input_ids.shape[1]),
                ),
                "dataset": dataset_name,
                "model_name": model_name,
                "sample_id": sample_id,
                "prompt_tokens": int(input_ids.shape[1]),
                "target_steps": target_steps,
                "store_token_details": not bool(args.full_selector_audit_compact),
                "extra": {
                    "answers": json_obj.get("answers"),
                    "length": json_obj.get("length"),
                    "all_classes": json_obj.get("all_classes"),
                    "target_steps": target_steps,
                    "full_selector_audit_compact": bool(args.full_selector_audit_compact),
                    "full_trajectory_note": (
                        "Full_Flash_Attn decides generation; selectors are analysis-only and do not alter outputs."
                    ),
                },
            }
        llm.full_selector_probe_context = None
        if args.full_selector_probe:
            llm.full_selector_probe_context = {
                "output_root": args.full_selector_probe_dir,
                "method_name": args.full_selector_probe_method_name,
                "dataset": dataset_name,
                "model_name": model_name,
                "sample_id": sample_id,
                "prompt_tokens": int(input_ids.shape[1]),
                "signexp_bits": args._selector_probe_bits,
                "candidate_multipliers": args._selector_probe_candidate_multipliers,
                "signexp_dtypes": args._selector_probe_signexp_dtypes,
                "gen_keep": int(args.selector_probe_gen_keep),
                "selector_lut_group_sizes": args._selector_lut_group_sizes,
                "selector_lut_methods": args._selector_lut_methods,
                "selector_lut_timing_records": int(args.selector_lut_timing_records),
                "fixed_sink_keep": int(args.selector_fixed_sink_keep),
                "record_dense_signexp_selectors": False,
                "retrieval_budget": float(args.retrieval_budget),
                "extra": {
                    "answers": json_obj.get("answers"),
                    "length": json_obj.get("length"),
                    "all_classes": json_obj.get("all_classes"),
                    "full_selector_probe_note": (
                        "Full_Flash_Attn decides generation; selector probe is analysis-only "
                        "and does not alter attention outputs."
                    ),
                    "fixed_sink_keep": int(args.selector_fixed_sink_keep),
                    "top1_miss_note": (
                        "When fixed_sink_keep > 0, top1_miss/top8/top32 are measured on "
                        "the non-sink prompt region selected by the dynamic selector budget."
                    ),
                },
            }
        llm.c25_mass_dump_context = None
        if args.c25_mass_dump:
            llm.c25_mass_dump_context = {
                "output_dir": args.c25_mass_dump_dir,
                "target_step": 0,
                "overwrite": True,
                "dataset": dataset_name,
                "model_name": model_name,
                "sample_id": sample_id,
                "prompt_tokens": int(input_ids.shape[1]),
            }

        out = llm.generate(
            attention_type=attn_type,
            inputs_ids=input_ids.to(llm.layers[0].device),
            attention_masks=attention_masks.to(llm.layers[0].device),
            max_new_length=max_new_tokens, 
            attn_config=attn_config,
            do_sample=False,
            ignore_eos=not args.stop_on_eos
        )

        output = llm.tokenizer.batch_decode(out, skip_special_tokens=True)
        pred = output[0]
        text_stop_markers = count_text_stop_markers(pred)
        pred_token_len = prediction_token_len(llm.tokenizer, pred)
        
        torch.cuda.empty_cache()
        
        print("Chunked generation:", pred[:50])

        with open(out_path, "a", encoding="utf-8") as f:
            json.dump(
                {
                    "pred": pred, 
                    "answers": json_obj["answers"], 
                    "all_classes": json_obj["all_classes"], 
                    "length": json_obj["length"],
                    "sample_id": sample_id,
                    "model": model_name,
                    "dataset": dataset_name,
                    "attn_type": attn_type,
                    "max_new_tokens": int(max_new_tokens),
                    "prompt_tokens": int(input_ids.shape[1]),
                    "tokenizer_eos_token_id": eos_value_to_jsonable(getattr(llm.tokenizer, "eos_token_id", None)),
                    "config_eos_token_id": eos_value_to_jsonable(getattr(getattr(llm, "config", None), "eos_token_id", None)),
                    "generation_config_eos_token_id": eos_value_to_jsonable(getattr(getattr(llm, "generation_config", None), "eos_token_id", None)),
                    "eos_token_ids_active": getattr(llm, "last_generation_active_eos_ids", active_eos_ids),
                    "eos_token_texts_active": getattr(llm, "last_generation_active_eos_texts", active_eos_texts),
                    "budget_summary": llm.last_budget_summary if args.extract_budget_stats else None,
                    "topk_overlap_summary_file": (
                        llm.last_topk_overlap_summary.get("summary_file")
                        if args.topk_overlap_stat and llm.last_topk_overlap_summary is not None
                        else None
                    ),
                    "selector_probe_summary_file": (
                        llm.last_selector_probe_summary.get("summary_file")
                        if (args.selector_probe or args.selector_lut_compare)
                        and llm.last_selector_probe_summary is not None
                        else None
                    ),
                    "visible_audit_summary_file": (
                        llm.last_visible_audit_summary.get("audit_file")
                        if args.visible_audit and llm.last_visible_audit_summary is not None
                        else None
                    ),
                    "answer_alignment": answer_alignment,
                    "stop_on_eos": bool(args.stop_on_eos),
                    "ignore_eos": not bool(args.stop_on_eos),
                    "generated_new_tokens": getattr(llm, "last_generated_new_tokens", None),
                    "generation_stop_reason": getattr(llm, "last_generation_stop_reason", None),
                    "eos_observed": getattr(llm, "last_generation_eos_observed", None),
                    "generation_stop_eos_token_id": getattr(llm, "last_generation_stop_eos_token_id", None),
                    "generation_stop_eos_token_text": getattr(llm, "last_generation_stop_eos_token_text", None),
                    "text_stop_markers": text_stop_markers,
                    "prediction_char_len": int(len(pred)),
                    "prediction_token_len": pred_token_len,
                    "full_selector_audit_summary_files": (
                        {
                            name: summary.get("audit_file")
                            for name, summary in llm.last_full_selector_audit_summary.items()
                        }
                        if args.full_selector_audit and llm.last_full_selector_audit_summary is not None
                        else None
                    ),
                    "full_selector_probe_summary_file": (
                        llm.last_full_selector_probe_summary.get("summary_file")
                        if args.full_selector_probe and llm.last_full_selector_probe_summary is not None
                        else None
                    ),
                }, 
                f, 
                ensure_ascii=False
            )
            f.write('\n')


def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)


def load_local_dataset(dataset_name):
    data_path = os.path.join(LOCAL_LONGBENCH_ROOT, f"{dataset_name}.jsonl")
    if not os.path.exists(data_path):
        return None

    data = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))

    print(f"Loaded local dataset: {data_path} ({len(data)} examples)")
    return data


def load_model(model_path, max_len, dtype, device):
    if not os.path.isabs(model_path):
        local_model_path = os.path.join(PROJECT_ROOT, model_path)
        if os.path.exists(local_model_path):
            model_path = local_model_path

    if 'Llama' in model_path:
        llm = LlamaModel(model_path,
            max_length=max_len,
            dtype=dtype,
            device_map=device)
    elif 'Qwen' in model_path:
        llm = QwenModel(model_path,
            max_length=max_len,
            dtype=dtype,
            device_map=device)
    else:
        raise ValueError(f"Unsupported model: {model_path}")

    llm.tokenizer.pad_token = llm.tokenizer.eos_token
    llm.tokenizer.padding_side = "left"
    
    return llm


def parse_sample_ids(value: str) -> list[int] | None:
    value = str(value or "").strip()
    if not value:
        return None
    ids = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        ids.append(int(part))
    return ids


def parse_int_list(value: str) -> list[int]:
    items = []
    for part in str(value or "").split(","):
        part = part.strip()
        if part:
            items.append(int(part))
    if not items:
        raise ValueError(f"Expected at least one integer in list: {value!r}")
    return items


def parse_float_list(value: str) -> list[float]:
    items = []
    for part in str(value or "").split(","):
        part = part.strip()
        if part:
            items.append(float(part))
    if not items:
        raise ValueError(f"Expected at least one float in list: {value!r}")
    return items


def parse_selector_probe_dtypes(value: str) -> list[str]:
    value = str(value or "fp16").strip().lower()
    if value == "both":
        return ["fp16", "bf16"]
    if value not in {"fp16", "bf16"}:
        raise ValueError(f"Unsupported selector probe dtype: {value}")
    return [value]


def parse_selector_lut_methods(value: str) -> list[str]:
    valid = {
        "direct_ternary",
        "direct_ternary_lut",
        "as",
        "as_lut",
        "as_dense_equiv",
        "as_lut_dense_equiv",
    }
    methods = []
    for part in str(value or "").split(","):
        method = part.strip().lower()
        if not method:
            continue
        if method not in valid:
            raise ValueError(f"Unsupported selector LUT method: {method}")
        methods.append(method)
    if not methods:
        raise ValueError(f"Expected at least one selector LUT method: {value!r}")
    return methods


def load_visible_audit_steps(path: str) -> dict[tuple[str, int], list[int]]:
    if not path:
        return {}
    steps: dict[tuple[str, int], list[int]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            task = str(obj["task"])
            sample_id = int(obj["sample_id"])
            steps[(task, sample_id)] = [int(x) for x in obj.get("target_decode_steps", [])]
    return steps



if __name__ == '__main__':
    args = parse_args()
    seed_everything(int(args.seed))

    num_examples = args.num_examples
    attn_type = args.attn_type
    model_name = args.model
    device = args.device
    dtype = torch.float16 if args.dtype=='fp16' else torch.bfloat16
    if args.extract_budget_stats or args.topk_overlap_stat or args.selector_probe or args.selector_lut_compare:
        args.use_cuda_graph = False
    if args.full_selector_probe:
        args.use_cuda_graph = False
    if args.c25_mass_dump:
        args.use_cuda_graph = False
    if args.visible_audit:
        args.use_cuda_graph = False
    args._sample_ids = parse_sample_ids(args.sample_ids)
    args._visible_audit_steps = load_visible_audit_steps(args.visible_audit_manifest)
    args._selector_probe_bits = parse_int_list(args.selector_probe_bits)
    args._selector_probe_candidate_multipliers = parse_float_list(args.selector_probe_candidate_multipliers)
    args._selector_probe_signexp_dtypes = parse_selector_probe_dtypes(args.selector_probe_signexp_dtype)
    args._selector_lut_group_sizes = parse_int_list(args.selector_lut_group_sizes)
    args._selector_lut_methods = parse_selector_lut_methods(args.selector_lut_methods)
    args._full_selector_methods = parse_full_selector_methods(args.full_selector_methods)
    if args.selector_lut_compare and 2 not in args._selector_probe_bits:
        args._selector_probe_bits = [2] + args._selector_probe_bits
    if (args.selector_probe or args.selector_lut_compare) and attn_type != "RetroInfer":
        raise ValueError("--selector_probe/--selector_lut_compare are currently implemented only for --attn_type RetroInfer")
    if args.full_selector_audit and attn_type != "Full_Flash_Attn":
        raise ValueError("--full_selector_audit requires --attn_type Full_Flash_Attn")
    if args.full_selector_probe and attn_type != "Full_Flash_Attn":
        raise ValueError("--full_selector_probe requires --attn_type Full_Flash_Attn")

    max_length = model2maxlen[model_name]
    model_path = model2path[model_name]

    llm = load_model(model_path, max_length, dtype, device)

    if args.e:
        datasets = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "gov_report", "multi_news", \
            "trec", "triviaqa", "samsum", "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]
    else:
        if args.task == "all_nozh16":
            datasets = list(NOZH16_DATASETS)
        elif "," in args.task:
            datasets = [task.strip() for task in args.task.split(",") if task.strip()]
        else:
            datasets = [args.task]
    
    # predict on each dataset
    pred_root = os.path.join(RESULT_ROOT, "pred")
    pred_e_root = os.path.join(RESULT_ROOT, "pred_e")
    if not os.path.exists(pred_root):
        os.makedirs(pred_root)
    if not os.path.exists(pred_e_root):
        os.makedirs(pred_e_root)

    for dataset in datasets:
        print(f"Predict {dataset}")
        if args.e:
            local_dataset_name = f"{dataset}_e"
            data = load_local_dataset(local_dataset_name)
            if data is None:
                from datasets import load_dataset
                data = load_dataset('THUDM/LongBench', local_dataset_name, split='test', trust_remote_code=True)

            prefix = os.path.join(pred_e_root, model_name, attn_type)
            if not os.path.exists(prefix):
                os.makedirs(prefix)
            out_path = os.path.join(prefix, f"{dataset}.jsonl")
        else:
            data = load_local_dataset(dataset)
            if data is None:
                from datasets import load_dataset
                data = load_dataset('THUDM/LongBench', dataset, split='test', trust_remote_code=True)

            prefix = os.path.join(pred_root, model_name, attn_type)
            if not os.path.exists(prefix):
                os.makedirs(prefix)
            out_path = os.path.join(prefix, f"{dataset}.jsonl")

        prompt_format = dataset2prompt[dataset]
        max_new_tokens = dataset2maxlen[dataset]
        if int(args.max_new_tokens_override) > 0:
            max_new_tokens = int(args.max_new_tokens_override)
        data_all = [data_sample for data_sample in data]
        if args._sample_ids is not None:
            selected_data = []
            for sample_id in args._sample_ids:
                if sample_id < 0 or sample_id >= len(data_all):
                    raise ValueError(f"sample_id={sample_id} is out of range for {dataset} ({len(data_all)} samples)")
                sample_obj = dict(data_all[sample_id])
                sample_obj["_audit_sample_id"] = int(sample_id)
                selected_data.append(sample_obj)
            data_all = selected_data
        else:
            data_all = data_all[:num_examples] if num_examples > 0 else data_all
        completed_samples = 0
        if os.path.exists(out_path):
            with open(out_path, "r", encoding="utf-8") as f:
                completed_samples = sum(1 for line in f if line.strip())
            if completed_samples > len(data_all):
                raise ValueError(
                    f"Existing output {out_path} has {completed_samples} records, "
                    f"which exceeds selected sample count {len(data_all)}."
                )
        if completed_samples == len(data_all):
            print(f"Skipping {dataset}: existing output already covers {completed_samples} samples.")
            continue
        if completed_samples > 0:
            print(f"Resuming {dataset}: {completed_samples}/{len(data_all)} samples already exist.")
        run_data = data_all[completed_samples:]

        get_pred(
            llm,
            run_data,
            max_new_tokens,
            prompt_format,
            model_name,
            out_path,
            args,
            dataset,
            sample_offset=completed_samples,
        )
