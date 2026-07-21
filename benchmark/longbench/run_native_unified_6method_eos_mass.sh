#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/tmp/retroinfer-venv-ssp/bin/python}"
MODEL="${MODEL:-llama-3.1-8b}"
DTYPE="${DTYPE:-bf16}"
GPU="${GPU:-0}"
RESULT_BASE="${RESULT_BASE:-${REPO_ROOT}/accuracy/LongBench/signexp_retro_result/native_unified_6method_eos_mass_runs}"
TIMESTAMP="${TIMESTAMP:-$(date -u +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-${RESULT_BASE}/run_${TIMESTAMP}}"

TASK_SPECS=(
  "hotpotqa|0|32"
  "2wikimqa|0|32"
  "qasper|0|128"
)

MODE_SPECS=(
  "ignore_eos|"
  "stop_on_eos|--stop_on_eos"
)

METHOD_SPECS=(
  "retro_no_est|Retro(no-est)|RetroInfer|--retrieval_budget 0.018 --estimation_budget 0.0 --force_sparse_short_input"
  "quest_optimized|Quest optimized|QuestNativeLikeLastPage|--retrieval_budget 0.018 --quest_chunk_size 16 --quest_gen_keep 1024 --retro_default_budget_match"
  "exact_topk_optimized|ExactTopK optimized|ExactTopKOptimized|--retrieval_budget 0.018 --signexp_gen_keep 1024 --retro_default_budget_match"
  "signexp_global_steady|Native SignExpGlobalSteadyOptimized|SignExpGlobalSteadyOptimized|--retrieval_budget 0.018 --signexp_keep_bits 2 --signexp_gen_keep 1024 --retro_default_budget_match"
  "signexp_global_sink4comp|Native SignExpGlobalSink4CompOptimized|SignExpGlobalSink4CompOptimized|--retrieval_budget 0.018 --signexp_keep_bits 2 --signexp_gen_keep 1024 --retro_default_budget_match"
  "signexp_perhead_sink4comp|Native PerHead SignExp Sink4Comp|SignExpGlobalSink4CompPerHeadOptimized|--retrieval_budget 0.018 --signexp_keep_bits 2 --signexp_gen_keep 1024 --retro_default_budget_match"
)

mkdir -p "${RUN_ROOT}/manifest"

TASK_SPECS_TEXT="$(printf '%s\n' "${TASK_SPECS[@]}")"
MODE_SPECS_TEXT="$(printf '%s\n' "${MODE_SPECS[@]}")"
METHOD_SPECS_TEXT="$(printf '%s\n' "${METHOD_SPECS[@]}")"
export RUN_ROOT MODEL DTYPE GPU TASK_SPECS_TEXT MODE_SPECS_TEXT METHOD_SPECS_TEXT

"${PYTHON_BIN}" - <<'PY'
import json
import os

run_root = os.environ["RUN_ROOT"]
model = os.environ["MODEL"]
dtype = os.environ["DTYPE"]
gpu = os.environ["GPU"]
tasks = []
for line in os.environ["TASK_SPECS_TEXT"].splitlines():
    task, sample_id, max_new_tokens = line.split("|")
    tasks.append({"task": task, "sample_id": int(sample_id), "max_new_tokens": int(max_new_tokens)})
modes = []
for line in os.environ["MODE_SPECS_TEXT"].splitlines():
    mode, eos_arg = line.split("|")
    modes.append({"mode": mode, "eos_arg": eos_arg})
methods = []
for line in os.environ["METHOD_SPECS_TEXT"].splitlines():
    slug, label, attn_type, method_args = line.split("|", 3)
    methods.append({"slug": slug, "label": label, "attn_type": attn_type, "args": method_args})

manifest_dir = os.path.join(run_root, "manifest")
os.makedirs(manifest_dir, exist_ok=True)
with open(os.path.join(manifest_dir, "selected_samples.jsonl"), "w", encoding="utf-8") as f:
    for task in tasks:
        f.write(json.dumps(task, ensure_ascii=False) + "\n")
with open(os.path.join(manifest_dir, "all_steps_manifest.jsonl"), "w", encoding="utf-8") as f:
    for task in tasks:
        f.write(json.dumps({
            "task": task["task"],
            "sample_id": task["sample_id"],
            "target_decode_steps": list(range(task["max_new_tokens"])),
        }, ensure_ascii=False) + "\n")

runs = []
for mode in modes:
    for method in methods:
        for task in tasks:
            result_root = os.path.join(run_root, mode["mode"], method["slug"], "preds")
            visible_dir = os.path.join(run_root, mode["mode"], method["slug"], "visible_audit")
            runs.append({
                "mode": mode["mode"],
                "eos_arg": mode["eos_arg"],
                "task": task["task"],
                "sample_id": task["sample_id"],
                "max_new_tokens": task["max_new_tokens"],
                "method_slug": method["slug"],
                "method_label": method["label"],
                "attn_type": method["attn_type"],
                "method_args": method["args"],
                "model": model,
                "dtype": dtype,
                "gpu": gpu,
                "result_root": result_root,
                "visible_audit_dir": visible_dir,
                "pred_file": os.path.join(result_root, "pred", model, method["attn_type"], f"{task['task']}.jsonl"),
                "log_file": os.path.join(run_root, mode["mode"], method["slug"], "logs", f"{task['task']}.log"),
            })

with open(os.path.join(run_root, "run_manifest.json"), "w", encoding="utf-8") as f:
    json.dump({
        "model": model,
        "dtype": dtype,
        "gpu": gpu,
        "tasks": tasks,
        "modes": modes,
        "methods": methods,
        "runs": runs,
    }, f, ensure_ascii=False, indent=2)
print(os.path.join(run_root, "run_manifest.json"))
PY

cd "${SCRIPT_DIR}"

for mode_spec in "${MODE_SPECS[@]}"; do
  IFS='|' read -r eos_mode eos_arg <<< "${mode_spec}"
  for method_spec in "${METHOD_SPECS[@]}"; do
    IFS='|' read -r method_slug method_label attn_type method_args <<< "${method_spec}"
    for task_spec in "${TASK_SPECS[@]}"; do
      IFS='|' read -r task sample_id max_new_tokens <<< "${task_spec}"
      method_root="${RUN_ROOT}/${eos_mode}/${method_slug}"
      result_root="${method_root}/preds"
      visible_dir="${method_root}/visible_audit"
      log_dir="${method_root}/logs"
      mkdir -p "${log_dir}"
      log_file="${log_dir}/${task}.log"

      echo "[run] mode=${eos_mode} method=${method_slug} task=${task} sample=${sample_id} log=${log_file}"

      cmd=(
        "${PYTHON_BIN}" -u pred.py
        --model "${MODEL}"
        --task "${task}"
        --sample_ids "${sample_id}"
        --dtype "${DTYPE}"
        --device cuda:0
        --attn_type "${attn_type}"
        --visible_audit
        --visible_audit_compact
        --visible_audit_method_name "${method_slug}"
        --visible_audit_dir "${visible_dir}"
        --visible_audit_manifest "${RUN_ROOT}/manifest/all_steps_manifest.jsonl"
      )
      if [[ -n "${eos_arg}" ]]; then
        cmd+=("${eos_arg}")
      fi
      read -r -a method_arg_array <<< "${method_args}"

      RETRO_LONGBENCH_RESULT_ROOT="${result_root}" \
      CUDA_VISIBLE_DEVICES="${GPU}" \
      PYTHONPATH="${REPO_ROOT}/retroinfer_work:${PYTHONPATH:-}" \
      "${cmd[@]}" "${method_arg_array[@]}" > "${log_file}" 2>&1
    done
  done
done

"${PYTHON_BIN}" "${SCRIPT_DIR}/summarize_native_unified_eos_mass.py" --run-root "${RUN_ROOT}"

echo "${RUN_ROOT}"
