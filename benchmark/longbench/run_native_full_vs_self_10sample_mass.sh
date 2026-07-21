#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
GOAL_DIR="${REPO_ROOT}/accuracy/LongBench/signexp_retro_result/native_full_vs_self_10sample_mass_goal"
GOAL_PATH="${GOAL_PATH:-${GOAL_DIR}/GOAL.md}"

PYTHON_BIN="${PYTHON_BIN:-/tmp/retroinfer-venv-ssp/bin/python}"
MODEL="${MODEL:-llama-3.1-8b}"
DTYPE="${DTYPE:-bf16}"
GPU="${GPU:-0}"
TIMESTAMP="${TIMESTAMP:-$(date -u +%Y%m%d_%H%M%S)}"
FINAL_ROOT="${FINAL_ROOT:-${GOAL_DIR}/results/run_${TIMESTAMP}}"
SCRATCH_ROOT="${SCRATCH_ROOT:-/tmp/native_full_vs_self_10sample_mass_scratch/run_${TIMESTAMP}}"
KEEP_SCRATCH="${KEEP_SCRATCH:-0}"
SAMPLE_IDS="${SAMPLE_IDS:-0,1,2,3,4,5,6,7,8,9}"

TASK_SPECS=(
  "hotpotqa|32"
  "2wikimqa|32"
  "qasper|128"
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

if [[ -e "${FINAL_ROOT}" ]]; then
  echo "Final root already exists, refusing to append: ${FINAL_ROOT}" >&2
  exit 1
fi
if [[ -e "${SCRATCH_ROOT}" ]]; then
  echo "Scratch root already exists, refusing to append: ${SCRATCH_ROOT}" >&2
  exit 1
fi

mkdir -p "${SCRATCH_ROOT}/manifest" "$(dirname "${FINAL_ROOT}")"

TASK_SPECS_TEXT="$(printf '%s\n' "${TASK_SPECS[@]}")"
MODE_SPECS_TEXT="$(printf '%s\n' "${MODE_SPECS[@]}")"
METHOD_SPECS_TEXT="$(printf '%s\n' "${METHOD_SPECS[@]}")"
export RUN_ROOT="${SCRATCH_ROOT}" FINAL_ROOT GOAL_PATH MODEL DTYPE GPU SAMPLE_IDS
export TASK_SPECS_TEXT MODE_SPECS_TEXT METHOD_SPECS_TEXT

"${PYTHON_BIN}" - <<'PY'
import json
import os

scratch_root = os.environ["RUN_ROOT"]
final_root = os.environ["FINAL_ROOT"]
goal_path = os.environ["GOAL_PATH"]
model = os.environ["MODEL"]
dtype = os.environ["DTYPE"]
gpu = os.environ["GPU"]
sample_ids = [int(x) for x in os.environ["SAMPLE_IDS"].split(",") if x.strip()]
tasks = []
for line in os.environ["TASK_SPECS_TEXT"].splitlines():
    task, max_new_tokens = line.split("|")
    tasks.append({"task": task, "max_new_tokens": int(max_new_tokens)})
modes = []
for line in os.environ["MODE_SPECS_TEXT"].splitlines():
    mode, eos_arg = line.split("|")
    modes.append({"mode": mode, "eos_arg": eos_arg})
methods = []
method_info = {
    "full": {"label": "Full_Flash_Attn", "attn_type": "Full_Flash_Attn", "approx": False},
    "retro_no_est_approx": {"label": "Retro(no-est) approx", "attn_type": "RetroInfer", "approx": True},
}
for line in os.environ["METHOD_SPECS_TEXT"].splitlines():
    slug, label, attn_type, method_args = line.split("|", 3)
    methods.append({"slug": slug, "label": label, "attn_type": attn_type, "args": method_args})
    method_info[slug] = {"label": label, "attn_type": attn_type, "approx": False}

manifest_dir = os.path.join(scratch_root, "manifest")
os.makedirs(manifest_dir, exist_ok=True)
with open(os.path.join(manifest_dir, "selected_samples.jsonl"), "w", encoding="utf-8") as f:
    for task in tasks:
        for sample_id in sample_ids:
            f.write(json.dumps({"task": task["task"], "sample_id": sample_id}, ensure_ascii=False) + "\n")
with open(os.path.join(manifest_dir, "all_steps_manifest.jsonl"), "w", encoding="utf-8") as f:
    for task in tasks:
        for sample_id in sample_ids:
            f.write(json.dumps({
                "task": task["task"],
                "sample_id": sample_id,
                "target_decode_steps": list(range(task["max_new_tokens"])),
            }, ensure_ascii=False) + "\n")

full_selector_methods = [
    "retro_no_est",
    "quest_optimized",
    "exact_topk_optimized",
    "signexp_global_steady",
    "signexp_global_sink4comp",
    "signexp_perhead_sink4comp",
]
full_selector_output_methods = [
    "retro_no_est_approx",
    "quest_optimized",
    "exact_topk_optimized",
    "signexp_global_steady",
    "signexp_global_sink4comp",
    "signexp_perhead_sink4comp",
]

runs = []
for mode in modes:
    for task in tasks:
        runs.append({
            "family": "full_trajectory",
            "mode": mode["mode"],
            "eos_arg": mode["eos_arg"],
            "task": task["task"],
            "sample_ids": sample_ids,
            "max_new_tokens": task["max_new_tokens"],
            "method_slug": "full",
            "method_label": "Full_Flash_Attn",
            "attn_type": "Full_Flash_Attn",
            "selector_methods": full_selector_output_methods,
            "full_selector_input_methods": full_selector_methods,
            "model": model,
            "dtype": dtype,
            "gpu": gpu,
            "pred_root": os.path.join(scratch_root, "full_trajectory", mode["mode"], "preds"),
            "audit_root": os.path.join(scratch_root, "full_trajectory", mode["mode"], "selector_audit"),
            "log_file": os.path.join(scratch_root, "full_trajectory", mode["mode"], "logs", f"{task['task']}.log"),
        })
    for method in methods:
        for task in tasks:
            runs.append({
                "family": "self_trajectory",
                "mode": mode["mode"],
                "eos_arg": mode["eos_arg"],
                "task": task["task"],
                "sample_ids": sample_ids,
                "max_new_tokens": task["max_new_tokens"],
                "method_slug": method["slug"],
                "method_label": method["label"],
                "attn_type": method["attn_type"],
                "method_args": method["args"],
                "model": model,
                "dtype": dtype,
                "gpu": gpu,
                "pred_root": os.path.join(scratch_root, "self_trajectory", mode["mode"], method["slug"], "preds"),
                "audit_root": os.path.join(scratch_root, "self_trajectory", mode["mode"], method["slug"], "visible_audit"),
                "log_file": os.path.join(scratch_root, "self_trajectory", mode["mode"], method["slug"], "logs", f"{task['task']}.log"),
            })

manifest = {
    "goal_path": goal_path,
    "scratch_root": scratch_root,
    "final_root": final_root,
    "model": model,
    "dtype": dtype,
    "gpu": gpu,
    "sample_ids": sample_ids,
    "tasks": tasks,
    "modes": modes,
    "methods": methods,
    "method_info": method_info,
    "runs": runs,
}
with open(os.path.join(scratch_root, "run_manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)
print(os.path.join(scratch_root, "run_manifest.json"))
PY

cd "${SCRIPT_DIR}"

run_pred() {
  local log_file="$1"
  shift
  mkdir -p "$(dirname "${log_file}")"
  echo "[run] $* log=${log_file}"
  RETRO_LONGBENCH_RESULT_ROOT="$1" true >/dev/null 2>&1 || true
}

for mode_spec in "${MODE_SPECS[@]}"; do
  IFS='|' read -r eos_mode eos_arg <<< "${mode_spec}"
  for task_spec in "${TASK_SPECS[@]}"; do
    IFS='|' read -r task max_new_tokens <<< "${task_spec}"
    pred_root="${SCRATCH_ROOT}/full_trajectory/${eos_mode}/preds"
    audit_root="${SCRATCH_ROOT}/full_trajectory/${eos_mode}/selector_audit"
    log_file="${SCRATCH_ROOT}/full_trajectory/${eos_mode}/logs/${task}.log"
    mkdir -p "$(dirname "${log_file}")"
    echo "[run] family=full_trajectory mode=${eos_mode} task=${task} log=${log_file}"
    cmd=(
      "${PYTHON_BIN}" -u pred.py
      --model "${MODEL}"
      --task "${task}"
      --sample_ids "${SAMPLE_IDS}"
      --dtype "${DTYPE}"
      --device cuda:0
      --attn_type Full_Flash_Attn
      --visible_audit_manifest "${SCRATCH_ROOT}/manifest/all_steps_manifest.jsonl"
      --full_selector_audit
      --full_selector_audit_compact
      --full_selector_methods "retro_no_est,quest_optimized,exact_topk_optimized,signexp_global_steady,signexp_global_sink4comp,signexp_perhead_sink4comp"
      --full_selector_audit_dir "${audit_root}"
    )
    if [[ -n "${eos_arg}" ]]; then
      cmd+=("${eos_arg}")
    fi
    RETRO_LONGBENCH_RESULT_ROOT="${pred_root}" \
    CUDA_VISIBLE_DEVICES="${GPU}" \
    PYTHONPATH="${REPO_ROOT}/retroinfer_work:${PYTHONPATH:-}" \
    "${cmd[@]}" > "${log_file}" 2>&1
  done

  for method_spec in "${METHOD_SPECS[@]}"; do
    IFS='|' read -r method_slug method_label attn_type method_args <<< "${method_spec}"
    for task_spec in "${TASK_SPECS[@]}"; do
      IFS='|' read -r task max_new_tokens <<< "${task_spec}"
      pred_root="${SCRATCH_ROOT}/self_trajectory/${eos_mode}/${method_slug}/preds"
      audit_root="${SCRATCH_ROOT}/self_trajectory/${eos_mode}/${method_slug}/visible_audit"
      log_file="${SCRATCH_ROOT}/self_trajectory/${eos_mode}/${method_slug}/logs/${task}.log"
      mkdir -p "$(dirname "${log_file}")"
      echo "[run] family=self_trajectory mode=${eos_mode} method=${method_slug} task=${task} log=${log_file}"
      cmd=(
        "${PYTHON_BIN}" -u pred.py
        --model "${MODEL}"
        --task "${task}"
        --sample_ids "${SAMPLE_IDS}"
        --dtype "${DTYPE}"
        --device cuda:0
        --attn_type "${attn_type}"
        --visible_audit
        --visible_audit_compact
        --visible_audit_method_name "${method_slug}"
        --visible_audit_dir "${audit_root}"
        --visible_audit_manifest "${SCRATCH_ROOT}/manifest/all_steps_manifest.jsonl"
      )
      if [[ -n "${eos_arg}" ]]; then
        cmd+=("${eos_arg}")
      fi
      read -r -a method_arg_array <<< "${method_args}"
      RETRO_LONGBENCH_RESULT_ROOT="${pred_root}" \
      CUDA_VISIBLE_DEVICES="${GPU}" \
      PYTHONPATH="${REPO_ROOT}/retroinfer_work:${PYTHONPATH:-}" \
      "${cmd[@]}" "${method_arg_array[@]}" > "${log_file}" 2>&1
    done
  done
done

summary_cmd=(
  "${PYTHON_BIN}" "${SCRIPT_DIR}/summarize_native_full_vs_self_10sample.py"
  --scratch-root "${SCRATCH_ROOT}"
  --final-root "${FINAL_ROOT}"
)
if [[ "${KEEP_SCRATCH}" != "1" ]]; then
  summary_cmd+=(--delete-scratch)
fi
"${summary_cmd[@]}"

echo "${FINAL_ROOT}"
