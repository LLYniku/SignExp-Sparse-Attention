#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ROOT="${ROOT:-/tmp/reasoning_ruler_13alg_retrodefault_20260511/main}"
PYTHON_BIN="${PYTHON_BIN:-/tmp/retroinfer-venv-ssp/bin/python}"
GPUS_CSV="${GPUS_CSV:-1,2,4,5}"
SESSION="${SESSION:-rr13_main_20260511}"
REASONING_ENABLE="${REASONING_ENABLE:-1}"
RULER_ENABLE="${RULER_ENABLE:-1}"
RULER_CONTEXTS_CSV="${RULER_CONTEXTS_CSV:-32768,65536,131072}"
RULER_NUM_SAMPLES="${RULER_NUM_SAMPLES:-200}"

METHOD_LABELS=(
  "Full"
  "Retro(est)"
  "Retro(no-est)"
  "Native SignExpGlobalNoStaticOptimized"
  "Native SignExpGlobalSteadyOptimized"
  "Native SignExpGlobalSink4CompOptimized"
  "Quest optimized"
  "ExactTopK optimized"
  "Native PerHead SignExp Sink4Comp"
  "Native Shared ExactTopK Sink4Comp"
  "Native SignExpGlobalSteady64ExtraToRetrievalOptimized"
  "Native SignExpGlobalSink4CompExtraToRetrievalOptimized"
  "Native PerHead SignExp Sink4CompExtraToRetrievalOptimized"
)

ATTN_TYPES=(
  "Full_Flash_Attn"
  "RetroInfer"
  "RetroInfer"
  "SignExpGlobalNoStaticOptimized"
  "SignExpGlobalSteadyOptimized"
  "SignExpGlobalSink4CompOptimized"
  "QuestNativeLikeLastPage"
  "ExactTopKOptimized"
  "SignExpGlobalSink4CompPerHeadOptimized"
  "SharedExactTopKSink4CompOptimized"
  "SignExpGlobalSteady64ExtraToRetrievalOptimized"
  "SignExpGlobalSink4CompExtraToRetrievalOptimized"
  "SignExpGlobalSink4CompPerHeadExtraToRetrievalOptimized"
)

EST_BUDGETS=(
  "0.0"
  "0.232"
  "0.0"
  "0.0"
  "0.0"
  "0.0"
  "0.0"
  "0.0"
  "0.0"
  "0.0"
  "0.0"
  "0.0"
  "0.0"
)

RULER_TASKS=(
  "niah_single_1"
  "niah_single_2"
  "niah_single_3"
  "niah_multikey_1"
  "niah_multikey_2"
  "niah_multikey_3"
  "niah_multivalue"
  "niah_multiquery"
  "vt"
  "cwe"
  "fwe"
  "qa_1"
  "qa_2"
)

slugify() {
  echo "$1" | tr ' /()' '____' | tr -cd '[:alnum:]_.-'
}

build_manifest() {
  mkdir -p "${ROOT}/logs"
  local manifest="${ROOT}/job_manifest.tsv"
  : > "${manifest}"
  if [[ "${REASONING_ENABLE}" == "1" ]]; then
    for idx in "${!METHOD_LABELS[@]}"; do
      printf 'reasoning\t%s\tall\tall\n' "${idx}" >> "${manifest}"
    done
  fi
  if [[ "${RULER_ENABLE}" == "1" ]]; then
    IFS=',' read -r -a CONTEXTS <<< "${RULER_CONTEXTS_CSV}"
    for context in "${CONTEXTS[@]}"; do
      for task in "${RULER_TASKS[@]}"; do
        for idx in "${!METHOD_LABELS[@]}"; do
          printf 'ruler\t%s\t%s\t%s\n' "${idx}" "${context}" "${task}" >> "${manifest}"
        done
      done
    done
  fi
  echo "${manifest}"
}

reasoning_done() {
  local slug="$1"
  local count
  count="$(find "${ROOT}/reasoning/${slug}" -path '*_metrics.json' -type f 2>/dev/null | wc -l | tr -d ' ')"
  [[ "${count}" -ge 2 ]]
}

ruler_done() {
  local slug="$1"
  local context="$2"
  local task="$3"
  [[ -f "${ROOT}/ruler/models/Llama-3.1-8B-Instruct/synthetic/${context}/${slug}/pred/${task}/summary-${task}.csv" ]]
}

run_reasoning() {
  local idx="$1"
  local label="${METHOD_LABELS[$idx]}"
  local attn="${ATTN_TYPES[$idx]}"
  local est="${EST_BUDGETS[$idx]}"
  local slug
  slug="$(slugify "${label}")"
  mkdir -p "${ROOT}/logs/reasoning" "${ROOT}/reasoning/${slug}"
  if reasoning_done "${slug}"; then
    echo "[SKIP][reasoning] ${label}"
    return
  fi
  local log="${ROOT}/logs/reasoning/${slug}.log"
  {
    echo "[RUN][reasoning] ${label}"
    echo "attn=${attn} est=${est} gpu=${CUDA_VISIBLE_DEVICES:-unset}"
    date -u
  } | tee -a "${log}"
  (
    cd "${REPO_ROOT}/retroinfer_work/benchmark/reasoning"
    PYTHON_BIN="${PYTHON_BIN}" \
    MODEL_PATH="/workspace/datasets/models/DeepSeek-R1-Distill-Llama-8B" \
    DATA_NAMES="aime24,gpqa" \
    ATTN_TYPE="${attn}" \
    OUTPUT_DIR="${ROOT}/reasoning/${slug}" \
    NUM_TEST_SAMPLE="-1" \
    MAX_TOKENS_PER_CALL="32768" \
    BATCH_SIZE="1" \
    N_SAMPLING="8" \
    TEMPERATURE="0.6" \
    TOP_P="0.95" \
    TOP_K="20" \
    DTYPE="bf16" \
    RETRIEVAL_BUDGET="0.018" \
    ESTIMATION_BUDGET="${est}" \
    EXTRA_GENERATE_ARGS="--retro_default_budget_match" \
    bash run_deepseek_r1_llama8b_base.sh
  ) >> "${log}" 2>&1
  echo "[DONE][reasoning] ${label}" | tee -a "${log}"
}

run_ruler() {
  local idx="$1"
  local context="$2"
  local task="$3"
  local label="${METHOD_LABELS[$idx]}"
  local attn="${ATTN_TYPES[$idx]}"
  local est="${EST_BUDGETS[$idx]}"
  local slug
  slug="$(slugify "${label}")"
  mkdir -p "${ROOT}/logs/ruler/${context}"
  if ruler_done "${slug}" "${context}" "${task}"; then
    echo "[SKIP][ruler] ${label} context=${context} task=${task}"
    return
  fi
  local log="${ROOT}/logs/ruler/${context}/${slug}__${task}.log"
  {
    echo "[RUN][ruler] ${label}"
    echo "attn=${attn} est=${est} context=${context} task=${task} gpu=${CUDA_VISIBLE_DEVICES:-unset}"
    date -u
  } | tee -a "${log}"
  (
    cd "${REPO_ROOT}/retroinfer_work/benchmark/ruler"
    PYTHON_BIN="${PYTHON_BIN}" \
    ROOT_DIR="${ROOT}/ruler" \
    RULER_MODEL_PATH_OVERRIDE="/models/Llama-3.1-8B-Instruct" \
    NUM_SAMPLES="${RULER_NUM_SAMPLES}" \
    RESULT_ATTN_NAME="${slug}" \
    EXTRA_GENERATE_ARGS="--retro_default_budget_match" \
    bash ruler_run.sh llama-3.1-8b full "${attn}" "${context}" "${task}" bf16 0.018 "${est}"
  ) >> "${log}" 2>&1
  echo "[DONE][ruler] ${label} context=${context} task=${task}" | tee -a "${log}"
}

worker() {
  local gpu="$1"
  local worker_idx="$2"
  local worker_count="$3"
  export CUDA_VISIBLE_DEVICES="${gpu}"
  local manifest="${ROOT}/job_manifest.tsv"
  local job_idx=0
  while IFS=$'\t' read -r suite idx context task; do
    if (( job_idx % worker_count == worker_idx )); then
      if [[ "${suite}" == "reasoning" ]]; then
        run_reasoning "${idx}"
      else
        run_ruler "${idx}" "${context}" "${task}"
      fi
    fi
    job_idx=$((job_idx + 1))
  done < "${manifest}"
}

launch() {
  local manifest
  manifest="$(build_manifest)"
  IFS=',' read -r -a GPUS <<< "${GPUS_CSV}"
  tmux kill-session -t "${SESSION}" 2>/dev/null || true
  tmux new-session -d -s "${SESSION}" -n "gpu${GPUS[0]}" \
    "cd '${REPO_ROOT}' && ROOT='${ROOT}' PYTHON_BIN='${PYTHON_BIN}' GPUS_CSV='${GPUS_CSV}' RULER_CONTEXTS_CSV='${RULER_CONTEXTS_CSV}' RULER_NUM_SAMPLES='${RULER_NUM_SAMPLES}' bash '${BASH_SOURCE[0]}' worker '${GPUS[0]}' 0 '${#GPUS[@]}'"
  for i in "${!GPUS[@]}"; do
    if [[ "${i}" == "0" ]]; then
      continue
    fi
    tmux new-window -t "${SESSION}" -n "gpu${GPUS[$i]}" \
      "cd '${REPO_ROOT}' && ROOT='${ROOT}' PYTHON_BIN='${PYTHON_BIN}' GPUS_CSV='${GPUS_CSV}' RULER_CONTEXTS_CSV='${RULER_CONTEXTS_CSV}' RULER_NUM_SAMPLES='${RULER_NUM_SAMPLES}' bash '${BASH_SOURCE[0]}' worker '${GPUS[$i]}' '${i}' '${#GPUS[@]}'"
  done
  echo "[LAUNCHED] session=${SESSION} root=${ROOT} manifest=${manifest} gpus=${GPUS_CSV}"
}

case "${1:-launch}" in
  launch) launch ;;
  worker) worker "$2" "$3" "$4" ;;
  manifest) build_manifest ;;
  *) echo "Usage: $0 [launch|worker|manifest]" >&2; exit 2 ;;
esac
