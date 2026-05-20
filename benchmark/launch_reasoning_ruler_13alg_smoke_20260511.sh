#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ROOT="${ROOT:-/tmp/reasoning_ruler_13alg_retrodefault_20260511/smoke}"
PYTHON_BIN="${PYTHON_BIN:-/tmp/retroinfer-venv-ssp/bin/python}"
GPUS_CSV="${GPUS_CSV:-1,2,4,5}"
SESSION="${SESSION:-rr13_smoke_20260511}"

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

slugify() {
  echo "$1" | tr ' /()' '____' | tr -cd '[:alnum:]_.-'
}

run_method() {
  local idx="$1"
  local label="${METHOD_LABELS[$idx]}"
  local attn="${ATTN_TYPES[$idx]}"
  local est="${EST_BUDGETS[$idx]}"
  local slug
  slug="$(slugify "${label}")"

  mkdir -p "${ROOT}/logs" "${ROOT}/reasoning/${slug}" "${ROOT}/ruler"
  {
    echo "[SMOKE] label=${label}"
    echo "[SMOKE] attn=${attn} est=${est}"
    echo "[SMOKE] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
    date -u
  } | tee "${ROOT}/logs/${slug}.log"

  (
    cd "${REPO_ROOT}/retroinfer_work/benchmark/reasoning"
    PYTHON_BIN="${PYTHON_BIN}" \
    MODEL_PATH="/workspace/datasets/models/DeepSeek-R1-Distill-Llama-8B" \
    DATA_NAMES="aime24,gpqa" \
    ATTN_TYPE="${attn}" \
    OUTPUT_DIR="${ROOT}/reasoning/${slug}" \
    NUM_TEST_SAMPLE="1" \
    MAX_TOKENS_PER_CALL="64" \
    BATCH_SIZE="1" \
    N_SAMPLING="1" \
    TEMPERATURE="0.6" \
    TOP_P="0.95" \
    TOP_K="20" \
    DTYPE="bf16" \
    RETRIEVAL_BUDGET="0.018" \
    ESTIMATION_BUDGET="${est}" \
    EXTRA_GENERATE_ARGS="--retro_default_budget_match" \
    bash run_deepseek_r1_llama8b_base.sh
  ) >> "${ROOT}/logs/${slug}.log" 2>&1

  (
    cd "${REPO_ROOT}/retroinfer_work/benchmark/ruler"
    PYTHON_BIN="${PYTHON_BIN}" \
    ROOT_DIR="${ROOT}/ruler" \
    RULER_MODEL_PATH_OVERRIDE="/models/Llama-3.1-8B-Instruct" \
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" \
    NUM_SAMPLES="1" \
    RESULT_ATTN_NAME="${slug}" \
    EXTRA_GENERATE_ARGS="--retro_default_budget_match" \
    bash ruler_run.sh llama-3.1-8b full "${attn}" 4096 vt bf16 0.018 "${est}"
  ) >> "${ROOT}/logs/${slug}.log" 2>&1

  echo "[SMOKE] finished ${label}" | tee -a "${ROOT}/logs/${slug}.log"
}

worker() {
  local gpu="$1"
  local worker_idx="$2"
  local worker_count="$3"
  export CUDA_VISIBLE_DEVICES="${gpu}"
  for idx in "${!METHOD_LABELS[@]}"; do
    if (( idx % worker_count == worker_idx )); then
      run_method "${idx}"
    fi
  done
}

launch() {
  mkdir -p "${ROOT}/logs"
  IFS=',' read -r -a GPUS <<< "${GPUS_CSV}"
  tmux kill-session -t "${SESSION}" 2>/dev/null || true
  tmux new-session -d -s "${SESSION}" -n "gpu${GPUS[0]}" \
    "cd '${REPO_ROOT}' && ROOT='${ROOT}' PYTHON_BIN='${PYTHON_BIN}' GPUS_CSV='${GPUS_CSV}' bash '${BASH_SOURCE[0]}' worker '${GPUS[0]}' 0 '${#GPUS[@]}'"
  for i in "${!GPUS[@]}"; do
    if [[ "${i}" == "0" ]]; then
      continue
    fi
    tmux new-window -t "${SESSION}" -n "gpu${GPUS[$i]}" \
      "cd '${REPO_ROOT}' && ROOT='${ROOT}' PYTHON_BIN='${PYTHON_BIN}' GPUS_CSV='${GPUS_CSV}' bash '${BASH_SOURCE[0]}' worker '${GPUS[$i]}' '${i}' '${#GPUS[@]}'"
  done
  echo "[LAUNCHED] tmux session=${SESSION} root=${ROOT} gpus=${GPUS_CSV}"
}

case "${1:-launch}" in
  launch) launch ;;
  worker) worker "$2" "$3" "$4" ;;
  *) echo "Usage: $0 [launch|worker]" >&2; exit 2 ;;
esac
