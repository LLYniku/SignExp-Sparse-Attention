#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 ]]; then
  echo "Usage: $0 <model> <attn_type> <dtype> <retrieval_budget> <estimation_budget> <task1> [task2 ...]"
  echo "Example: $0 llama-3.1-8b RetroInfer bf16 0.018 0.232 qasper narrativeqa"
  exit 1
fi

MODEL="$1"
ATTN_TYPE="$2"
DTYPE="$3"
RETRIEVAL_BUDGET="$4"
ESTIMATION_BUDGET="$5"
shift 5
TASKS=("$@")

PYTHON_BIN="${PYTHON_BIN:-/tmp/retroinfer-venv-ssp/bin/python}"
DEVICE="${DEVICE:-auto}"
EXTRACT_BUDGET_STATS="${EXTRACT_BUDGET_STATS:-0}"
BUDGET_STATS_DIR="${BUDGET_STATS_DIR:-results/budget}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

for TASK in "${TASKS[@]}"; do
  echo "Running model=${MODEL} task=${TASK} attn=${ATTN_TYPE} dtype=${DTYPE} retrieval=${RETRIEVAL_BUDGET} estimation=${ESTIMATION_BUDGET}"
  EXTRA_ARGS=()
  if [[ "${EXTRACT_BUDGET_STATS}" == "1" ]]; then
    EXTRA_ARGS+=("--extract_budget_stats" "--budget_stats_dir" "${BUDGET_STATS_DIR}")
  fi

  "${PYTHON_BIN}" -u pred.py \
    --task "${TASK}" \
    --model "${MODEL}" \
    --dtype "${DTYPE}" \
    --device "${DEVICE}" \
    --num_examples -1 \
    --attn_type "${ATTN_TYPE}" \
    --retrieval_budget "${RETRIEVAL_BUDGET}" \
    --estimation_budget "${ESTIMATION_BUDGET}" \
    "${EXTRA_ARGS[@]}"
done

"${PYTHON_BIN}" -u eval.py \
  --attn_type "${ATTN_TYPE}" \
  --model "${MODEL}"
