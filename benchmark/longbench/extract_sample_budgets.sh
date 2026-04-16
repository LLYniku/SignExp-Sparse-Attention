#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <task> [num_examples]"
  echo "Example: $0 narrativeqa"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TASK="$1"
NUM_EXAMPLES="${2:--1}"

PYTHON_BIN="${PYTHON_BIN:-/tmp/retroinfer-venv-ssp/bin/python}"
GPU_ID="${GPU_ID:-1}"
MODEL="${MODEL:-llama-3.1-8b}"
DTYPE="${DTYPE:-bf16}"
DEVICE="${DEVICE:-auto}"
RETRIEVAL_BUDGET="${RETRIEVAL_BUDGET:-0.018}"
ESTIMATION_BUDGET="${ESTIMATION_BUDGET:-0.232}"
BUDGET_ROOT="${BUDGET_ROOT:-/tmp/retro_sample_budgets}"
USE_E="${USE_E:-0}"

EXTRA_ARGS=()
if [[ "${USE_E}" == "1" ]]; then
  EXTRA_ARGS+=("--e")
fi

cd "${SCRIPT_DIR}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" \
  "${PYTHON_BIN}" -u pred.py \
  --task "${TASK}" \
  --model "${MODEL}" \
  --dtype "${DTYPE}" \
  --device "${DEVICE}" \
  --num_examples "${NUM_EXAMPLES}" \
  --attn_type RetroInfer \
  --retrieval_budget "${RETRIEVAL_BUDGET}" \
  --estimation_budget "${ESTIMATION_BUDGET}" \
  --extract_budget_stats \
  --budget_stats_dir "${BUDGET_ROOT}" \
  "${EXTRA_ARGS[@]}"

echo
echo "Per-sample budget map:"
echo "${BUDGET_ROOT}/${MODEL}/${TASK}/RetroInfer/sample_budget_map.jsonl"
