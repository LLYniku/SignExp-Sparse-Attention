# SignExp Sparse Attention

An experimental sparse-attention selector and GPU optimization study for long-context LLM inference, built on top of [Microsoft RetroInfer / RetrievalAttention](https://github.com/microsoft/RetrievalAttention).

Maintained by [LLYniku](https://github.com/LLYniku).

> [!IMPORTANT]
> This repository is a research fork, not an official Microsoft project. The RetroInfer/RetrievalAttention foundation remains the work of its original authors. SignExp, the selector studies, GPU fast paths, evaluation tooling, and experiment-history reconstruction are the maintainer's derivative work. See [NOTICE.md](NOTICE.md) for the attribution boundary.

## What is SignExp?

SignExp is a query-aware token selector that approximates each FP16 key with its high sign/exponent bits before scoring it against the current query. The main configuration keeps two high bits, producing the proxy states `{-2, -0, +0, +2}`. Per-head rankings are merged into a shared token set, while sink and recently generated tokens remain visible.

The goal is to study whether a very low-bit key proxy can preserve useful sparse-attention choices while reducing selector and KV-gather overhead:

```text
FP16 keys -> high-bit SignExp proxy -> query/key scores -> per-head top-k
          -> rank-major shared union -> compact K/V gather -> exact attention
```

The latest system branch further explores GPU-only execution, Triton score/gather kernels, CUDA rank-major union and direct compact gather, LUT scoring, and score-epilogue local Top-M.

## What I changed from RetroInfer

The work in this fork falls into four areas:

| Area | Main additions | Where to look |
|---|---|---|
| SignExp selector | Low-bit key projection, per-head/shared selection, sink/generated-token retention, budget matching | `attn_hub/signexpglobal_attn.py` |
| GPU system path | Cached key proxies, GPU-only score/top-k/union/gather, Triton and CUDA backends, compact attention | `attn_hub/signexp_gpu_attn.py`, `attn_hub/signexp_deep_fused_ext.cu` |
| Mechanism studies | ExactTopK, Quest, SelfIndex, SignOnly, answer-oracle and static-mask controls | `attn_hub/` |
| Evaluation and auditing | LongBench/RULER/reasoning runners, budget extraction, answer-mass and visible-token audits, parity gates | `benchmark/`, `scripts/`, `*_recorder.py` |

Compared with the pinned upstream baseline, the stable SignExp line changes 135 files and adds roughly 28K source/documentation lines. The reconstructed Git history contains 35 documented research nodes, including seven staged GPU-system iterations. These counts describe engineering scope, not a performance claim.

The full change map is documented in:

- [Experiment timeline (Chinese)](HISTORY_RECONSTRUCTION_zh.md)
- [Commit-by-commit technical notes (Chinese)](HISTORY_COMMIT_DETAILS_zh.md)
- `git diff official-baseline..stable/sys7-20260622`

## Current evidence and limitations

- The 20-task LongBench study recorded a main SignExp average of `40.03`; a transition-matched correction changed it to `40.04`. The correction affected only samples crossing the dense-to-sparse transition boundary.
- The hybrid selector reached `40.01` in the same recorded study and did not exceed the main SignExp configuration.
- The Sys1-Sys7 work implements and profiles increasingly fused GPU paths. Some experimental kernels fail strict selected-token parity or do not beat RetroInfer GPU-only at every tested context length. This repository therefore does **not** claim a universal end-to-end speedup.
- Oracle and answer-mass studies show that higher answer-token mass alone is not sufficient for better generation. EOS handling and usable context coverage also matter.
- Large models, benchmark datasets, raw predictions, and server traces are intentionally not committed.

The numerical statements above are research records reconstructed from retained experiment runners and reports; reproduce them on your own hardware before using them in a paper or production decision.

## Requirements

The original environment used:

- Linux with an NVIDIA GPU
- CUDA 12.4
- Python 3.10
- PyTorch 2.5.1
- FlashAttention 2.7.3
- FlashInfer 0.2.4

The bundled 120K demo used about 35 GB of GPU memory and 70 GB of CPU memory in the upstream setup. Actual usage varies by model, context, batch size, attention backend, and GPU-only/offload mode.

## Installation

```bash
git clone https://github.com/LLYniku/SignExp-Sparse-Attention.git
cd SignExp-Sparse-Attention

conda create -n signexp python=3.10 -y
conda activate signexp
conda install -y mkl
conda install -c conda-forge libstdcxx-ng -y

python -m pip install pip==25.0
pip install -r requirements.txt
pip install flash-attn==2.7.3 --no-build-isolation
pip install flashinfer-python==0.2.4 \
  -i https://flashinfer.ai/whl/cu124/torch2.5/
pip install git+https://github.com/Starmys/flash-attention.git@weighted
```

Build the inherited RetroInfer kernels:

```bash
git clone https://github.com/NVIDIA/cutlass.git library/cutlass
pip install -v ./library/retroinfer
```

Optional prefill backends:

```bash
pip install minference==0.1.6.0

git clone https://github.com/mit-han-lab/Block-Sparse-Attention.git \
  library/Block-Sparse-Attention
cd library/Block-Sparse-Attention
git checkout 0e2478b0a4d9858cf0910f78a8aaf4fba751de69
MAX_JOBS=8 python setup.py install
cd ../..
```

## Quick start

Run the reference SignExp selector:

```bash
python -u simple_test.py \
  --attn_type SignExpGlobalSink4CompOptimized \
  --model_name gradientai/Llama-3-8B-Instruct-Gradient-1048k \
  --retrieval_budget 0.018 \
  --signexp_keep_bits 2 \
  --batch_size 1
```

Run the GPU-only fast path on the bundled 30K NIAH input:

```bash
python -u throughput_eval/test.py \
  --attn_type SignExpGpuOnlyFastPath \
  --signexp_fast_backend best_sys7 \
  --model_name meta-llama/Llama-3.1-8B-Instruct \
  --context_len 30000 \
  --gen_len 100 \
  --device cuda:0
```

Useful attention choices:

| `--attn_type` | Purpose |
|---|---|
| `SignExpGlobalSink4CompOptimized` | Main reference SignExp selector |
| `SignExpGpuOnlyFastPath` | GPU-only SignExp selector with selectable backend |
| `RetroInfer` | Upstream-derived RetroInfer baseline |
| `Full_Flash_Attn` | Dense FlashAttention baseline |
| `SharedExactTopKSink4CompOptimized` | Exact shared top-k control |
| `QuestNativeLikeLastPage` | Quest-style control |

The `answer_oracle`, full-selector-audit, and static-mask methods are analysis controls. They may use ground-truth answers or dense-attention information and must not be presented as deployable methods.

## LongBench

The runner first checks `LONGBENCH_LOCAL_ROOT` for local JSONL files and otherwise falls back to Hugging Face datasets.

```bash
cd benchmark/longbench

LONGBENCH_LOCAL_ROOT=/path/to/LongBench/data python -u pred.py \
  --task qasper \
  --model llama-3.1-8b \
  --attn_type SignExpGlobalSink4CompOptimized \
  --retrieval_budget 0.018 \
  --signexp_keep_bits 2 \
  --retro_default_budget_match \
  --stop_on_eos \
  --num_examples 10 \
  --device cuda:0

python -u eval.py \
  --model llama-3.1-8b \
  --attn_type SignExpGlobalSink4CompOptimized
```

Use `--stop_on_eos` for formal quality evaluation. Runs that intentionally ignore EOS are useful for mechanism diagnosis, but their scores are not directly comparable.

## Sys7 parity and system evaluation

The system runner writes results under `RUN` and accepts public model/data paths through environment variables:

```bash
export CUDA_VISIBLE_DEVICES=0
export MODEL_PATH=meta-llama/Llama-3.1-8B-Instruct
export MODEL_SLUG=llama-3.1-8b
export LONGBENCH_LOCAL_ROOT=/path/to/LongBench/data
export RUN="$PWD/runs/phase2sys7"

python scripts/phase2sys7_system_eval.py env
python scripts/phase2sys7_system_eval.py kernel_numeric \
  --context-lens 16384,32768
python scripts/phase2sys7_system_eval.py parity \
  --parity-gen-len 32
python scripts/phase2sys7_system_eval.py e2e \
  --context-lens 16384,32768 \
  --gen-len 100 \
  --profile-stages
python scripts/phase2sys7_system_eval.py reports
```

Treat a backend as a valid optimized result only when it passes selected-token parity, completes real-generation smoke tests, and is compared with RetroInfer on the same GPU, model, dtype, context, and generation length.

## Repository history

This repository preserves the upstream baseline and parallel experiment lines:

```bash
git log --graph --oneline --decorate --all
git show exp/phase2c24
git diff exp/phase2sys6..exp/phase2sys7
git diff official-baseline..stable/sys7-20260622
```

The tag `stable/sys7-20260622` means “latest retained stable experiment source”; it does not mean universally fastest or production-ready.

## Resume wording

Ready-to-use Chinese and English resume bullets, interview talking points, and claims to avoid are in [docs/RESUME.md](docs/RESUME.md).

## Attribution and citation

If this repository supports your work, cite both the upstream papers and identify this implementation as a derivative SignExp research fork.

```bibtex
@misc{chen2025retroinfer,
  title        = {RetroInfer: A Vector-Storage Approach for Scalable Long-Context LLM Inference},
  author       = {Yaoqi Chen and Jinkai Zhang and Baotong Lu and others},
  year         = {2025},
  eprint       = {2505.02922},
  archivePrefix= {arXiv},
  primaryClass = {cs.LG},
  url          = {https://arxiv.org/abs/2505.02922}
}

@misc{liu2024retrievalattention,
  title        = {RetrievalAttention: Accelerating Long-Context LLM Inference via Vector Retrieval},
  author       = {Di Liu and Meng Chen and Baotong Lu and others},
  year         = {2024},
  eprint       = {2409.10516},
  archivePrefix= {arXiv},
  primaryClass = {cs.LG},
  url          = {https://arxiv.org/abs/2409.10516}
}
```

## License

The repository is distributed under the inherited [MIT License](LICENSE). Microsoft retains copyright in the upstream code; contributors retain copyright in their modifications. Microsoft names, logos, and project names do not imply sponsorship of this fork.
