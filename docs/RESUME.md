# SignExp Sparse Attention：简历与面试表述

项目链接：<https://github.com/LLYniku/SignExp-Sparse-Attention>

## 中文简历版本

### 一行精简版

基于 Microsoft RetroInfer 研发 SignExp 长上下文稀疏注意力系统，以 2-bit
FP16 高位代理完成 query-aware token selection，并实现 GPU-only、
Triton/CUDA 融合路径及 LongBench/Parity 评测框架。

### 推荐的三条项目经历

- 基于 RetroInfer 设计 SignExp 稀疏注意力选择器：将 FP16 Key 压缩为
  sign/exponent 高位代理，通过 query-aware 打分、per-head Top-K 与
  rank-major shared union 构造共享可见 token 集，并保留 sink 与近期生成
  token。
- 完成七阶段 GPU 系统优化，覆盖 Key proxy 缓存、GPU-only
  score/top-k/union/gather、Triton score/gather、CUDA shared union/direct
  compact gather、LUT score 与 score-epilogue local Top-M；使用
  selected-token hash parity 约束优化前后语义一致性。
- 搭建 LongBench、RULER、长推理评测与机制审计工具，覆盖预算提取、
  ExactTopK/Quest/SelfIndex/SignOnly 对照、answer-mass、EOS 和可见 token
  分析；重建 35 个可追溯实验节点，记录算法、正确性和系统优化边界。

### 有数字但保持严谨的版本

- 在留存的 20-task LongBench 实验中，SignExp 主配置平均分为 `40.03`；
  dense-to-sparse transition 口径修正后为 `40.04`。该数字是研究记录，
  投递简历前应在目标硬件上复跑，并在面试中说明模型、预算和 EOS 口径。
- 相对固定的 RetroInfer 上游基线，稳定 SignExp 分支涉及 135 个文件、
  约 28K 行新增代码/文档，并形成 35 个文档化节点和 7 轮 GPU 优化。
  “代码行数”只适合作为工程规模背景，不应替代性能指标。

## English resume version

### One-line version

Built SignExp, a long-context sparse-attention research system on top of
Microsoft RetroInfer, using a 2-bit FP16 sign/exponent key proxy for query-aware
token selection with GPU-only Triton/CUDA execution and parity-gated evaluation.

### Recommended bullets

- Designed a SignExp sparse selector that projects FP16 keys to high
  sign/exponent bits, ranks tokens per head, and builds a rank-major shared
  candidate set while preserving sink and recently generated tokens.
- Implemented seven GPU optimization stages spanning proxy caching, GPU-only
  score/top-k/union/gather, Triton score and gather kernels, CUDA shared union and
  compact KV gather, LUT scoring, and score-epilogue local Top-M.
- Built LongBench/RULER/reasoning evaluation and mechanism-audit tooling with
  exact-top-k controls, budget matching, EOS checks, answer-mass analysis, and
  selected-token hash parity; reconstructed 35 traceable experiment nodes.

## 面试时怎样解释“基于 RetroInfer”

建议按四层边界回答：

1. **上游提供什么**：RetroInfer 的 GPU–CPU KV cache、wave index/buffer、
   模型加载和基础 benchmark 框架。
2. **你提出什么**：SignExp 低位 Key proxy、共享候选构造、静态/动态 token
   保留与预算匹配策略。
3. **你实现什么**：GPU-only 路径、Triton/CUDA kernel 原型、selector
   parity gate、LongBench 与机制消融工具。
4. **结果边界是什么**：质量实验有留存分数；Sys7 是最新稳定实验源码，
   但部分 kernel 尚未在所有上下文同时满足 parity 和端到端加速，因此不声称
   “全面超过 RetroInfer”。

## 不建议写的表述

- “独立提出并实现 RetroInfer”——RetroInfer 是上游工作。
- “显著超过/全面超越 RetroInfer”——当前仓库没有支持这种普遍结论的公开
  结果表。
- “生产级”“paper-ready”——部分路径仍是 prototype 或
  `kernel_partial_candidate`。
- 只写“复现论文”——会掩盖真正有价值的 selector、GPU kernel 和审计工作。

## 简历引用格式

```text
SignExp Sparse Attention | Personal Research Project
GitHub: https://github.com/LLYniku/SignExp-Sparse-Attention
Derived from Microsoft RetroInfer (MIT); SignExp extensions and evaluations by LLYniku.
```

如果后续补充了可公开的吞吐表，建议使用完整口径：

```text
On [GPU], [model/dtype], batch=[B], context=[16K/32K], generation=[N],
the parity-preserving [backend] achieved [X] tok/s vs. RetroInfer [Y] tok/s
([Z]x), with selected-token hash parity passing on [dataset/sample count].
```

只有同一后端在同一硬件、模型、dtype、上下文、生成长度下通过 parity 并完成
真实生成测试，才应把 `[Z]x` 写进简历。
