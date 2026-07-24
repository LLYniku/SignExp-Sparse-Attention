# SignExp / RetroInfer 实验代码历史说明

逐提交的修改内容、修改目的和算法影响详见 `HISTORY_COMMIT_DETAILS_zh.md`。

## 1. 这份仓库解决什么问题

本仓库把研究过程中保留下来的独立 runner、原始 Git 提交和代码快照重建成可浏览的 Git 历史。

目标是让以下问题可以直接通过 Git 回答：

- 某次实验相对上一次修改了哪些文件和代码行；
- 某个算法第一次在哪个实验节点出现；
- 某个实验是否真正修改了代码，还是复用了已有 runner；
- 当前 Sys7 稳定代码相对官方源码和早期实验分别改变了什么。

公开仓库保留了上游基线、实验分支和标签，适合直接用 VS Code 或 Git 命令查看历史。重建节点的代码内容来自留存快照；没有原始 Git 元数据的节点使用按实验顺序生成的提交时间。

## 2. 可信度边界

历史节点分为三类：

1. `exact-server-tree`：来自服务器原始 Git 提交，提交时间和完整代码树都可恢复。
2. `exact-runner-source`：来自某次实验保留的独立 runner，代码内容准确；提交时间按实验目录日期排序，具体时分是重建值。
3. `run/*` 标签：该实验没有产生新的 runner 代码，复用了已有节点或只做离线审计，因此不制造空提交。

2026-04-20 到 Phase2-C9 之间没有逐实验完整代码快照。C9 节点准确保存了当时的累计代码状态，但不能把其中每一行可靠地分配给 C2-C8 中的某一个实验。

## 3. 主要分支

| 分支 | 内容 |
|---|---|
| `history/reconstructed-experiments` | SignExp/selector 主线，从官方源码到 C25/C26 |
| `history/signexp-systems` | 从 C25 分出的 Sys1-Sys7 GPU 与融合优化主线 |
| `history/magicpig-202605` | 从 C10 分出的 MP、MP2、MP3、MP4 支线 |
| `history/magicpig-mp5` | 从 C25 分出的 MP5 16-task 支线 |
| `history/phase3-multimodel` | 从 C25 分出的 Phase3 多模型/EOS 支线 |
| `history/phase2c27` | 从 C25 分出的 C27 transition patch 支线 |
| `history/catalog` | 当前文档查看分支，代码父节点是稳定 Sys7 |

## 4. 主线代码节点

| 标签 | 内容 | 说明 |
|---|---|---|
| `official-baseline` | Microsoft RetrievalAttention 官方源码 | 原始参照点 |
| `history/server-baseline-20260416` | 服务器 RetroInfer 初始工作树 | 原始 Git 树 |
| `exp/budget-extraction-20260416` | LongBench 逐样本预算记录 | 原始 Git 提交 |
| `exp/retro-cluster-stats-20260420` | RetroInfer cluster 统计 | 原始 Git 提交 |
| `exp/phase2c9` | LayerMax shared selector 等累计状态 | C9 前改动只能聚合到这里 |
| `exp/phase2c10` | answer-mass-aware selector sweep | 独立 runner 快照 |
| `exp/phase2c11` | hybrid alpha0.50、shared exact-topk | 独立 runner 快照 |
| `exp/phase2c12m` | MultiNews hybrid alpha sweep | 独立 runner 快照 |
| `exp/phase2c16` | answer-mass mechanism instrumentation | 独立 runner 快照 |
| `exp/phase2c17` | low-mass answer oracle | 新增 `answer_oracle_attn.py` |
| `exp/phase2c18` | answer-share max oracle | 扩展 oracle 与注入逻辑 |
| `exp/phase2c19` | 单样本重复性控制 | generation/config 调整 |
| `exp/phase2c20` | EOS stop 重复性处理 | 修改 LongBench generation |
| `exp/phase2c21` | low-bit、sign-only、selector sweep | SignExp 消融与审计扩展 |
| `exp/phase2c22` | random shared answer oracle | oracle 重复实验支持 |
| `exp/phase2c23` | SelfIndex full-KV selector | 新增 `selfindex_attn.py` |
| `exp/phase2c24` | raw/centered SignOnly full-KV | 新增 `centered_signonly_attn.py` |
| `exp/phase2c25` | static-mask/EOS tradeoff | 新增 `c25_static_mask_attn.py` |
| `exp/phase2c26` | 与 C25 相同代码 | 同代码标签，不是新提交 |

## 5. 并行实验节点

### MagicPIG

- `exp/phase2mp`：移植官方来源的 LSH selector。
- `exp/phase2mp2`：修正 K10/L150 评测路径。
- `exp/phase2mp3`：对齐论文配置和 Retro 预算。
- `exp/phase2mp4`：严格对齐官方源码。
- `exp/phase2mp5`：在 C25 聚合基线上加入 16-task budget-matched runner。

### SignExp 系统优化

- `exp/phase2sys1`：GPU-only selector fast path。
- `exp/phase2sys2`：论文系统评测与 GPU 路径。
- `exp/phase2sys3`：custom selector kernel。
- `exp/phase2sys4`：deep-fused CUDA kernel。
- `exp/phase2sys5`：top-k union kernel fusion。
- `exp/phase2sys6`：LUT partial top-k kernel。
- `exp/phase2sys7`：selector score/top-m/union/gather pipeline fusion。
- `run/phase2sys8-same-code`：Sys8 只做 profiler，代码与 Sys7 相同。
- `stable/sys7-20260622`：当前稳定算法代码标签。

### Phase3 与 C27

- `exp/phase3m1`：双模型 16-task 支持。
- `exp/phase3e`：Qasper 三模型标准 EOS 评测。
- `exp/phase3f`：HotpotQA 三模型标准 EOS 评测。
- `exp/phase3g`：其余 14 个 LongBench 数据集。
- `exp/phase2c27`：transition-matched 38-sample patch runner。

## 6. 没有新代码的实验

以下标签指向它们实际复用的代码节点：

| 标签 | 实际代码节点 |
|---|---|
| `run/phase2c11-v2` | C11 |
| `run/phase2c13-reuses-c10` | C10 |
| `run/phase2c14-audit-only` | C10 输出审计 |
| `run/phase2c15-reuses-c10` | C10/C6 runner 复用 |
| `run/phase2c16b-audit-only` | C16 |
| `run/phase2c16c-audit-only` | C16 |
| `run/phase2c26-same-code` | C25 |
| `run/phase2sys8-same-code` | Sys7 |

## 7. 查看一次实验修改了什么

```bash
# 显示所有分支和节点
git log --graph --oneline --decorate --all

# 查看 C24 这个提交自身修改的文件和代码
git show --stat exp/phase2c24
git show exp/phase2c24

# 比较 C23 到 C24，最适合查看 SignOnlyFullKV 的引入
git diff exp/phase2c23..exp/phase2c24

# 只看一个文件
git diff exp/phase2c23..exp/phase2c24 -- attn_hub/centered_signonly_attn.py

# 查看 Sys6 到 Sys7 的系统优化
git diff exp/phase2sys6..exp/phase2sys7

# 查看官方源码到稳定 Sys7 的累计变化
git diff official-baseline..stable/sys7-20260622
```

## 8. VS Code 查看方法

1. 用 VS Code 打开本仓库 `SignExp-Sparse-Attention`。
2. 打开左侧“源代码管理”。
3. 在提交图或文件 Timeline 中选择实验提交。
4. 点击某个文件即可查看左右逐行差异。
5. 比较任意两个标签时，使用 Git 的 Compare References 功能，或者在终端运行上面的 `git diff`。

## 9. 验证结果

- 重建历史没有纳入 prediction、日志、trace、图片或大规模实验结果。
- 稳定 Sys7 的核心目录已经与原 `retroinfer_latest_stable_sys7` 逐文件比较。
- `attn_hub/`、`cache_hub/`、`config/`、`model_hub/`、`benchmark/longbench/`、`throughput_eval/`、`scripts/` 内容一致。
- 两个目录的剩余差异是学习文档、VS Code 配置和早期 reasoning/ruler 辅助文件，不影响 Sys7 算法代码。
