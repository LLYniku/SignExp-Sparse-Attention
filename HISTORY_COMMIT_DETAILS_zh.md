# RetroInfer 实验历史：逐提交修改内容与目的

## 1. 阅读范围和重要说明

本文解释本仓库重建出来的实验提交，不展开 Microsoft RetrievalAttention/RetroInfer 官方仓库更早的上游开发历史。

每个节点都回答四个问题：

1. 主要改了哪些文件；
2. 代码行为发生了什么变化；
3. 为什么要做这次修改；
4. 这次修改属于算法、诊断、评测还是系统优化。

需要先理解两个事实：

- 这些实验原来大多在互相隔离的 runner 副本中完成。重建 Git 历史时，按实验关系把快照串成了分支。
- 后一个快照删除前一轮的专用 selector，并不表示历史丢失。旧代码仍保存在旧提交和标签中；删除通常表示新实验只保留本轮需要的最小实现。

可信度分三类：

- `exact-server-tree`：服务器原始 Git 提交，可精确恢复提交时的整棵代码树。
- `exact-runner-source`：实验目录中保留的 runner 源码，代码准确；提交时分是重建值。
- `run/*` 标签：该实验复用旧代码或只做离线分析，没有人为制造空提交。

## 2. 参照点和便利快照

### `6b1228c` / `official-baseline`

- **是什么**：Microsoft RetrievalAttention 官方代码的本地参照点，也是全部研究修改的共同祖先。
- **目的**：提供一个没有本研究算法改动的基准，便于执行 `git diff official-baseline..某实验标签`。
- **类型**：上游源码，不是本研究的一次实验提交。

### `651ec10` / `snapshot/sys7-stable`

- **主要修改**：相对官方基线一次性加入 Sys7 的 48 个核心文件，约 2.6 万行，包括 SignExp、oracle、SelfIndex、CUDA/Triton 系统路径和评测脚本。
- **目的**：在历史重建前，先保存一份稳定 Sys7 的完整源码快照，方便直接与官方源码比较。
- **如何理解**：它是“压缩成一次提交”的便利快照，不是实验时间线。学习每一轮变化应看 `history/*` 分支，而不是从这个提交推断研发顺序。

## 3. 基础与 SignExp/Selector 主线

### 1. `4049171` / `history/server-baseline-20260416`

- **主要文件**：`.gitignore`、`benchmark/longbench/pred.py`、`model_hub/LLM.py`；删除两个未使用的 RULER API 文件；大量 reasoning 文件只有可执行权限位变化。
- **主要内容**：LongBench 优先读取服务器本地 JSONL 数据集，找不到时才回退 Hugging Face；相对模型路径可解析到项目目录；忽略本地模型、预测、日志、缓存和编译产物。
- **修改目的**：把官方工程改造成能在学校服务器离线、固定数据路径和固定模型路径下稳定运行的初始工作树。
- **类型/影响**：运行环境适配，不是稀疏注意力算法创新。文件权限变化也不改变 Python 逻辑。

### 2. `bb9b1a9` / `exp/budget-extraction-20260416`

- **规模**：5 个文件，新增 278 行、删除 7 行。
- **主要文件**：新增 `budget_recorder.py`、`benchmark/longbench/extract_sample_budgets.sh`；修改 `pred.py`、`cache_hub/retroinfer_cache.py`、`model_hub/LLM.py`。
- **主要内容**：为每个 LongBench 样本建立 `budget_context`，在 RetroInfer cache 内记录各层/各步的精确预算和估计预算，最终写出 `sample_budget_map.jsonl`。
- **修改目的**：弄清 RetroInfer 对每个真实样本究竟保留多少 token，后续 SignExp、ExactTopK、MagicPIG 才能在相同预算下公平比较。
- **类型/影响**：测量与审计。正常不开启 `--extract_budget_stats` 时，不应改变算法选择逻辑。

### 3. `2c6758c` / `exp/retro-cluster-stats-20260420`

- **规模**：5 个文件，新增 318 行、删除 16 行。
- **主要文件**：扩展 `budget_recorder.py`、`retroinfer_cache.py` 和 `retroinfer_cache_gpu.py`；新增 `benchmark/longbench/run_task_subset.sh`。
- **主要内容**：把预算记录扩展到 RetroInfer CPU/GPU native cluster 路径，增加 cluster、window、候选和实际可见 token 统计，并支持只运行指定任务子集。
- **修改目的**：不只知道“预算是多少”，还要知道预算如何被 cluster/page/window 结构消耗，为分析 Retro 与 SignExp 候选差异提供证据。
- **类型/影响**：诊断基础设施。算法主体仍是原始 RetroInfer。

### 4. `7ef7854` / `exp/phase2c9`

- **规模**：39 个文件，新增 11,086 行、删除 51 行，是主线最大的算法与审计聚合节点。
- **主要算法文件**：新增 `signexpglobal_attn.py`、`exact_topk_attn.py`、`quest_native_attn.py`、`full_selector_audit.py`；修改 Llama/Qwen dispatch、cache 和 config。
- **主要诊断文件**：新增 `selector_probe_recorder.py`、`topk_overlap_recorder.py`、`visible_audit_recorder.py`，以及多组 LongBench 汇总脚本。
- **主要内容**：建立 SignExp shared/per-head selector、ExactTopK 对照、Quest native 对照、sink/generated 固定保留、预算补偿、Retro 默认预算匹配和完整的 visible/answer-mass 审计框架。C9 本轮另外加入 Exact/SignExp layer-max shared：一层所有 head 共用按 head 最大分数选出的 token。
- **修改目的**：形成能在同一 Retro native runner 中公平比较多种 selector 的研究平台，并检验“共享候选、答案质量、总可见 attention mass”与最终生成得分之间的关系。
- **重要边界**：这是 4 月 20 日到 C9 的累计代码快照。C2-C8 的报告仍在，但没有逐轮完整源码，不能可靠声称这 11,086 行中的某一行一定属于 C2、C3 或 C8。
- **类型/影响**：核心算法平台 + 机制诊断。本项目主方法 `SignExpGlobalSink4CompOptimized` 的关键实现从此节点进入可追踪历史。

### 5. `777ce7a` / `exp/phase2c10`

- **规模**：5 个文件，新增 363 行、删除 18 行。
- **主要文件**：`signexpglobal_attn.py`、`config/config.py`、Llama/Qwen dispatch。
- **主要内容**：加入可配置的 C10 selector 规则，包括 rank-major shared、layer-max、hybrid、head-support、IDF 加权和 halo 邻域等；统一 exact shared budget 构造，并注册 `SignExpC10` sweep 方法。
- **修改目的**：在 C9 combined75 固定样本上系统搜索“更集中答案相关 mass”的可部署 selector，而不是只比较 shared 与 per-head 两个端点。
- **实验含义**：C10 一共评估 14 个新 deployable 变体。结果说明 answer-mass 提高并不自动等价于生成分数提高，hybrid alpha=0.50 是较值得继续验证的候选。
- **类型/影响**：selector 算法消融。

### 6. `e5a8aa2` / `exp/phase2c11`

- **规模**：6 个文件，新增 44 行、删除 501 行。
- **主要内容**：把 C10 的宽 sweep runner 收缩为面向完整 20-task 的精简 runner，保留标准 shared ExactTopK 参考，并加入 `SignExpHybridSharedAlpha0p50Sink4CompOptimized`。
- **为什么删除很多代码**：C10 的 IDF/support/halo/layer-max 等一次性 sweep 分支不再是本轮必需项，所以从 C11 隔离 runner 中移除；它们仍完整保存在 C10 标签。
- **修改目的**：避免 trace 和大量实验分支的额外开销，用最有希望的 hybrid alpha=0.50 在 LongBench 20 个任务上做真实完整生成。
- **实验含义**：hybrid 平均 40.01，接近主 SignExp 40.03，但没有超过它。
- **类型/影响**：候选算法验证 + runner 收敛。

### 7. `4721ff2` / `exp/phase2c12m`

- **规模**：5 个文件，新增 114 行、删除 23 行。
- **主要内容**：把 C11 固定 alpha=0.50 的 hybrid 写成通用参数路径，注册 0.00 到 1.00 的 18 个 alpha attention type，并让 Llama/Qwen dispatch 读取对应 alpha。
- **修改目的**：在 MultiNews 上做 hybrid 中“rank-major shared 部分”和“layer-max 部分”的敏感性扫描，判断 alpha 是否需要调优。
- **实验含义**：这是单数据集敏感性实验，不能直接当作 20-task 最优 alpha 结论。
- **类型/影响**：超参数消融。

### 8. `58988c7` / `exp/phase2c16`

- **规模**：6 个文件，新增 101 行、删除 254 行。
- **主要内容**：收缩 C12M 的 alpha sweep 代码，给 `selector_probe_recorder.py` 增加 `selected_rank_records`，记录 exact-topk、Retro、SignOnly 和 SignExp 不同 bit-prefix 候选的 token、full-attention mass、exact 命中和 sink 身份。
- **修改目的**：从“哪个方法分数高”转向解释“SignExp 为什么能得到较高 ans_mass_share”，特别检查不同保留位数、候选 rank、关键 layer/head 和 token 类型。
- **实验含义**：只为 HotpotQA sample 1 做了轻量 2-token probe；这是机制 case study，不是新主算法。
- **类型/影响**：诊断插桩。大量删除仍是隔离 runner 收缩，不是历史丢失。

### 9. `1e9dc8e` / `exp/phase2c17`

- **规模**：6 个文件，新增 703 行、删除 2 行；新增 `attn_hub/answer_oracle_attn.py`。
- **主要内容**：先从 prompt 中定位 gold-answer token，再构造三类 oracle/control：强制答案可见并用低 attention mass token 填预算、用高 mass 非答案 token 填预算、用随机匹配 token 填预算；接入 LongBench sample/answer position 上下文。
- **修改目的**：直接检验因果假设：“如果人为提高答案在可见集合中的占比，是否就能避免答案后的发散与重复？”
- **实验含义**：结果不支持充分条件假设。答案可见和高 ans_mass_share 有用，但仅靠它们不能保证短而正确的输出。
- **类型/影响**：使用 gold answer/full attention 的 oracle 机制实验，不能作为可部署方法。

### 10. `38c0934` / `exp/phase2c18`

- **规模**：6 个文件，新增 207 行、删除 1 行。
- **主要内容**：扩展 `answer_oracle_attn.py`，加入 layer 内全 head 共享的低 cost filler：`sum_h A[h,i]` 最小，以及 `mean_h A[h,i] + lambda * max_h A[h,i]` 最小两种策略。
- **修改目的**：修正 C17 的一个口径问题。C17 各 head 各选低 mass token，但合并后未必能最小化 shared/global 分母；C18 改为真正的 layer-shared 全局优化。
- **实验含义**：两个 oracle 仍没有超过 SignExp 的 ans_mass_share，并出现答案复读，进一步说明单独优化 answer share 不够。
- **类型/影响**：oracle 机制实验。

### 11. `27c95b3` / `exp/phase2c19`

- **规模**：5 个文件，新增 396 行、删除 5 行。
- **主要内容**：补回重复性实验所需的 hybrid selector 支持，增加固定配置和单样本重复运行所需的 selector 路径，使 13 种方法能在相同 no-trace、ignore-EOS 条件下重复执行。
- **修改目的**：判断 C15 与 C18 输出不同是随机波动、trace hook 干扰，还是 runner/EOS 配置差异。
- **实验含义**：13 个方法各 5 次均完全一致，排除了普通随机漂移；差异更可能来自 EOS 策略或 runner 阶段差异。
- **类型/影响**：可重复性控制，不是性能优化。

### 12. `80d096a` / `exp/phase2c20`

- **规模**：2 个文件，新增 25 行、删除 1 行。
- **主要文件**：`model_hub/LLM.py`、`benchmark/longbench/pred.py`。
- **主要内容**：让 generation 在正常 EOS 时停止，并把停止策略、停止原因和生成长度写入预测记录。
- **修改目的**：用与 C15 一致的 `stop_on_eos=true` 重做 C19 重复性实验，确认答案后的 `assistant` 文本和复读是否由强制忽略 EOS 导致。
- **实验含义**：SignExp shared 恢复 5-token、F1=100 的短答案，证明 EOS 设置会实质影响最终分数，`ignore_eos=true` 更适合诊断而非正式质量结论。
- **类型/影响**：生成正确性修复；会改变输出停止时机，但不改变 selector。

### 13. `b97cb16` / `exp/phase2c21`

- **规模**：7 个文件，新增 358 行、删除 12 行。
- **主要内容**：新增统一的 key 投影函数，支持 `signexp`、`sign_only`、`exponent_only`、`mantissa_only_unsigned`、`sign_mantissa`；扩展 hybrid、head-support、noise penalty、generic suppression、anchor halo、support halo 等规则，并增加 compact visible audit。
- **修改目的**：在 EOS 口径已修正后，对 HotpotQA sample 1 做 66 方法搜索，同时回答“究竟是 sign、exponent、mantissa、head support 还是局部连续性在起作用”。
- **实验含义**：`signexp_shared` 仍是最短的满分方法；某些方法能提高 ans_mass_share 但分数较低，继续否定单指标最优化。
- **类型/影响**：低位表示消融 + selector 搜索。这里的 `sign_only` 是 SignExp 框架中的 `Q · Sign(K)`，不是独立 `Sign(Q) · Sign(K)` FullKV 实现。

### 14. `866543d` / `exp/phase2c22`

- **规模**：7 个文件，新增 237 行、删除 1 行。
- **主要内容**：在 answer oracle 中增加固定 seed 的 per-head、global-shared、layer-shared 随机 filler，记录随机种子和轻量审计指标。
- **修改目的**：把 C21 的一次随机 oracle 结果扩展为多 seed 重复实验，区分“共享范围的结构效应”和“恰好抽到某批 token 的偶然性”。
- **实验含义**：global shared 的 ans_mass_share 更高，但 per-head 的平均分更高，再次说明 mass 指标和生成质量并非单调对应。
- **类型/影响**：随机 oracle 对照。

### 15. `1c24875` / `exp/phase2c23`

- **规模**：6 个文件，新增 705 行；新增 `attn_hub/selfindex_attn.py`。
- **主要内容**：实现 SelfIndex 的 median centering、4 维 sign-code codebook、LUT 评分和 top-k 候选；只用压缩表示做检索，最终 attention 仍读取原始 full K/V。提供 source-style top64 fixed keep 和 SignExp-style sink4 fixed keep 两种版本。
- **修改目的**：在同一个 Retro runner、相同 full-KV 条件和相近预算下，把 SelfIndex 与 SignExp、SignOnly、ExactTopK、Retro、Quest 公平比较。
- **实验含义**：证明 SelfIndex source-port 能跑通；单样本可见 mass 较高，但还不能推出数据集级质量更高。
- **类型/影响**：新增外部方法复刻/对照算法。

### 16. `ec58ce7` / `exp/phase2c24`

- **规模**：5 个文件，新增 554 行；新增 `attn_hub/centered_signonly_attn.py`。
- **主要内容**：实现 full-KV 的 raw SignOnly、mean-centered SignOnly 和 median-centered SignOnly；加入 per-sample/per-layer center cache，避免每个 decode step 重复计算 prompt key 中心；接入 Llama/Qwen/config。
- **修改目的**：拆开 SelfIndex 中“sign-only 近似”和“centering”两个因素，判断收益来自符号检索还是 key 中心化。
- **实验含义**：HotpotQA 200 样本中 raw SignOnly 高于两种 centered 版本，median 略高于 mean；centering 不是稳定增益。SignExp shared 仍是合并表最高均分。
- **类型/影响**：新对照算法 + 缓存优化。这里的 full-KV SignOnly 采用 `Sign(Q) · Sign(K)`，与 C21 的 `Q · Sign(K)` 不同。

### 17. `925c034` / `exp/phase2c25`、`exp/phase2c26`

- **规模**：7 个文件，新增 424 行；新增 `attn_hub/c25_static_mask_attn.py`。
- **主要内容**：Full attention 可导出 step0 的 attention mass；外部 selection spec 可定义一组固定 token mask；`C25StaticMaskFullKV` 在后续生成中复用该 mask，并严格复用 SignExp sink4-comp/Retro-budget 的可见 token 数。
- **修改目的**：构造 83 个静态 oracle，在相同预算和正常 EOS 下独立控制 `ans_mass_share` 与 `visible_mass`，研究二者与复读、输出长度和 F1 的联合关系。
- **实验含义**：高 answer share、低 visible mass 仍会复读；高 visible mass 也不保证 EOS。SignExp 的优势更像答案聚焦与可用上下文覆盖之间的平衡。
- **C26 说明**：C26 steady/local64/EOS repeat audit 没有新增算法代码，因此 `exp/phase2c26` 和 `run/phase2c26-same-code` 都指向 C25 提交。
- **类型/影响**：静态 oracle 机制实验；C25 是系统优化分支和后续多模型分支的共同基线。

## 4. 没有独立代码提交的 C 系列实验

- **C2-C8**：完成多样本 trace、跨数据集 case、answer-mass/visible-mass 分析和 combined75 扩展，但缺少逐轮完整 runner 快照；相关累计代码只能可靠落在 C9。
- **C11-v2**：使用 C11 同一代码，只改变运行方式为 fast/no-trace。
- **C13**：复用 C10 runner 做 Clean150 正常长度实验。
- **C14**：只审计 SignExp/Retro 输出，没有新增代码节点。
- **C15**：复用 C10/C6 runner 汇总 HotpotQA 200 样本与多方法指标。
- **C16b/C16c**：在 C16 结果上做 group-aware head trace 和 Retro cluster-window 离线审计。
- **C26**：复用 C25 代码做 steady/local64/EOS 重复审计。

这些实验的结果有研究价值，但不应虚构成“每轮都改了算法代码”。

## 5. MagicPIG 分支

### 18. `acb5fda` / `exp/phase2mp`

- **分支基线**：从 C10 分出。
- **规模**：6 个文件，新增 607 行、删除 2 行；新增 `attn_hub/magicpig_lsh_attn.py`。
- **主要内容**：移植 MagicPIG 官方 SimHash/LSH 候选生成；按照“至少两次 hash collision”选 token，合并 sink/local/generated fixed keep；支持 source-faithful、budget-matched truncate/fill 变体。
- **修改目的**：让 MagicPIG 能在同一 Retro native runner 中参与 generation，而不是拿不同工程、不同 prompt 和不同预算的结果直接比较。
- **边界**：本轮主要验证 candidate generation，K=4/L=16、短输出，尚未移植完整 importance correction，不能当论文正式主表。
- **类型/影响**：外部基线 source-port。

### 19. `8f95553` / `exp/phase2mp2`

- **规模**：5 个文件，新增 101 行、删除 4 行。
- **主要内容**：固定官方常用 K=10、L=150、collision threshold=2，加入 no-correction 与 importance-correction 两条路径；记录输出长度、EOS/stop reason，并修复 Clean150 的评测/配置传递。
- **修改目的**：把 MP 的快速 smoke 升级为正常生成长度的 150 样本比较，并单独测量 importance correction 对生成轨迹的影响。
- **实验含义**：旧实现中 correction 显著降分，这个异常直接触发 MP3/MP4 的源码级复核。
- **类型/影响**：MagicPIG 配置修正 + correction 实验。

### 20. `b03e6f5` / `exp/phase2mp3`

- **规模**：6 个文件，新增 370 行、删除 37 行。
- **主要内容**：实现 system 与 HF reference 两种 projector scope、full layer 0/16、importance correction 和 runtime visible 统计；把 MagicPIG 运行摘要写入 prediction。
- **修改目的**：逐项对齐 MagicPIG 论文与官方源码，分离 projector scope、full layer 和 correction 三个容易混淆的实现因素。
- **实验含义**：MP3 发现 full016 和 projector scope 明显影响结果，但也暴露出 candidate 使用 centered key、attention/correction 仍使用 raw key 的空间不一致。
- **类型/影响**：论文忠实性复核与消融。

### 21. `f08efc8` / `exp/phase2mp4`

- **规模**：4 个文件，新增 272 行、删除 15 行。
- **主要内容**：让 sparse attention logits、correction dot 和 correction norm 与官方 centered-key 空间严格一致；明确 fixed token 不做 correction、value 保持 raw，以及 system/HF projector scope。
- **修改目的**：修复 MP3 中“候选空间和打分空间不一致”的已知偏差，防止把错误 source-port 的 correction 降分误写成官方算法结论。
- **实验含义**：MP3 old 结果仍保留用于对照，但标记 known mismatch；论文应引用 MP4 strict 口径。
- **类型/影响**：算法忠实性修复。

### 22. `6db33b8` / `exp/phase2mp5`

- **分支基线**：从 C25 分出，不是直接接在 MP4 后面；它把已经验证过的 MagicPIG 实现重新移入更完整的 C25 runner。
- **规模**：6 个文件，新增 1,813 行。
- **主要内容**：整合 per-KV-head bucket index、sparse collision count、strict key-space/correction、full016、运行统计，以及 same-fixed、paper-fixed、source-faithful 三类预算方案；加入 16-task runner 所需配置。
- **修改目的**：在 SignExp 主实验相同 runner 中建立可重复的 16-task MagicPIG baseline，并同时报告 source-faithful 和 budget-matched 结果。
- **类型/影响**：完整外部基线集成。它不应被理解为 Sys7 主算法的一部分。

## 6. SignExp 系统优化分支

这条分支从 C25 出发，目标不是继续改变 SignExp 的数学 selector，而是在保持 selected-token parity 的前提下降低 GPU 延迟。每一轮都必须区分“kernel 已实现”和“端到端已经更快且 parity 通过”。

### 23. `49f94a6` / `exp/phase2sys1`

- **规模**：5 个文件，新增 400 行、删除 4 行；新增 `attn_hub/signexp_gpu_attn.py`。
- **主要内容**：建立 `SignExpGpuOnlyFastPath`，预计算/缓存 SignExp key proxy，在 GPU 上完成 score、shared top-k、selected K/V gather 和 compact attention；扩展 throughput 测试和分阶段计时。
- **修改目的**：消除 CPU/offload 往返，先得到与 reference selector 语义一致的纯 GPU PyTorch 原型，再定位 score、top-k、union、gather、attention 中的真正瓶颈。
- **类型/影响**：系统原型，不允许通过改变 selector 语义换速度。

### 24. `c0fa684` / `exp/phase2sys2`

- **规模**：6 个文件，新增 1,085 行、删除 135 行；新增 `scripts/phase2sys2_system_eval.py`。
- **主要内容**：补齐论文系统评测路径，统一真实 LongBench parity、16K/32K throughput、CUDA event latency breakdown 和结果 schema；整理 RetroInfer GPU cache 路径和生成计时。
- **修改目的**：把 Sys1 的函数级原型变成可与 RetroInfer `--gpu_only` 在同 GPU、同模型、同上下文和同生成长度下比较的端到端实验。
- **类型/影响**：评测基础设施 + GPU cache 整理，重点是公平性和可复现性。

### 25. `57a03c3` / `exp/phase2sys3`

- **规模**：3 个文件，新增 782 行、删除 114 行。
- **主要内容**：在 `signexp_gpu_attn.py` 中加入 Triton score kernel、Triton gather/concat kernel 和 `triton` backend；评测脚本增加 kernel numeric parity、microbench 和端到端 kernel 模式。
- **修改目的**：第一次把 PyTorch 算子替换为专用 kernel，判断收益应优先来自 score 还是 gather。
- **实验含义**：gather kernel 可进入端到端；score kernel 因 selected-token rank/hash parity 问题未作为默认路径，top-k/shared union 仍是 PyTorch。
- **类型/影响**：部分 custom-kernel 原型，尚不是完整 fused selector。

### 26. `4ff15b1` / `exp/phase2sys4`

- **规模**：5 个文件，新增 1,928 行、删除 21 行；新增 `signexp_deep_fused_cuda.py`、`signexp_deep_fused_ext.cu` 和 Sys4 评测脚本。
- **主要内容**：Triton 计算分数，CUDA/Thrust 完成 per-head 排序和 rank-major shared union，Triton gather 后用 compact FlashAttention；注册 `deep_triton` backend。
- **修改目的**：把 score、union、gather、compact attention 连成更深的 GPU 路径，减少 Python/PyTorch 调度和中间张量。
- **实验含义**：真实样本 selected-token hash 未全部匹配 reference，16K/32K 也没有超过 RetroInfer GPU-only，因此只能标为 `kernel_partial_candidate`。
- **类型/影响**：深融合原型，不能把“有 CUDA 文件”直接等同于 paper-ready。

### 27. `09bc4c8` / `exp/phase2sys5`

- **规模**：5 个文件，新增 2,081 行、删除 20 行。
- **主要内容**：新增 `rank_major_union_from_topk` CUDA kernel；保持 reference score/top-k，只用 custom kernel 替换 shared union，并提供 custom-union + gather/Flash 组合；另保留 candidate/block-topM 近似原型。
- **修改目的**：Sys4 同时替换太多阶段，难以定位 parity。Sys5 采取受控方式，只替换 union，先证明这个阶段能保持 selected-token 一致。
- **实验含义**：custom union 变快，但端到端瓶颈仍主要在 reference score/top-k 和逐层 selector 调用。
- **类型/影响**：受控 kernel 消融。

### 28. `c6e40c6` / `exp/phase2sys6`

- **规模**：4 个文件，新增 2,731 行、删除 4 行。
- **主要内容**：加入 keep_bits=2 的 query-dependent LUT score Triton kernel，以及 block-local top-M、candidate merge、adaptive union/gather 路径；复用 Sys5 的 custom union extension。
- **修改目的**：避免对所有 token 生成完整高精度 score 后再做昂贵全局 top-k，利用 2-bit SignExp 只有有限 key 状态这一结构降低 score/top-k 成本。
- **实验含义**：top-k/union 仍是最大瓶颈，当前仍为 `kernel_partial_candidate`。
- **类型/影响**：算法等价目标下的结构化 kernel 优化。

### 29. `65c9116` / `exp/phase2sys7`、`stable/sys7-20260622`

- **规模**：5 个文件，新增 3,640 行、删除 13 行。
- **主要内容**：新增 score-epilogue local Top-M Triton kernel，提供 B512/M64、B1024/M128 等后端；CUDA 新增 rank-major union 与 direct compact K/V gather；把 score、局部 Top-M、final merge、union、gather 串成更少中间物化的 pipeline。
- **修改目的**：继续解决 Sys6 暴露的 top-k/union 主瓶颈，避免完整 score tensor 和分散的 selector/gather 调用。
- **如何理解 stable**：`stable/sys7-20260622` 表示当前保存和对比使用的稳定实验源码，不等于所有硬件、上下文和样本上已经证明绝对最快。性能结论仍应看 Sys7 parity 与 throughput 表。
- **Sys8 说明**：Sys8 只对 Sys7 做 profiler 和瓶颈确认，没有新源码，因此 `run/phase2sys8-same-code` 指向本提交。
- **类型/影响**：当前最新的 SignExp 系统实现节点。

## 7. Phase3 多模型与标准 EOS 分支

### 30. `ee428dd` / `exp/phase3m1`

- **分支基线**：从 C25 分出。
- **规模**：6 个文件，新增 113 行、删除 22 行。
- **主要内容**：扩展模型路径/最大长度配置；通过 `AutoConfig.model_type` 和 architectures 识别 Llama/Qwen；LongBench prediction 强制显式 task，并记录 model、attention type、EOS 策略等元数据。
- **修改目的**：把单一 Llama 运行范式扩展到 Llama long-context 与 Qwen，建立 16-task 双模型实验的共同 runner。
- **类型/影响**：多模型兼容和结果 schema，不改变 SignExp selector 公式。

### 31. `16efb5c` / `exp/phase3e`

- **规模**：9 个文件，新增 1,074 行、删除 109 行；新增 Qasper 运行与汇总脚本。
- **主要内容**：从 tokenizer、model config、generation config 合并所有标准 EOS id，支持 int/list/tuple，并在每步 generation 对整个 active EOS 集合停止；记录命中的 EOS id/text 和 stop reason。
- **修改目的**：不同模型的 EOS 配置并不相同。只检查 `tokenizer.eos_token_id` 会导致某些模型继续生成，从而污染跨模型质量比较。
- **实验设计**：Qasper 上比较 3 模型 × Full/SignExp/Quest/Retro，先做 EOS schema smoke，再做正式 generation。
- **类型/影响**：跨模型生成正确性修复 + Qasper 编排。会改变停止时机，不改变 selector。

### 32. `4fb13fa` / `exp/phase3f`

- **规模**：新增两个脚本，共 870 行；没有修改核心 attention/model 文件。
- **主要内容**：把 Phase3E 已验证的三模型、四算法、标准 EOS 流程应用到 HotpotQA，并生成 sample、score、EOS hit distribution 和完整性报告。
- **修改目的**：验证标准 EOS 逻辑不只在 Qasper 有效，并补齐第二个重点 QA 数据集。
- **类型/影响**：实验编排与汇总，不是算法提交。

### 33. `db770f3` / `exp/phase3g`

- **规模**：新增两个脚本，共 743 行；没有修改核心算法。
- **主要内容**：覆盖除 Qasper、HotpotQA 外的其余 14 个 LongBench 数据集，逐任务检查本地样本数、运行进度、分数和 EOS 分布。
- **修改目的**：把 Phase3E/F 的双任务验证扩展为完整 16-task、3-model、4-method 比较。
- **类型/影响**：批量实验编排与报告。

## 8. Transition Patch 分支

### 34. `9dcd932` / `exp/phase2c27`

- **分支基线**：从 C25 分出。
- **规模**：只新增 `scripts/phase2c27_transition_patch.py`，747 行；没有修改 attention、cache、model 或 config。
- **主要内容**：从真实 `signexpglobal_attn.py` 提取 Retro budget 函数，验证 1092/1093 token 转换边界；固定 38 个受影响样本，执行复现 gate、定点替换、20-task 重新评分和完整性审计。
- **修改目的**：历史 20-task SignExp 主表没有显式开启 `--retro_default_budget_match`。C27 只重跑真正会跨过“全量 attention 到稀疏 attention”边界的 38 个样本，评估这一配置差异是否实质改变总表。
- **实验含义**：38/38 prediction 变化，34/38 单样本分数变化，但 20-task Average 只从 40.03 变为 40.04。
- **类型/影响**：结果修补与审计工具。它启用既有算法开关，不新增新的注意力算法。

## 9. 文档提交

### 35. `8349212` / `docs(history): document reconstructed experiment timeline`

- **主要文件**：新增 `HISTORY_RECONSTRUCTION_zh.md`，143 行。
- **主要内容**：说明分支、标签、可信度、无代码实验、常用 Git/VS Code 查看命令和 Sys7 一致性验证。
- **修改目的**：让重建历史可被人正确阅读，避免把平行分支或同代码实验误解成一条线。
- **类型/影响**：纯文档，不改变任何算法、配置或结果。

### 当前这份详细说明

- **主要文件**：`HISTORY_COMMIT_DETAILS_zh.md`。
- **修改目的**：逐提交解释“改了什么、为什么改、是否改变算法”，作为代码学习索引。
- **类型/影响**：纯文档。具体提交号以 `git log -1 --oneline -- HISTORY_COMMIT_DETAILS_zh.md` 为准。

## 10. 推荐学习顺序

如果目标是理解本项目的 20-task 主算法，不必从 35 个提交逐个通读，建议按下面顺序：

1. `official-baseline..exp/phase2c9`：先看 SignExp 平台第一次完整出现。
2. `exp/phase2c9..exp/phase2c10`：理解 shared、layer-max、hybrid、support、IDF/halo 的候选规则。
3. `exp/phase2c20..exp/phase2c21`：理解正式 EOS 口径和 sign/exponent/mantissa 消融。
4. `exp/phase2c23..exp/phase2c24`：理解 SelfIndex、raw SignOnly、centered SignOnly 与 SignExp 的区别。
5. `exp/phase2c25..exp/phase2sys1`：从算法研究进入 GPU-only 系统实现。
6. `exp/phase2sys6..exp/phase2sys7`：查看当前最新系统 pipeline 的具体增量。

常用命令：

```bash
# 查看某次提交自身修改
git show --stat exp/phase2c24
git show exp/phase2c24

# 比较任意两个实验节点
git diff exp/phase2c23..exp/phase2c24

# 只看核心算法文件
git diff exp/phase2c23..exp/phase2c24 -- attn_hub/

# 查看所有分支和标签关系
git log --graph --oneline --decorate --all
```
