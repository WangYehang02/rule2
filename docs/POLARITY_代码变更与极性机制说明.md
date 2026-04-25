# FMGAD 极性相关代码变更与当前机制说明

本文档概括**为缓解无监督异常检测中「极性/分数方向」不稳（如 AUC 长期低于 0.5）所做的工程改动**，并说明**当前在推理/采样时实际采用的翻转机制**。**标签 `y` 不进入极性决策**；AUC 等仅用于**事后**评估。

---

## 一、主要修改清单（按模块）

### 1. `utils.py`

- **`compute_node_degree_tensor`**：按无向边统计各节点度，供 spearman( score, degree ) 使用。  
- **`calibrate_polarity_lcc_spearman`（保留并增强）**  
  - 仍基于 **Spearman( score, LCC )**；若 `rho < lcc_spearman_threshold`（如 −0.05）则对分数做与历史 `flip_score` 一致的 **线性 [0,1] 归一化再 1−x**（退化情形用取负）。  
  - **返回**改为三元组：`(score, flipped, diagnostics_dict)`，便于记录 `rho_lcc`、是否翻转等。  
- **`calibrate_polarity_auto_vote`（新增，核心）**  
  - 多探针 + 投票，详见下文「当前机制」第二节。  
  - 输出：`(score_calibrated, did_flip, diagnostics_dict)`，内含各探针 vote / confidence、`flip_votes` / `keep_votes`、`sum_confidence` 等。  
- 辅助：无向边去重、顶 q 子图诱导边数等，**全部只用 score 与 `edge_index` 导出的图统计**。

### 2. `res_flow_gad.py`

- 引入 **`polarity_mode`** 及一组投票超参；在 `sample()` 得到重构分数（及可选图平滑）后，**统一经 `_apply_score_polarity`** 做无监督极性处理（不再在若干分支里散落重复逻辑）。  
- **`_resolved_polarity_mode()`**（向后兼容老 YAML）：  
  - 若显式设置 `polarity_mode`，则**优先**用其值；  
  - 否则：若 `lcc_spearman_polarity: true` → 等价于 **`legacy_lcc`**；若分位/聚类开关为真 → 对应 `quantile_rank` / `kmeans`；否则为 **`plain`**（沿用原 `flip_score`、K-Means、分位秩等布尔组合）。  
- **`_apply_score_polarity` 分支**（与 `y` 无关）：  
  - `off`：不校准。  
  - `auto_vote`：调用 `calibrate_polarity_auto_vote`（需已预计算 LCC + 度）。  
  - `legacy_lcc`：调用 `calibrate_polarity_lcc_spearman`。  
  - `quantile_rank` / `kmeans`：走原有 `_apply_polarity_calibration` 内对应无监督逻辑。  
  - 其它/默认：`plain`。  
- **`forward()` 预计算**：在 **`legacy_lcc` 与 `auto_vote`** 下为全图算一次 **节点 LCC**；仅在 **`auto_vote`** 下再算 **节点度**（`compute_node_degree_tensor`）。  
- 每次 `sample` 在最佳 time 点保存 **`_last_sample_polarity`** 诊断；`forward` 的返回里增加 `polarity_mode` 与 `polarity_diagnostics`（供 JSON/报告）。

### 3. `main_train.py`

- 从 YAML 读入并传入模型：  
  `polarity_mode`、`polarity_vote_q`、`polarity_vote_margin`、`polarity_min_confidence`、`polarity_lcc_rho_strong`、`polarity_deg_rho_strong`、`polarity_connectivity_rel_gap`、`polarity_verbose` 等。  
- **未写 `polarity_mode` 时行为与改前由布尔字段决定的行为一致。**

### 4. 配置文件

- 对 **enron / disney / reddit / books** 的 `*_best.yaml`：设置 **`polarity_mode: auto_vote`** 与一组较稳健默认；**`weibo_best` 可保持不改为其它策略**。  
- 原 **`lcc_spearman_threshold`** 在 `legacy` 与 `auto_vote` 的 LCC/度探针中仍作阈值/兼容参考（具体见 `auto_vote` 的 `legacy_lcc_threshold` 形参）。

### 5. `run_polarity_eval.py` 与 `results/`

- 四数据集 × 多 seed ×（`auto_vote` vs `legacy_lcc`）**批量**调用 `main_train`；支持 **`--python`** 指定带 PyTorch 的解释器、**断点续跑**（已存在的 `{dataset}_seed{seed}_{mode}.json` 可跳过重训）。  
- 输出汇总 Markdown、各次 JSON 与 **`POLARITY_EVAL_FULL_REPORT.md`** 等。  
- **`.gitignore`** 补充：大日志、临时 `pol_*` 目录、torch 生成的临时 `propagate_*.py` 等，避免误提交。

### 6. 未改动的原则

- **不**在极性分支中读 `y`。  
- 翻转在数值上**统一**为对当前分数的 **min-max 到 [0,1] 再 `1−x`**（与历史 `flip_score` / LCC 翻转口径一致），避免「同一套代码多套翻转公式」。

---

## 二、当前采用什么机制做「极性翻转」

实际生效方式由 **`polarity_mode`（及未设置时的回退）** 决定。下面为各模式**何时对分数做上述线性翻转**的要点。

| 模式 | 机制要点 |
|------|----------|
| **`off`** | 不做极性处理，分数原样使用（除你另行配置的 `flip_score` 等之外——见 `plain`）。 |
| **`legacy_lcc`** | **单探针**：`rho = Spearman( score, LCC )`；若 `rho < lcc_spearman_threshold` 则**翻转**；否则不翻。 |
| **`auto_vote`（多数据集主配置在用的策略）** | **三探针，每票 flip / keep / abstain，带 margin 与总置信度门限**：<br>• 探针 A：与 legacy 同构的 LCC 相关（`rho` 过负 → flip 票、过正 → keep 票、中间带 → abstain）。<br>• 探针 B：Spearman( score, **度** )，同样三分票 + 每票 confidence。<br>• 探针 C：**top-q 高分**节点诱导子图的**无向边密度** vs 全图密度，相对差距 over **connectivity 类 gap** → flip / keep / abstain，并有 confidence。<br>令 `flip_votes` / `keep_votes` 为有效 flip/keep 票数。仅当 **同时满足**：<br>① `flip_votes >= keep_votes + polarity_vote_margin`；<br>② `sum_confidence >= polarity_min_confidence`；<br>③ 至少 1 票 **flip**；<br>才执行**线性翻转**；**否则不翻**（保守弃权，缓解「单相关弱噪声就误翻」）。 |
| **`kmeans` / `quantile_rank`** | 沿用原有无监督 K=2 聚类/分位秩**路径**中的规则（`polarity_hybrid` 等仍与旧行为一致），**不**经 `auto_vote` 投票。 |
| **`plain`（回退 / 老配置无显式 mode）** | 按原有 **`_apply_polarity_calibration`**：例如仅 **`flip_score`** 数据集先验翻转、或 kmeans/quantile 开关组合。 |

**四个目标数据集在仓库中的主 YAML** 上：当前**默认是 `polarity_mode: auto_vote`**，即上述**多探针投票**机制；若你改回 `legacy_lcc` 或仅开 `lcc_spearman_polarity` 且不设 `polarity_mode`，则回到 **LCC–Spearman 单阈值**。

---

## 三、与「问题是否解决」相关的一句话

`auto_vote` 旨在**在不用标签**的前提下，用**多证据+弃权**减少误翻；是否改善 **AUC&lt;0.5 等现象**与**数据与超参**强相关，**需以** `run_polarity_eval` **或你自有表格中的指标为准**（见 `results/POLARITY_EVAL_FULL_REPORT.md`）。

---

*若后续只调 YAML 而不再改 Python，请优先在 `polarity_min_confidence` / `polarity_vote_margin` / `polarity_vote_q` 等上小步重跑评估。*
