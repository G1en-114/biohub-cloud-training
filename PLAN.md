# BioHub Cell Tracking During Development — 参赛规划

> 更新日期：2026-08-11 ｜ 截止：2026-09-29（剩约 7 周）
> 奖金：$60,000，前 7 名 ｜ 类型：Research Code Competition（需公开代码/可复现）

## 1. 比赛理解

**任务**：在 3D+时间（T, Z, Y, X）的荧光显微镜视频中检测细胞，并在相邻时间点之间建立连接（边），输出一个 tracking graph；细胞分裂表现为一个父节点连出两条边。

**数据**：
- OME-Zarr v3 格式，单通道 uint16，单个样本通常为 `(100, 64, 256, 256)`，每个时间点一个 chunk。
- 训练集：`{name}.zarr` + 稀疏标注 `{name}.geff`（只标注了一部分细胞，未标注的节点不算 FP）。
- 测试集：只有 `.zarr`，规模约为训练集的一半左右；整个竞赛数据约 87.6 GB / 2.5 万文件。
- 体素物理尺度：Z = 1.625 µm，Y/X = 0.40625 µm。

**评分**（`score = adjusted_edge_jaccard + 0.1 × division_jaccard`）：
- 节点匹配：预测节点与 GT 节点做 7 µm 内的最优二分匹配。
- Edge Jaccard：只统计两端都匹配上 GT 边的预测边（TP/FP/FN），稀疏 GT 之外的多余边大多被忽略。
- Adjusted edge Jaccard：按预测节点总数惩罚：`max(0, jaccard × (1 − 0.1 × (T_pred − T_true)/T_true))`，所以**乱报节点会扣分**。
- Division Jaccard：在 GT 分裂 ±1 时间点的局部窗口内检查“父节点锚点 + 两条不同子分支 + 有向局部拓扑”，做最大基数二分匹配；权重只有 0.1，但在高分区间区分度大。
- 微平均：所有视频的 TP/FP/FN 先求和再算 Jaccard，大视频权重更高。

注意：官方指标之前有漏洞（division metric exploit），现在已打补丁，不要走“刷分”歪路。

## 2. 现状情报（公开资料）

| 方法 | 参考分数 |
| --- | --- |
| 官方 baseline：TemporalUNet3D + cross-attention transformer | 公开 notebook 约 0.505 |
| 规则/最近邻 baseline | 很低（~0.3 量级） |
| EMA + intensity cost tracking（社区公开） | LB 约 0.855 |
| “Yusuke” 系 fork | LB 约 0.885 |

主流路线：3D U-Net 类检测出中心点 → 用距离/强度/外观特征做 LAP 或 transformer 打分连接 → 分裂识别 + 后处理。官方仓库 `royerlab/kaggle-cell-tracking-competition` 提供了完整的训练/推理/评测/CSV 转换脚本，适合作为基座。

## 3. 总体技术路线

### Stage 0：环境与数据（1–2 天）
- 确认计算资源（Kaggle GPU / 本地 GPU / 云），Kaggle 上以 Notebook 为主，本地以调试+CV 为主。
- 下载竞赛数据（87.6 GB，建议 Kaggle 直接挂载，本地只保留样本或切片用于调试）。
- 搭建项目：fork/复制官方 baseline 仓库，用 `uv sync` 安装（torch、tracksdata、zarr v3、polars、scipy）。
- 跑通“预测 → geffs → CSV → 上传 → CSV → geffs → 本地评分”的完整闭环。

### Stage 1：评测闭环与 CV（3–4 天）
- 用官方 `evaluate.py` / `evaluate_datasets` 做本地评测，保证与 Kaggle 评分一致（用 patched metric）。
- 按 video 维度切 5 折（不能按时间点切，避免同视频泄漏），存 `dataset_splits.json`。
- 复现官方 baseline，确认 CV ≈ LB（0.5 左右）。
- 写 EDA：亮度分布、各样本时间点数、GT 节点/边/分裂数量、样本间差异、稀疏度。

### Stage 2：检测优化（第 2–3 周）
- 输入处理：per-sample 分位数归一化（官方 0.1%/99.9%）、Z/Y/X 各向异性采样、亮度/翻转增强、必要时反卷积/去噪。
- 模型：在 TemporalUNet3D 基础上试
  - 更深/更宽通道、分组卷积、注意力模块；
  - 中心点热图 vs 语义分割 vs 实例分割的监督方式；
  - 多时间窗口（window > 2）或双向时序注意力；
  - 预训练/伪标签（用高置信预测补训练集）。
- 后处理：7 µm 内局部极大值抑制（官方 pool-kernel-um=5µm，可调）、动态阈值、细胞大小/强度过滤。
- 关键目标：**提高节点召回的同时控制节点总数**（adjusted edge Jaccard 有节点惩罚）。

### Stage 3：连接/跟踪优化（第 3–4 周）
- 从简单的最近邻/LAP 开始，cost 用：距离（各向异性权重）、强度相似度、小窗口外观特征、运动一致性。
- 进阶：UNet 特征 + cross-attention transformer 打分（官方路线）；或训练边分类器。
- 处理稀疏标注：只在有 GT 边的行列上回传梯度；预测时不假设 GT 密度。
- 加规则约束：禁止 merge（一个节点最多一个父）、分裂最多两个子、细胞轨迹平滑性。

### Stage 4：分裂识别（第 4 周）
- 将“父节点两条出边”单独建模：距离/角度/几何启发式 → 分类器 → 局部拓扑校验。
- 利用官方 division 窗口（±1 时间点）和“分支证据”规则设计后处理，优先保 precision（FP 对 0.1 权重伤害大）。
- 用 GT 分裂样本做专门的验证集，单独统计 division Jaccard。

### Stage 5：后处理与集成（第 5 周）
- per-video / per-sample 阈值调整（不同视频亮度、细胞密度差异大）。
- 节点数量惩罚校准：统计每个视频的 `T_true` 估计，控制预测节点规模。
- 集成：多模型检测融合（取并集+NMS）、多方法边打分（加权/排序融合）、不同预处理 blend。
- 每步都用本地 CV 把关，确认提升是真实信号而不是过拟合公开 LB。

### Stage 6：提交与收尾（第 6 周）
- 提交格式：CSV，注意 int64、无 NaN（官方脚本已处理）。
- Research Code Competition 要求：整理干净的推理 notebook / 代码仓库、README、复现步骤，确保隐藏测试集上能直接跑。
- 写最终方案说明（方法、数据、训练细节、CV、最终模型）。

## 4. 里程碑（6 周倒排）

| 周 | 时间 | 目标 | 里程碑 |
| --- | --- | --- | --- |
| W1 | 8/11–8/17 | 环境 + 数据 + baseline | 本地 CV 闭环跑通，复现官方 baseline（~0.50） |
| W2 | 8/18–8/24 | 检测 + 连接改进 | CV 0.55–0.65，稳定提交 |
| W3 | 8/25–8/31 | 外观/时序成本 + 分裂 | CV 0.65–0.75 |
| W4 | 9/1–9/7 | 后处理 + 阈值 + 初版集成 | CV 0.75–0.82 |
| W5 | 9/8–9/14 | 精调 + 集成 + 冻结 final | CV 0.82+，多折稳定 |
| W6 | 9/15–9/22 | 最终提交 + 代码整理 | 满足 code requirements，交付完整方案 |

## 5. 分工建议（如果组队）

- A：数据/EDA/评测/可视化（数据集分析、CV 框架、错误分析）
- B：检测模型（U-Net 系列、训练 pipeline、后处理）
- C：跟踪/连接（成本函数、LAP/transformer、轨迹平滑）
- D：分裂 + 集成 + 提交（division 后处理、ensemble、代码仓库）

## 6. 关键风险与对策

- **数据太大、IO 慢**：按时间点 chunk 惰性加载；本地先下切片调试；Kaggle 上训练用挂载路径，缓存预处理结果。
- **稀疏 GT 导致训练信号弱**：用稀疏监督；必要时用检测器输出做伪标签，但要验证不放大偏差。
- **CV 与 LB 不一致**：坚持微平均、按视频切分、尽量模拟真实提交链路；以多次提交确认。
- **分裂分数难提升**：权重仅 0.1，先保证 edge Jaccard，再精细化 division；避免为了 0.1 牺牲主体分数。
- **时间风险**：只剩 6 周，优先把“检测 + 距离/强度 LAP”做成稳定管道，再逐步加复杂度。

## 7. 参考资料

- 官方 baseline：https://github.com/royerlab/kaggle-cell-tracking-competition
- 比赛主页：https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/overview
- 数据页：https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/data
- 官方公告（image.sc）：https://forum.image.sc/t/biohub-cell-tracking-during-development-kaggle-competition/121671
- 指标漏洞说明：https://www.kaggle.com/competitions/biohub-cell-tracking-during-development/discussion/727154
