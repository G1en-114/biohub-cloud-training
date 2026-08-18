# BioHub 细胞追踪 — 训练与提分方案

> 更新：2026-08-12 ｜ 截止：2026-09-29（剩约 7 周）
> 本地算力：RTX 5070 Laptop 8GB ｜ 数据：199 个训练视频（约 80GB）

## 1. 现状：公开方案能到什么分

从公开 notebook / 数据集 / dev.to 系列整理出的分数谱系：

| 方案 | 公开分数 | 核心做法 |
| --- | --- | --- |
| 官方 baseline（TemporalUNet3D + transformer） | ~0.505 | 检测 + 边打分，训练 3 epochs，基本无后处理 |
| 传统 CV 方案（0.855 notebook） | LB 0.855 | 多尺度 DoG 检测 + EMA 速度预测 + 匈牙利匹配（距离+强度代价）+ 运动重连 + linefit |
| 学习图 + 后处理（Yusuke 系） | LB 0.885–0.890 | 公开 UNet 权重 + ILP + 运动重连 + gap 恢复 + 安全分裂 + 边一致性剪枝 |
| D4 Edge TTA / blend | 更高 | 8 向 XY TTA 平均检测 logits 与边 logits、多预处理融合 |

关键结论：
1. **高分主要来自后处理，而不是重新训练**。Yusuke 0.890 使用的仍是官方 50ep 权重。
2. 0.855 的纯传统方案没有用任何深度学习，说明检测+跟踪的几何/强度代价已经很强。
3. 官方权重包 `biohub-tracking-support-pack-50ep-v1`（约 350MB）是所有高分 inference notebook 的公共底座。

## 2. 总体策略：两条线并行

### A 线（先拿提交，1–2 天）
下载公开权重包 → 复现“学习图 + ILP + 后处理”推理管线 → 在本地 199 个训练视频上做 CV → 立即提交。
目标：本地 CV 与 LB 稳定在 **0.85+**。

### B 线（自研训练，2–4 周）
用官方训练代码自己训练更强的检测/边模型，替代公共权重：
- 训练更久（50 → 300–400 epochs）、加 EMA、TTA、多 checkpoint；
- 尝试 DeepCenter 中心先验、伪标签/密集轨迹生成（flow GT）；
- 训练自己的“局部关联排序器”（公开版只有 7 epoch，val AP 0.978，有提升空间）；
- 集成多个 checkpoint（50/300/350/400ep）。
目标：CV **0.90+**，最终提交不再依赖公开权重。

## 2.1 讨论串核实后的关键结论（2026-08-12）

### 最重要的一条：公开权重“看过全部 199 个训练视频”

- 公开支持包的 `split_manifest.json` 把 199 个训练视频全部列在 train 中，所谓“test 40 个”也在这 199 个里。
- 用这些权重在训练集上做 CV，等于在记忆过的数据上评分：本地看起来很干净，后处理开关的结论会**反向**（有人实测：关闭某后处理本地 +0.0184，提交后 -0.003，方向直接翻转）。
- 因此我们现在的 4 折 CV（0.894–0.930，平均约 0.910）只能当作“复现公开管线 + 快速检查”，**不能当作真实泛化能力**。
- 要得到可信 CV，必须自己训练，并做 **leave-one-embryo-out**：两个真实胚胎差异很大（标注稀疏度约 1% vs 9%，division 数量 26 vs 125）。

### 指标本身的几个事实

- 节点匹配 7 µm，匹配不上不算 FP；**多报 10% 节点只付出约 1% 的分数代价，检测召回远比精度值钱**。两个模型取并集前必须合并重复节点，否则白付 ~9% 节点惩罚。
- 匈牙利式 one-to-one linker **构造上 division Jaccard = 0**，等于把 0.1 分全丢了；patch 后 division 必须是 7 µm 内真实的 parent→两个 daughter 结构，旧的弱连通 hack 已失效。
- 分数可以 >1.0；把预测节点总数估准（density/texture regression，人头计数思路）也能直接加分。

### 社区验证过的方向（按价值排序）

1. **检测是最大杠杆**：多尺度 DoG 单靠检测改进就把 0.786 → 0.826；所有高分方案第一步都是把节点召回做满。
2. **关联比“多训一个 seed”更值钱**：两 seed logit blend 到 0.910 后，更多人从 association consistency 获益，而不是继续加 seed；对模糊的 parent link 做多视角/不确定度判断。
3. **短程关联才是瓶颈**：公开基线里长链接几乎全错，剩余错误集中在“同一步里两个候选都离 parent 2 µm”的情况；先解决两帧内的局部歧义。
4. **稀疏监督可以改造成 peak detection**：不把所有像素当二分类，而是对每个 GT 点做局部 softmax / margin loss（peak 比邻居高至少 T），未标注像素不进 loss。这是稀疏标注下更稳的检测训练目标。
5. **密集伪标签路线可行但周期长**：用 5 个开源 tracker + 一致性投票生成短轨迹（2–3 帧），再给检测/关联模型当 dense supervision；flow/affinity field 是同一个方向。
6. **division 单独做第二阶段**：先学会不分叉的普通轨迹，再用分类器/更长时序判断分裂；只在两帧里判断分裂连人都不可靠。公开 synthetic 数据集（18.5 GB，165k 分裂）适合先预训练再在真实数据上微调。
7. **CV 与 LB 会错位**：公开权重 + 训练集 CV 系统性乐观；后续每个改动都要在 leave-one-embryo-out 下验证，不能只看训练集折叠。

### 当前公开权重 4 折实测（2026-08-12）

| split | score | adj_edge | division | node_recall |
| --- | --- | --- | --- | --- |
| 1 | 0.9051 | 0.9051 | 0.0000 | 0.9923 |
| 2 | 0.8940 | 0.8912 | 0.0278 | 0.9926 |
| 3 | 0.9305 | 0.9236 | 0.0690 | 0.9962 |
| 4 | 0.9094 | 0.9064 | 0.0303 | 0.9940 |

平均约 **0.9098**。这只是“公开权重 + 训练集”的重现分数，不能代表真实泛化。

### 提交记录（2026-08-13）

| 版本 | 方案 | LB | 备注 |
| --- | --- | --- | --- |
| v4 | exp034 CPU | 无分 | 评分阶段超时 |
| v5 | exp034 T4 x2（单模型） | 0.885 | 双模型集成前基线 |
| top913 v1 | 公开 Top913（双 seed + DeepCenter veto） | 运行中 | 目标 0.91+ |

## 3. 评测与 CV 设计（不变）

- 指标：`score = adjusted_edge_jaccard + 0.1 × division_jaccard`，全视频微平均。
- 节点匹配阈值 7 µm；预测节点数有 10% 惩罚系数，**多报节点会扣分**。
- 稀疏 GT：未标注细胞不算 FP，训练时只用有 GT 边参与监督。
- CV：199 个视频按样本切 5 折（`data/train/dataset_splits.json`），同视频不跨折。
- 提交闭环：`predict → .geff → geffs_to_csv → 上传 → csv_to_geffs → evaluate.py`，本地评分与 Kaggle 一致。
- 优先看本地 CV，不追公开 LB 噪声。

> 2026-08-12 修正：199 个训练样本实际只来自 **2 个真实胚胎**。样本 5 折只能用于后处理参数扫描；自训模型的真实泛化必须用 **leave-one-embryo-out**（44b6 ↔ 6bba）。公开权重已看过全部 199 个视频，用它做训练集 CV 不可信。

## 4. 数据与 IO 约定

- 每个样本 `(T, 64, 256, 256)` uint16，Zarr v3 按时间点分块；物理尺度 (1.625, 0.40625, 0.40625) µm。
- 归一化：per-sample 0.1%–99.9% 分位数（官方训练/推理一致），clamp 到 [0,1]。
- 训练默认下采样 (Z,Y,X) = (1,4,4)，即输入约 (64, 64, 64)，推理时把坐标放大回原分辨率。
- 检测 NMS：局部极大 + 5 µm pool kernel（`pool-kernel-um=5.0`）。
- IO：只按时间点惰性读 zarr；训练 dataloader 每 batch 只加载所需两帧；NTFS 上文件多，避免频繁全目录扫描。

## 5. A 线：复现高分推理管线（本周完成）

步骤：
1. 下载 `pilkwang/biohub-tracking-support-pack-50ep-v1`（含 repo + weights + wheels，349MB）。
2. 把 `reference/` 下三个 notebook（0.855、exp034、yusuke-046）的推理代码整理成本地脚本：
   - 检测：TemporalUNet3D + det threshold 0.97–0.99；
   - 边：transformer edge probability；
   - 构图：ILP（edge weight = -learned prob，appearance/disappearance 0.1，division 1.0）；
   - 运动重连：速度外推 λ=0.5，紧门 6 µm、松门 10 µm，学习边概率加成 0.75；
   - gap 恢复：1 帧 gap + 严格 gap2；
   - 安全分裂：父距离 ≤10.5 µm、姊妹距离限制、帧/全局数量上限；
   - 边一致性剪枝：距离 >8.8–9.2 µm、运动 >6.2–6.8 µm、learned prob <0.010–0.015、单次最多剪 40–90 条；
   - 单亲修复、孤立节点剪除、坐标 linefit 平滑。
3. 本地对 199 个训练视频跑 CV；调 det threshold / ILP 权重 / 剪枝上限。
4. 生成 submission.csv 提交，确认 CV≈LB。

### 关键超参（来自公开 notebook，作为起点）

```text
DET_THRESHOLD           0.97–0.99
DET_TTA                 flip4 / d4（logits 逆变换后平均）
EDGE_TTA                d4（8 视图特征，identity 权重 0.125）
ILP_EDGE_WEIGHT         -1.0 × edge_prob
ILP_APPEARANCE_WEIGHT   0.1
ILP_DISAPPEARANCE       0.1
ILP_DIVISION_WEIGHT     1.0
MOTION_RELINK_TIGHT_UM  6.0
MOTION_RELINK_RELAX_UM  10.0
MOTION_VELOCITY_WEIGHT  0.5–0.55
MOTION_LEARNED_BONUS    0.75
SAFE_DIV_PARENT_MAX_UM  10.5
EDGE_CONSENSUS          距离>8.8µm & 运动>6.2µm & prob<0.015，cap 40–90 条
```

## 6. B 线：自研训练

### 6.0 自研训练的新优先级（由 2.1 推导）

1. **建立可信 CV**：用 `train_unet_transformer.py` 自训两个模型（44b6 / 6bba 互斥训练），形成 leave-one-embryo-out 的 CV。这个 CV 是后续一切取舍的唯一裁判。
2. **检测模型**：训练更久 + EMA + TTA + sparse peak-detection loss（margin/局部 softmax）+ 可选 density 头把节点总数估准。
3. **关联一致性**：不盲目加 seed；对低置信/多候选边做多视图平均，优先修短程歧义；公开 0.91 后的收益大多来自这里。
4. **division 第二阶段**：先保证无分叉轨迹，再用 classifier 补分裂；用 synthetic 数据集预训练分裂模型，真实数据微调。
5. **密集伪标签 / flow GT**：时间允许再做，用 5 个 tracker 一致性生成短轨迹。

### 6.0.1 训练脚本（已就绪，2026-08-12）

- LOO 划分：`scripts/make_loo_splits.py` → `data/train/loo_splits.json`
  - fold 0：train=6bba（128），test=44b6（71）
  - fold 1：train=44b6（71），test=6bba（128）
- UNet+Transformer（可训边模型，已加 `--grad-accum`）：
  ```bash
  BIOHUB_VAL_EMBRYO=44b6 bash scripts/train_loo_unet_transformer.sh
  BIOHUB_VAL_EMBRYO=6bba bash scripts/train_loo_unet_transformer.sh
  ```
  默认 batch=1、grad_accum=8（本地 8GB 安全参数）；用 `BIOHUB_EPOCHS`、`BIOHUB_LR`、`BIOHUB_MAX_ITERS` 覆盖。
- Full-frame center detector（更快、只训检测，自带 snapshot / resume / gate）：
  ```bash
  BIOHUB_VAL_EMBRYO=44b6 bash scripts/train_loo_full_frame.sh
  BIOHUB_VAL_EMBRYO=6bba bash scripts/train_loo_full_frame.sh
  ```
  已加显式 `--val-embryo`，不再依赖随机 seed 决定留出集。
- 冒烟测试（已通过单视频 1 epoch）：
  ```bash
  BIOHUB_EPOCHS=1 BIOHUB_MAX_ITERS=2 BIOHUB_BATCH_SIZE=1 BIOHUB_GRAD_ACCUM=1 \
    BIOHUB_VAL_EMBRYO=44b6 bash scripts/train_loo_unet_transformer.sh
  ```

### 6.1 检测模型（核心）

基线：`scripts/train_unet_transformer.py`（TemporalUNet3D，联合训练检测+边）。

8GB 显存适配：
- batch_size 16 → **2–4**，配合梯度累积等效 16；
- 或 `--downsample 1,4,4` 保持，`--unet-layers 32,64,128` 起步；
- 先跑 `--debug-video` 单视频 1 epoch 冒烟，确认不 OOM；
- Kaggle T4×2 跑长时间训练（50ep → 300ep）。

训练改进清单（按预期收益排序）：
1. **训练时长**：官方只训了 3ep（未收敛）；公开支持包已到 50ep，社区有 300–400ep checkpoint。先把 50ep 复现到位。
2. **EMA 权重**：推理用指数滑动平均参数，稳定检测/边概率。
3. **TTA**：flip4/d4 检测 logits 平均 + 共享节点上的多视图边 logits 平均（公开 blend notebook 的做法）。
4. **中心先验**：DeepCenterUNet3D 作为辅助检测/veto（gap、安全分裂的确认门）。
5. **伪标签 / 密集轨迹**：用高置信推理结果给未标注细胞补标签，或用光流+稀疏 GT 生成 dense flow GT（社区讨论中的“winning formula”方向）；风险是放大偏差，需 CV 把关。
6. **损失与监督**：中心点热图回归容易零坍缩（<0.1% 正体素），保持稀疏监督 + focal/BCE 权重；可试高斯半径、多尺度监督。

讨论串补充：检测训练建议直接用 **sparse peak detection loss**（对每个 GT 中心做局部 softmax + margin，未标注像素不进 loss），而不是把全图当二分类。公开多尺度 DoG 能到 0.826，说明检测的空间尺度先验也很重要。

### 6.1.1 当前架构（TemporalUNet3D + transformer）的自训实操方案

目标不是重新发明架构，而是把提交里那两个公开权重自己重训出来：

1. **可信数据划分**：`data/train/loo_splits.json` 已就绪。
   - fold 0：train=6bba（128），val=44b6（71）
   - fold 1：train=44b6（71），val=6bba（128）
2. **诚实性约束**：公开权重看过全部 199 个视频，所以 LOO 模型必须从零训（或只用公开合成数据预训练），不能用公开权重初始化后还拿 LOO 当验证。最终提交模型可以再用公开权重在全部数据上微调。
3. **训练配置（Kaggle T4 x2）**：
   - batch 8–16（2 卡 DataParallel），梯度累积等效 16–32；
   - epochs 100–300，`lr=1e-4` + AdamW + cosine decay + 5% warmup；
   - 梯度裁剪 1.0；检测 loss 权重 1.0–10，负样本权重 1e-2；
   - EMA 参数用于推理，按 LOO 验证折选最优 checkpoint。
4. **训练目标**：`edge loss + det_loss_weight × det loss`，和当前架构一致；检测先按现有 sparse 监督训，recall 上不去再换 peak/margin loss。
5. **推理接入**：自训权重替换公开 `edge_predictor_best.pth`，走同一套 D4 TTA + ILP + 后处理；先单 seed 提交，再和公开双 seed 做三模型融合。
6. **验收标准**：LOO 两折的平均 score 超过公开权重在对应胚胎上的分数，才说明自训值得继续；否则继续用公开权重，只调后处理/division。
7. **后续增强**：边模型训到收敛后，再用 `biohub-local-association-ranker-unet300-v1` 的 22 特征路线单独训练 local ranker；division 用合成数据预训练 + 真实数据微调。

### 6.1.2 训练脚本能力（已实现并冒烟验证）

- `--grad-accum`：梯度累积，本地 8GB 用 batch=1 + accum=8；
- `--amp`：fp16 autocast + GradScaler（loss 已排除在 autocast 外）；
- `--ema-decay`：EMA 推理权重，最佳 checkpoint 保存 EMA 参数；
- `--resume`：从 `weights/<method>/split_<n>/checkpoint_last.pt` 续训；
- `--seed` / `--max-frames`：复现实验 / 冒烟限帧；
- 单视频 2 epoch 冒烟 + resume 续跑已通过。

下一步：本地先跑 LOO 全量 1 epoch 估时间，然后转 Kaggle T4 x2 长训。

### 6.2 边/关联模型

- 官方路线：cross-attention transformer 对 (t,t+1) 全部节点对打分，softmax（允许分裂、禁止 merge）。
- 公开“local association ranker”（7ep，val AP 0.978）是更轻的 reranker：特征含 edge_prob、出/入度、帧数、7 µm 密度、rank、距离、运动、t_norm。可以自己训到收敛（更多 epoch + 更多特征 + GBDT/MLP）。
- 多帧窗口：window 2 → 3–4，给边模型更多时序上下文。

### 6.3 分裂

- 分裂在总分只占 0.1，但高分区间区分度大。
- 官方安全分裂后处理优先保 precision：几何过滤（父/姊妹距离）+ 帧内/全局数量上限。
- 单独统计 division Jaccard，阈值用验证折调，不以总分掩盖分裂退化。

### 6.4 集成

- checkpoint 集成：50ep / 300ep / 350ep / 400ep 的检测 logits 平均；
- 后处理参数 ensemble：不同 det threshold / ILP 权重 / 剪枝力度，投票或按分数选优；
- 多预处理 blend（不同归一化/去噪），公开 blend notebook 已验证有效。

## 7. 周计划（7 周）

| 周 | 日期 | 任务 | 目标 |
| --- | --- | --- | --- |
| W1 | 8/10–8/16 | 数据、环境、CV 闭环（已基本完成） | 本地评测跑通 |
| W2 | 8/17–8/23 | A 线：支持包 + 后处理复现 | CV/LB ≥ 0.85，首次稳定提交 |
| W3 | 8/24–8/30 | B 线：检测训练 50ep + EMA + TTA | 自训权重 CV ≥ 0.85 |
| W4 | 8/31–9/6 | 检测 200–400ep、DeepCenter、伪标签实验 | CV ≥ 0.88 |
| W5 | 9/7–9/13 | 关联排序器 + 多帧窗口 + 分裂调优 | CV ≥ 0.90 |
| W6 | 9/14–9/20 | 集成 + 后处理精调 + 提交验证 | CV/LB ≥ 0.92 |
| W7 | 9/21–9/29 | 冻结模型、代码整理、最终提交 | 满足 code requirements |

## 8. 算力与风险

- 本地 5070 8GB：冒烟测试、CV、后处理调参；长时间训练放 Kaggle T4×2。
- 磁盘：E 盘剩 97GB；训练缓存/中间产物控制在 20GB 内，预测 geff 很小。
- 风险：
  - 自训模型可能不如公开 50ep 权重 → 以 CV 为准，不行就继续用公开权重+自己后处理；
  - 伪标签放大稀疏 GT 偏差 → 严格按折验证；
  - CV 与 LB 不一致 → 保持同一提交链路，多次提交确认；
  - 指标已打补丁，不要尝试 exploit。

## 9. 参考资料

- 官方 baseline：https://github.com/royerlab/kaggle-cell-tracking-competition
- 0.855 EMA + Intensity Cost：https://www.kaggle.com/code/amanatar/biohub-0-855-ema-intensity-cost-tracking
- Exp034 Safe Div Precision：https://www.kaggle.com/code/beicicc/biohub-exp034-yusuke-safe-div-precision
- Yusuke LB0.890 fork：https://www.kaggle.com/code/khj1222/biohub-yusuke-lb885-fork
- D4 Edge TTA / Blend：https://www.kaggle.com/code/pilkwang/biohub-cell-tracking-blend-preprocessings
- 支持包：https://www.kaggle.com/datasets/pilkwang/biohub-tracking-support-pack-50ep-v1
- 350ep checkpoint pin：https://www.kaggle.com/datasets/hongdaekim/biohub-350ep-checkpoint-pin-v1
- dev.to BCT 系列：https://dev.to/kito2718/bct4-3d-u-net-bottlenecks-and-minimal-cv-score-improvement-04483-04578-43fj
