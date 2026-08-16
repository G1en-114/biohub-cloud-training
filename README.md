# BioHub Cell Tracking — Cloud Training

Kaggle「BioHub Cell Tracking During Development」比赛的云端训练包。

包含：训练/推理/评估脚本（`scripts/`）、模型源码（`src/`）、云端一键部署脚本
（`cloud/`）、以及 pilkwang 的预训练权重（`artifacts/weights/`，CC0 许可）。

## 快速开始（代训练者看这里）

```bash
# 1. 解压/克隆到任意目录
cd biohub-cloud-training

# 2. 准备数据（二选一）
#    A. 把 data/train、data/test 放进仓库目录下
#    B. export KAGGLE_API_TOKEN=KGAT_... && bash cloud/download_data.sh

# 3. 一键：装环境 → 拉数据 → 50 epochs × 2 折微调
bash cloud/bootstrap.sh finetune

# 先冒烟验证环境（1 epoch，几分钟）
bash cloud/bootstrap.sh smoke
```

详细说明见 [cloud/README-TRAINER.md](cloud/README-TRAINER.md)。

## 目录结构

```text
cloud/                  # 一键部署：deploy / bootstrap / setup_env / download_data / train
scripts/                # train / predict / evaluate / make_loo_splits 等
src/tracking_cellmot/   # TemporalUNet3D + SimpleNodeTransformer 模型
artifacts/weights/      # pilkwang 预训练权重（微调初始化用）
```

## 训练方案

- 模型：TemporalUNet3D(32→64→128) + 1×1 检测头 + SimpleNodeTransformer(4 层交叉注意力)
- 数据：199 个训练样本（2 个胚胎），留一胚胎交叉验证 = 2 折
- 默认：batch 8 + grad accum 2、lr 1e-4、AMP fp16、EMA 0.999、50 epochs × 2 折
- 输出：`weights/unet_transformer/split_0|1/edge_predictor_best.pth` + `checkpoint_last.pt`
