# BioHub 云端训练（阿里云 A10 24G）

目标：在阿里云 `ecs.gn7i-c16g1.4xlarge`（16 vCPU / 60 GiB / 1×A10 24G）上训练
`TemporalUNet3D + SimpleNodeTransformer`，产出权重后再上传到 Kaggle Models 用于推理提交。

## 目录结构（服务器上）

```text
/mnt/e/cell/
├── cloud/                  # 本目录：环境、下载、训练脚本
├── scripts/                # 训练/预测/评估/分折脚本（从本地上传）
├── src/tracking_cellmot/   # 模型源码（从本地上传）
├── data/
│   ├── train/              # 398 个 *.zarr + *.geff 训练样本
│   └── test/               # 4 个测试样本
├── pretrained/             # pilkwang support pack 权重（下载或上传）
├── weights/                # 训练输出：weights/<method>/split_<fold>/
└── logs/                   # 训练日志
```

## 快速上手

### 一键部署（推荐）

在本地电脑上一条命令完成：打包代码 → 上传服务器 → 服务器装环境 → 拉数据 → 训练：

```bash
# 冒烟验证整条链路
cloud/deploy.sh martis@<server-ip> smoke

# 正式微调（50 epochs × 2 折，默认从 pilkwang 权重初始化）
cloud/deploy.sh martis@<server-ip> finetune

# 全量训练（50 epochs × 2 折）
cloud/deploy.sh martis@<server-ip> full
```

数据已在服务器上时自动跳过下载；环境已装好时自动跳过安装，重复执行只会续跑训练。

### 手动流程

```bash
# 1. 本地打包上传代码（在本地电脑跑，不含 data/）
bash cloud/make_bundle.sh          # -> dist/cloud_bundle_<ts>.tar.gz
scp dist/cloud_bundle_*.tar.gz martis@<server-ip>:/tmp/
ssh martis@<server-ip> "tar -xzf /tmp/cloud_bundle_*.tar.gz -C /mnt/e/cell"

# 2. SSH 到服务器
ssh martis@<server-ip>

# 3. 拉数据（服务器直连 Kaggle，58G，需要先放好凭据，见下）
bash /mnt/e/cell/cloud/bootstrap.sh smoke   # 一键：环境+数据+冒烟

# 4. 装环境（PyTorch cu126 + 全部依赖）
bash cloud/setup_env.sh

# 5. 冒烟测试（1 epoch / 2 iter / 8 帧，验证整条链路）
SPLIT=0 bash cloud/train.sh smoke

# 6. 微调（默认 50 epochs，两折）
SPLIT=all bash cloud/train.sh finetune

# 7. 全量训练（50 epochs，两折）
EPOCHS=50 SPLIT=all bash cloud/train.sh full
```

## Kaggle 凭据

服务器直连下载需要 Kaggle 凭据，二选一：

```bash
# 方式 A（推荐）：把本地的 access_token 直接拷过去
scp ~/.kaggle/access_token martis@<server-ip>:~/.kaggle/access_token

# 方式 B：环境变量
export KAGGLE_API_TOKEN=KGAT_xxxx
```

## 关键参数（全部可用环境变量覆盖）

| 变量 | 默认 | 说明 |
|---|---|---|
| `SPLIT` | 0 | 0 / 1 / all（LOO 两折：44b6、6bba） |
| `EPOCHS` | finetune=50, full=50, smoke=1 | 训练轮数 |
| `BATCH_SIZE` | 8 | A10 24G 可试 12 或 16 |
| `GRAD_ACCUM` | 2 | 有效 batch = BATCH × GRAD_ACCUM |
| `LR` | 1e-4 | 学习率 |
| `NUM_WORKERS` | 8 | 16 vCPU 下合适 |
| `EMA_DECAY` | 0.999 | EMA 权重 |
| `METHOD` | unet_transformer | 输出目录名 weights/<method>/split_<fold>/ |

训练输出：`weights/$METHOD/split_$SPLIT/edge_predictor_best.pth`（best）和
`checkpoint_last.pt`（可 `--resume` 断点续训）。

## 后台跑 + 看进度

```bash
nohup bash -c 'SPLIT=all bash cloud/train.sh finetune' > logs/train_console.log 2>&1 &
# 看实时进度
tail -f logs/train_console.log
```

## 权重上传到 Kaggle Models

训练完把 `weights/$METHOD/split_$SPLIT/edge_predictor_best.pth` + `config.json`
打包，用 Kaggle CLI 传成 model 或 dataset，然后在推理 notebook 里作为
`--init-weights` / model data source 加载（现有 notebook 流程不变）。

## 备选：数据不重新下载

本地已解压好的 `data/` 可以 rsync 上传（几十到上百 GB，取决于你本地带宽）：

```bash
# 在本地电脑跑
cloud/upload_data.sh martis@<server-ip>   # 只传代码
rsync -avP /mnt/e/cell/data/ martis@<server-ip>:/mnt/e/cell/data/
```
