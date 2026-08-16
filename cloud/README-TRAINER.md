# BioHub 训练交付说明（代训练专用）

把本目录（`cloud/`、`scripts/`、`src/`、`artifacts/weights/`）解压到**任意目录**即可，
脚本全部按自身位置定位路径，不依赖 `/mnt/e/cell` 或任何绝对路径。

## 环境要求

| 项 | 要求 |
|---|---|
| 系统 | Linux（Ubuntu 18.04+/Debian 等），有 bash |
| GPU | NVIDIA 显卡，显存 ≥ 16G（推荐 24G），已装好驱动（`nvidia-smi` 能输出） |
| 磁盘 | 空闲 ≥ 200G（数据约 100G + 解压/中间产物） |
| 网络 | 能访问 `download.pytorch.org`（装环境） |
| Python | 不需要预装，脚本会用 uv 自动装 Python 3.12 |

## 数据两种给法（二选一）

1. **直接提供 data/ 目录**（推荐）：把 `data/train/` 和 `data/test/` 放进解压目录下。
2. 提供 Kaggle 凭据：把 `access_token` 放到 `~/.kaggle/access_token`（或设
   `KAGGLE_API_TOKEN` 环境变量），脚本会自动从 Kaggle 拉取（58G，耗时较长）。

## 一条命令开始训练

```bash
bash cloud/bootstrap.sh finetune
```

自动完成：装环境（已装则跳过）→ 准备数据（已有则跳过）→ 50 epochs × 2 折微调。

想先验证环境：

```bash
bash cloud/bootstrap.sh smoke      # 1 epoch 冒烟，几分钟
```

后台运行（断开 SSH 不中断）：

```bash
nohup bash cloud/bootstrap.sh finetune > logs/train_console.log 2>&1 &
tail -f logs/train_console.log
```

## 输出与回传

训练完成后把整个 `weights/` 目录打包回传即可：

```bash
tar -czf trained_weights.tar.gz weights/
```

里面每折两个文件：`weights/unet_transformer/split_0|1/edge_predictor_best.pth`
（best 权重，用于提交）和 `checkpoint_last.pt`（断点，用于续训）。

## 断点续训

训练中断后重跑**同一条命令**，会自动检测 checkpoint 并从上次位置继续，不会从头开始。

## 常见问题

- **`nvidia-smi` 不存在**：先装 NVIDIA 驱动，或者换一台有 GPU 的机器。
- **torch 装不上 / CUDA 不兼容**：默认 PyTorch 走 cu126。换 cu128：
  `TORCH_INDEX=https://download.pytorch.org/whl/cu128 bash cloud/setup_env.sh`
- **显存不够（OOM）**：降低 batch、提高累积步数，保持有效 batch 不变：
  `BATCH_SIZE=4 GRAD_ACCUM=4 bash cloud/train.sh finetune`
- **多张 GPU**：默认单卡。多卡时：`SINGLE_GPU=0 bash cloud/train.sh finetune`
  （脚本会把 UNet 用 DataParallel 拆到所有可见 GPU）。
- **想调轮数**：`EPOCHS=20 bash cloud/train.sh finetune`。
- **磁盘不足**：数据会占约 100G，训练中间不需要额外大空间，确认 `df -h` 后再开跑。

## 不需要动的东西

`cloud/deploy.sh`、`cloud/upload_data.sh` 是委托方本地上传用的，代训练者不需要。
`scripts/monitor_*.py`、`scripts/run_val6b_after_val44.py`、`scripts/package_trained_weights.py`
是 Kaggle notebook 流程的辅助脚本，训练用不到，忽略即可。
