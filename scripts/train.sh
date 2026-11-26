#!/usr/bin/env bash
# 训练启动脚本
# 用法: bash scripts/train.sh [extra args...]
set -euo pipefail
cd "$(dirname "$0")/.."

python train.py \
    --model_config configs/model_config.yaml \
    --data_config  configs/data.yaml \
    --ckpt_path    outputs/siglip2-20261119/last-lora.safetensors \
    --resume \
    --output_dir   ./outputs/siglip2-20261119 \
    --freeze_mode  none \
    --batch_size   32 \
    --accumulate   4 \
    --epochs       50 \
    --num_workers  6 \
    --patience     6 \
    --seed         116564863 \
    "$@"
