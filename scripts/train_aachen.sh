#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${1:-$REPO_ROOT/data/aachen/train}"
OUTPUT_DIR="${2:-$REPO_ROOT/outputs/aachen_run}"
ACCEL_CONFIG="${3:-$REPO_ROOT/configs/accelerate_single_gpu.yaml}"

accelerate launch --config_file "$ACCEL_CONFIG" "$REPO_ROOT/src/train.py" \
  --pretrained_model_name_or_path "stabilityai/stable-diffusion-3.5-large" \
  --instance_data_dir "$DATA_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --param_schema "Aachen" \
  --train_batch_size 6 \
  --gradient_accumulation_steps 1 \
  --learning_rate 8e-5 \
  --text_encoder_lr 1e-6 \
  --rank 256 \
  --max_train_steps 20000 \
  --checkpointing_steps 2000 \
  --mixed_precision bf16 \
  --seed 42
