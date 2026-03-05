#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-$REPO_ROOT/checkpoints}"
HF_REPO_ID="${HF_REPO_ID:-<YOUR_HF_REPO_ID_WITH_CHECKPOINTS>}"

if [[ "$HF_REPO_ID" == "<YOUR_HF_REPO_ID_WITH_CHECKPOINTS>" ]]; then
  echo "Set HF_REPO_ID before running, e.g.:"
  echo "  HF_REPO_ID=my-org/microstructure-sd35-checkpoints $0"
  exit 1
fi

mkdir -p "$OUT_DIR/checkpoint-20000-Aachen" "$OUT_DIR/checkpoint-22000-UHCS_only_parameters"

download_lora() {
  local ckpt="$1"
  if huggingface-cli download "$HF_REPO_ID" "$ckpt/pytorch_lora_weights.safetensors" --local-dir "$OUT_DIR"; then
    return 0
  fi
  huggingface-cli download "$HF_REPO_ID" "$ckpt/model.safetensors" --local-dir "$OUT_DIR"
}

download_lora "checkpoint-20000-Aachen"
download_lora "checkpoint-22000-UHCS_only_parameters"

echo "Checkpoint download complete: $OUT_DIR"
