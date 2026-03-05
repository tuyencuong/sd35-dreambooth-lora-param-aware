#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_MODEL="${1:-stabilityai/stable-diffusion-3.5-large}"
CHECKPOINT_DIR="${2:-$REPO_ROOT/checkpoints/checkpoint-20000-Aachen}"
OUTPUT_DIR="${3:-$REPO_ROOT/outputs/inference_aachen}"

python "$REPO_ROOT/src/inference.py" \
  --pretrained_model_name_or_path "$BASE_MODEL" \
  --checkpoint_dir "$CHECKPOINT_DIR" \
  --prompt "microstructure <num:phase_temp> <num:dist_edge> <cat:A_type> <cat:direction> <cat:angle>" \
  --numeric_params_json '{"phase_temp":850,"dist_edge":5}' \
  --categorical_params_json '{"A_type":"1","direction":"horizontal","angle":"perpendicular"}' \
  --num_images 1 \
  --num_inference_steps 30 \
  --guidance_scale 1.0 \
  --output_dir "$OUTPUT_DIR"
