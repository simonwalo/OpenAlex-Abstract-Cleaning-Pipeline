#!/bin/bash -l
#SBATCH -t 00:40:00
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -J Qwen-classifier
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.err

set -euo pipefail

module purge

: "${SIF_IMAGE:?Set SIF_IMAGE to the path of an Apptainer image with vLLM}"
PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"
QWEN_MODEL_ID="${QWEN_MODEL_ID:-Qwen/Qwen3.6-35B-A3B-FP8}"

cd "$PROJECT_DIR"
mkdir -p "$PROJECT_DIR/.cache/torch_cache" "$PROJECT_DIR/.cache/triton_cache"

echo "Starting Qwen weak-label generation"
srun --ntasks=1 apptainer exec --nv \
    --bind "$PROJECT_DIR:$PROJECT_DIR" \
    --env "QWEN_MODEL_ID=$QWEN_MODEL_ID" \
    --env PYTHONNOUSERSITE=1 \
    --env PYTHONUNBUFFERED=1 \
    --env "XDG_CACHE_HOME=$PROJECT_DIR/.cache" \
    "$SIF_IMAGE" python3 \
    scripts-cluster/01_invalid_abstracts/01_invalid_abstracts_classification_Qwen.py \
    --model "$QWEN_MODEL_ID" "$@"
