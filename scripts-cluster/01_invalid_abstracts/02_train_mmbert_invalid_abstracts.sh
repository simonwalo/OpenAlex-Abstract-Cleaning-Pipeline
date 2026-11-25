#!/bin/bash -l
#SBATCH -t 01:40:00
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -J modernbert-train
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.err

set -euo pipefail

module purge

: "${SIF_IMAGE:?Set SIF_IMAGE to the path of an Apptainer training image}"
PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"
MMBERT_BASE_MODEL_ID="${MMBERT_BASE_MODEL_ID:-jhu-clsp/mmBERT-base}"

cd "$PROJECT_DIR"

export PYTHONNOUSERSITE=1
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
mkdir -p "$HF_HOME"

echo "Starting ModernBERT training"
srun --ntasks=1 apptainer exec --nv \
    --bind "$PROJECT_DIR:$PROJECT_DIR" \
    --env PYTHONNOUSERSITE=1 \
    --env "HF_HOME=$HF_HOME" \
    "$SIF_IMAGE" python3 \
    scripts-cluster/01_invalid_abstracts/02_train_mmbert_invalid_abstracts.py \
    --model "$MMBERT_BASE_MODEL_ID" "$@"