#!/bin/bash -l
#SBATCH -t 01:00:00
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -J title-abstract-mismatch-qwen
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.err

set -euo pipefail

module purge

: "${SIF_IMAGE:?Set SIF_IMAGE to the path of an Apptainer image with vLLM}"
PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"
QWEN_MODEL_ID="${QWEN_MODEL_ID:-Qwen/Qwen3.6-35B-A3B-FP8}"

cd "$PROJECT_DIR"

export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export PYTHONNOUSERSITE=1
export TORCHINDUCTOR_CACHE_DIR="$PROJECT_DIR/.cache/torch_cache"
export TRITON_CACHE_DIR="$PROJECT_DIR/.cache/triton_cache"
export XDG_CACHE_HOME="$PROJECT_DIR/.cache"
mkdir -p "$HF_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" \
    "$XDG_CACHE_HOME/vllm/torch_compile_cache"

export PYTHONUNBUFFERED=1

echo "Starting Qwen title-abstract mismatch validation"
srun --ntasks=1 apptainer exec --nv \
    --bind "$PROJECT_DIR:$PROJECT_DIR" \
    --env "QWEN_MODEL_ID=$QWEN_MODEL_ID" \
    --env "HF_HOME=$HF_HOME" \
    --env PYTHONNOUSERSITE=1 \
    --env "TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR" \
    --env "TRITON_CACHE_DIR=$TRITON_CACHE_DIR" \
    --env "XDG_CACHE_HOME=$XDG_CACHE_HOME" \
    "$SIF_IMAGE" python3 \
    scripts-cluster/02_title_abstract_mismatch/02_mismatch_validation_qwen.py \
    --model "$QWEN_MODEL_ID" "$@"
