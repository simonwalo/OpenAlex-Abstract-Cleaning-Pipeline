#!/bin/bash -l
#SBATCH -t 00:20:00
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -J title-abstract-distance
#SBATCH --output=logs/job_%j.out
#SBATCH --error=logs/job_%j.err

set -euo pipefail

module purge

: "${SIF_IMAGE:?Set SIF_IMAGE to the path of an Apptainer image with vLLM}"
PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"
EMBEDDING_MODEL_ID="${EMBEDDING_MODEL_ID:-Qwen/Qwen3-Embedding-4B}"

cd "$PROJECT_DIR"

export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export PYTHONNOUSERSITE=1
export TORCHINDUCTOR_CACHE_DIR="$PROJECT_DIR/.cache/torch_cache"
export TRITON_CACHE_DIR="$PROJECT_DIR/.cache/triton_cache"
export XDG_CACHE_HOME="$PROJECT_DIR/.cache"
mkdir -p "$HF_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" \
    "$XDG_CACHE_HOME/vllm/torch_compile_cache"

export PYTHONUNBUFFERED=1

echo "Starting title-abstract distance calculation"
srun --ntasks=1 apptainer exec --nv \
    --bind "$PROJECT_DIR:$PROJECT_DIR" \
    --env "EMBEDDING_MODEL_ID=$EMBEDDING_MODEL_ID" \
    --env "HF_HOME=$HF_HOME" \
    --env PYTHONNOUSERSITE=1 \
    --env "TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR" \
    --env "TRITON_CACHE_DIR=$TRITON_CACHE_DIR" \
    --env "XDG_CACHE_HOME=$XDG_CACHE_HOME" \
    "$SIF_IMAGE" python3 \
    scripts-cluster/02_title_abstract_mismatch/01_measure_20k_distances.py \
    --model "$EMBEDDING_MODEL_ID" "$@"
