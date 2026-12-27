#!/bin/bash -l
# The shared backend's GPU tests on one tier, including the token-ablation
# identity check: with nothing removed and XAI_ABLATION_POSITIONS=preserved, the
# embeds path must reproduce the clean reply byte for byte (2026-11-22).
#
#   sbatch --export=ALL,MODEL=qwen7b-bf16 cluster/gpu_identity.sbatch
#   sbatch --export=ALL,MODEL=qwen32b-bf16,NGPU=2 --gres=gpu:2 cluster/gpu_identity.sbatch
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --constraint=A40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=gpu_identity
#SBATCH --output=/scratch/scholar/mkamrul/xai/logs/gpu_identity-%x-%j.out
set -uo pipefail
source /scratch/scholar/mkamrul/xai/repo/studies/02-vlm-xai-study/cluster/env.sh
echo "commit $(cat "$REPO/COMMIT")  tier $MODEL  env ${XAI_ENV:-A}"
nvidia-smi --query-gpu=name --format=csv,noheader
XAI_TEST_TIER=$MODEL XAI_RESULTS_DIR= $PY -m pytest tests/test_hf_backend_gpu.py --gpu \
    -p no:cacheprovider -v -rxX -W ignore::UserWarning
