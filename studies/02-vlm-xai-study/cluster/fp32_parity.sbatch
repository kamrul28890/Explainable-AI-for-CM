#!/bin/bash -l
# The fp32 precision check (2026-11-22): qwen7b-bf16's weights computed in float32
# (tier qwen7b-fp32) on the 96-row parity manifest, against the same rows from
# qwen7b-bf16 in the region-frame tree. Within machine noise if verdict agreement
# is >= 96.9%, the cross-machine figure (chapter s2-1).
#
#   sbatch cluster/fp32_parity.sbatch
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --constraint=A40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --job-name=fp32_parity
#SBATCH --output=/scratch/scholar/mkamrul/xai/logs/fp32_parity-%j.out
set -uo pipefail
RUN_NAME=scholar-a40-rf source /scratch/scholar/mkamrul/xai/repo/studies/02-vlm-xai-study/cluster/env.sh
export XAI_REGION_FRAME=rescaled
echo "commit $(cat "$REPO/COMMIT")  results $XAI_RESULTS_DIR"
nvidia-smi --query-gpu=name --format=csv,noheader
$PY -W ignore scripts/02_baseline_inference.py --model qwen7b-fp32 --resume \
    --manifest "$STUDY/results/parity_manifest.csv" --out-tag fp32-parity || exit 1
$PY scripts/21_env_parity.py --a "$XAI_RESULTS_DIR/baseline_qwen7b-bf16.csv" \
    --b "$XAI_RESULTS_DIR/baseline_qwen7b-fp32_fp32-parity.csv"
