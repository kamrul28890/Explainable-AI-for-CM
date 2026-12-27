#!/bin/bash -l
# Attention-sink probe for one tier (secondary analysis, 2026-11-22). Writes
# attention_sinks_<tier>.json into the run tree; reads only regions_<tier>.csv
# (for the image sizes). Uses the same backend class that produced the tier's
# Stage 5 grids (XAI_BACKEND unset = the frozen class for frozen tiers).
#
#   sbatch --export=ALL,MODEL=qwen3b-bf16 cluster/sink_probe.sbatch
#   sbatch --export=ALL,MODEL=qwen32b-bf16,NGPU=2 --gres=gpu:2 cluster/sink_probe.sbatch
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --constraint=A40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=sink_probe
#SBATCH --output=/scratch/scholar/mkamrul/xai/logs/sink_probe-%x-%j.out
set -uo pipefail
RUN_NAME=${RUN_NAME:-scholar-a40-rf} source /scratch/scholar/mkamrul/xai/repo/studies/02-vlm-xai-study/cluster/env.sh
echo "commit $(cat "$REPO/COMMIT")  tier $MODEL  results $XAI_RESULTS_DIR"
nvidia-smi --query-gpu=name --format=csv,noheader
$PY -W ignore scripts/22_sink_probe.py --model "$MODEL"
