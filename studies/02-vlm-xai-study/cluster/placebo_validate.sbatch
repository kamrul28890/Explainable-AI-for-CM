#!/bin/bash -l
# Validation of the placebo-mask control (scripts/26_placebo_mask.py) on one tier:
# placement tests, then 40 rows into the real output file (the chain resumes from them),
# with the stated region re-masked on the same 40 rows to show Stage 4 reproduces.
#
#   sbatch --export=ALL,MODEL=qwen7b-bf16,XAI_REGION_FRAME=rescaled cluster/placebo_validate.sbatch
#SBATCH --account=scholar
#SBATCH --partition=gpu
#SBATCH --constraint=A40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=placebo_val
#SBATCH --output=/scratch/scholar/mkamrul/xai/logs/placebo_val-%x-%j.out
set -uo pipefail
RUN_NAME=${RUN_NAME:-scholar-a40-rf} source /scratch/scholar/mkamrul/xai/repo/studies/02-vlm-xai-study/cluster/env.sh
echo "commit $(cat "$REPO/COMMIT")  tier $MODEL  results $XAI_RESULTS_DIR  env ${XAI_ENV:-A}"
echo "flags backend=${XAI_BACKEND:-} frame=${XAI_REGION_FRAME:-} positions=${XAI_ABLATION_POSITIONS:-}"
nvidia-smi --query-gpu=name --format=csv,noheader
env XAI_RESULTS_DIR= $PY -m pytest tests/test_placebo_mask.py -q -p no:cacheprovider || exit 1
$PY -W ignore scripts/26_placebo_mask.py --model "$MODEL" --resume --limit 40 --rerun-stated 40
