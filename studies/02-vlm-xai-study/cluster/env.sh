# Environment for every Scholar job. Sourced, not executed.
X=/scratch/scholar/mkamrul/xai
REPO=$X/repo
STUDY=$REPO/studies/02-vlm-xai-study

# The whole run lives in its own tree. Replies are not reproducible across GPUs
# (runner.backend_device), so Scholar output must never share files with the
# frozen local results in results/.
RUN_NAME=${RUN_NAME:-scholar-a40}
export XAI_RESULTS_DIR=$STUDY/results/$RUN_NAME

# Which model tier the battery runs. One machine's tree holds every tier (files
# are model-suffixed), so tiers compare without machine noise. The primary tier
# keeps the original state dir and Stage 0 file names; any other tier gets its
# own, or its markers would read as "already done".
#   sbatch --export=ALL,MODEL=qwen7b-bf16 --job-name=base cluster/chain.sbatch base
export MODEL=${MODEL:-qwen7b-4bit}
if [[ $MODEL == qwen7b-4bit ]]; then SUFFIX=""; else SUFFIX="_$MODEL"; fi
STATE=$XAI_RESULTS_DIR/.chain-state$SUFFIX
# GPUs per job. A model too large for one A40 (qwen32b-bf16) runs with NGPU=2;
# device_map="auto" splits it. Scholar's QOS caps a user at 2 GPUs in total, so
# an NGPU=2 job runs alone.
export NGPU=${NGPU:-1}

# Stop each link ~25 min before the 4 h wall so the stage exits via SIGINT
# between rows, never by SIGKILL mid-write. 12 links cap any runaway chain.
BUDGET_S=$(( 3*3600 + 35*60 ))
MAX_LINKS=${MAX_LINKS:-12}     # GLM-4.1V (~17 s a call) needs more 4 h links for Stage 8

# The frozen Stage 1 manifest. A Stage 1 rerun on Scholar must reproduce it.
FROZEN_MANIFEST_SHA=af91ed280cd22bfc6cdb27cc6645f448d137bb29b4ec77fc504cddfa3ac166c9
# Every compliant image the sample left out (Stage 1 --complement, seed 42),
# built locally first on 2026-11-10: 7,457 rows, one per image.
COMPLEMENT_SHA=cccec48c0643fe9dd07cba20c0c3be10f71fa0b68fc0a64352d3b8a758ffebc2

module load conda/2025.09
source "$(conda info --base)/etc/profile.d/conda.sh"
# XAI_ENV selects the Python environment: A ($X/env, transformers 4.49, every
# frozen result) by default, or B ($X/envB, cluster/setup_envB.sh) for models
# that need a current transformers (roster D5).
conda activate "${XAI_ENV:-$X/env}"
export HF_HOME=$X/.hf-home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
PY=python
mkdir -p "$XAI_RESULTS_DIR"
cd "$STUDY"
