# Running Study 2 on RCAC Scholar

From 2026-11-09 the model-inference stages run on Purdue's Scholar cluster
(A40, 48 GB) instead of the local RTX 3070 (8 GB). This folder holds the job
scripts. Everything here assumes the layout below and user `mkamrul`.

```
/scratch/scholar/mkamrul/xai/
    repo/     git archive of a commit, plus COMMIT naming it
    env/      conda env: Python 3.10.11, packages pinned to the local machine
    logs/     one log per job
```

## Run the battery

```bash
ssh scholar
cd /scratch/scholar/mkamrul/xai/repo/studies/02-vlm-xai-study
sbatch --job-name=base cluster/chain.sbatch base
```

That single command runs everything that exists, unattended:

| chain | steps | runs after |
|---|---|---|
| `base` | all tests incl. GPU · Stage 0 · Stage 1 (must reproduce sha `af91ed28…`) · Stage 2 · Stages 3, 7 | — |
| `s4` `s5` `s6` `s8` | Stage 4 · Stage 5 · Stage 6 · Stage 8, one A40 each, in parallel | `base` |
| `final` | Stages 9 (both bases), 10 · Stage 11 report (text and LaTeX) | all of `s4` `s5` `s6` `s8` |
| `comp` | Stage 1 `--complement` (sha-verified) · Stage 2 on the 7,457 unsampled compliant images | — |
| `s2` | tests · Stage 1 sha check · Stage 2 · Stages 3, 7 · report; for a tier that failed Stage 0 | — |

A chain that finishes after `final` (a late `s8` or `comp`) rebuilds the report.

### Another model tier

```bash
sbatch --export=ALL,MODEL=qwen7b-bf16 --job-name=base_qwen7b-bf16 cluster/chain.sbatch base
```

Same chains, same tree (`results/scholar-a40/`), so tiers compare without
machine noise; every output is model-suffixed. A non-primary tier gets its own
state dir (`.chain-state_<tier>`) and Stage 0 file, and does not rebuild Stage 1:
it verifies the manifest already in the tree is the frozen one. `qwen7b-bf16` is
the same checkpoint as `qwen7b-4bit` (`models/qwen7b-4bit` holds full-precision
weights; nf4 is applied at load time), loaded unquantised -- ~16 GB, A40 only.

### The region-frame rerun (2026-11-12)

Qwen2.5-VL states boxes in its resized input frame (`src/xai_vlm/frames.py`).
The corrected tree `results/scholar-a40-rf/` was built locally by
`scripts/17_region_frame_fix.py` (Stages 2, 3, 6, 7, 8 and 10 need no GPU) and
uploaded byte-exact. Only the stages whose masks or attention mass used the
misplaced regions run again, with the backend mapping regions itself:

```bash
sbatch cluster/rf_validate.sbatch       # backend mapping == offline mapping, 40 rows
for m in qwen7b-4bit qwen7b-bf16; do for c in s4 s5; do
  sbatch --export=ALL,RUN_NAME=scholar-a40-rf,XAI_REGION_FRAME=rescaled,MODEL=$m,S5_EXTRA=--save-grids \
         --job-name=$c cluster/chain.sbatch $c
done; done
```

`s6.done` and `s8.done` are pre-marked in each state dir (their regions were
mapped offline), so `final` (Stages 9, 10, 11) follows s4 and s5 on its own.

Output goes to `results/scholar-a40/` via `XAI_RESULTS_DIR` -- **never** into
`results/`, which holds the frozen local run. Progress markers live in
`results/scholar-a40/.chain-state/`; `COMPLETE` appears there at the end, and
`FAILED` (with the job id) if any step fails for a reason other than time.

## Why a chain

Scholar caps every job at **4 hours**. Each link queues its successor before it
starts work, runs its steps, and gives each stage a SIGINT at 3 h 35 min, so it
stops between rows and closes its CSV rather than being killed mid-write.
The successor resumes: finished steps are skipped by marker, and an unfinished
stage resumes row by row with `--resume`. A link that fails for any other reason
cancels its successor -- there is no retry loop -- and no chain may exceed 12
links.

## Things that bite on Scholar

- **`#!/bin/bash -l`** on every job script, or `module` does not exist.
- **Ask for `--constraint=A40`** (or A30). The V100s have no bf16 hardware, and
  this study requires bf16 -- fp16 makes the model emit empty replies.
- **The dataset is gated** on Hugging Face and the cluster has no token. It was
  uploaded from the local machine and verified by sha256.
- **Replies are not reproducible across GPUs.** The parity run below is why the
  device is in every stage fingerprint and why Scholar has its own results tree.

## Parity with the local machine (2026-11-09)

`parity/` reruns Stage 2 on 96 stratified rows of the frozen manifest and
compares row by row. Same weights, code, data and pinned libraries:

```
verdict identical      93/96 (96.9%)
reply identical        41/96 (42.7%)
region identical       60/96 (62.5%)   differing: median IoU 0.83
sensitivity  81.2% vs 84.4% frozen     specificity 39.1% vs 39.1%
median latency  2.43 s vs 10.82 s frozen
```

Greedy decoding reproduces exactly on one machine (a GPU test checks this) and
not across machines.

## Placebo-mask control (2026-12-21)

`scripts/26_placebo_mask.py` blacks out a same-size block at a free position
(no overlap with the stated box or any annotated violation) on the rows Stage 4
masked. Each tier needs the same environment flags it was run with:

| tier | flags |
|---|---|
| qwen7b-bf16, qwen7b-4bit | `XAI_REGION_FRAME=rescaled` |
| qwen32b-bf16 (`NGPU=2`, `--gres=gpu:2`), qwen3b-bf16 | `XAI_BACKEND=hf,XAI_REGION_FRAME=rescaled` |
| glm41v-9b (also `MAX_LINKS=20`), gemma4-12b, minicpmv45-8b, qwen35-9b | `XAI_ENV=/scratch/scholar/mkamrul/xai/envB,XAI_REGION_FRAME=rescaled,XAI_ABLATION_POSITIONS=preserved` |
| qwen3vl-8b, internvl35-8b | `XAI_ENV=/scratch/scholar/mkamrul/xai/envB,XAI_ABLATION_POSITIONS=preserved` |
| llavaov-7b | none |

```
# 40-row validation (pytest + stated-region rerun check), then the full run
sbatch --export=ALL,MODEL=<tier>,<flags> cluster/placebo_validate.sbatch
sbatch --export=ALL,MODEL=<tier>,<flags> --gres=gpu:1 --job-name=pm_<tier> cluster/chain.sbatch pm
```

Validated on qwen7b-bf16 (job 507067): the stated-region rerun reproduced
Stage 4 on 32/32 rows; placebo flips 2/32 vs 17/32 for the stated box; 8/40
rows had no legal placement.
