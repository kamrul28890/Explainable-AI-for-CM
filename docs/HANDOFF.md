# Handoff: resume on another machine

Status as of 2026-12-25. Read this first after cloning.

## Where everything lives

| what | where | how to get it |
|---|---|---|
| code, configs, tests, results CSVs, reports, engineering log | this GitHub repo, branch **`scaleup/phase1`** | `git clone -b scaleup/phase1 …` |
| deck builder + per-model numbers (`metrics.json`) | `.superpowers/deck/` in this repo | comes with the clone |
| audit images, meeting briefing, advisor notes, Claude Code memory | private HF dataset `kamrul28890/explainable-ai-cm-artifacts` | `hf download` (below) |
| ConstructionSite dataset (~4.5 GB) | public HF dataset `LouisChen15/ConstructionSite` | `python scripts/download_data.py --what dataset` |
| model weights | Hugging Face hub; working copies on Scholar `/scratch/scholar/mkamrul/xai/repo/models/` | `scripts/download_data.py --what models`, only needed on a GPU machine |
| GPU runs in progress | RCAC Scholar, `studies/02-vlm-xai-study/cluster/` | see "Scholar" below |

## Set up a Mac (about 15 minutes)

```bash
git clone -b scaleup/phase1 https://github.com/kamrul28890/Explainable-AI-for-CM.git
cd Explainable-AI-for-CM
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements/base.txt -r requirements/mac.txt
pip install -e studies/01-florence2-pilot -e studies/02-vlm-xai-study

hf auth login                       # a read token from huggingface.co/settings/tokens
hf download kamrul28890/explainable-ai-cm-artifacts --repo-type dataset --local-dir .
```

The download puts `output/`, `studies/02-vlm-xai-study/report/advisor/` and `claude-memory/` in place. All three are gitignored.

**Claude Code memory.** Start `claude` once in the repo, so it creates its project folder. Then copy:

```bash
cp claude-memory/*.md ~/.claude/projects/$(pwd | sed 's#[/ ]#-#g')/memory/
```

If the folder name differs, look in `~/.claude/projects/`.

**Check it works** (CPU only, no dataset needed):

```bash
cd studies/02-vlm-xai-study && python -m pytest tests -q
XAI_RESULTS_DIR="$(pwd)/results/scholar-a40-rf" python scripts/25_cross_model.py
```

On Windows the same scripts run as `../../pilot/.venv/Scripts/python`. On the Mac, use the `.venv` at the repo root.

**LaTeX report** (`studies/02-vlm-xai-study/report/paper/`): needs MacTeX (`brew install --cask mactex-no-gui`).

## Scholar (all GPU work)

Every GPU job, including smoke tests, runs on RCAC Scholar (A40). None runs on a laptop. The workflow, sbatch files and per-model environment flags are in [studies/02-vlm-xai-study/cluster/README.md](../studies/02-vlm-xai-study/cluster/README.md).

To reach Scholar from a new machine, copy the private key `~/.ssh/rcac_scholar` yourself, by USB or a password manager. **Never put it in git or on Hugging Face.** Then add this to `~/.ssh/config`:

```
Host scholar
  HostName scholar.rcac.purdue.edu
  User mkamrul
  IdentityFile ~/.ssh/rcac_scholar
```

Code is deployed to Scholar with `tar … | ssh scholar 'cd …/studies/02-vlm-xai-study && tar xf -'`, then CRLFs are stripped from `.sh`/`.sbatch`. Results are copied back with sha256 checks.

## Where the study stands

- **Done:** 14 open VLMs in 16-bit, all stages each model's design allows, including Stage 8 robustness. Cross-model tables are in `results/scholar-a40-rf/cross_model_tables.txt`.
- **Report:** draft v0.2 is at `studies/02-vlm-xai-study/report/study2_report.md`. The LaTeX build is in `report/paper/` and the engineering log in `report/log/`. Prof. Abdallah's 2026-12-21 review decisions are applied; the notes are in `report/advisor/` (private HF).
- **In progress: placebo-mask control** (advisor item 5), `scripts/26_placebo_mask.py`.
  - Validated on Qwen2.5-VL-7B, job 507067. Re-masking the stated box reproduced the Stage 4 verdict on 32/32 rows.
  - Placebo flips: 2/32 (6%), against 17/32 for the stated box.
  - 8 of 40 rows had no legal placement (all large boxes). Report this coverage as a caveat.
  - That CSV is on Scholar only, at `results/scholar-a40-rf/placebo_mask_qwen7b-bf16.csv`.

## Next steps, in order

1. Validate one envB model (qwen3vl-8b) with `cluster/placebo_validate.sbatch`.
2. Run `chain.sbatch pm` for the 11 box-producing tiers, one model at a time (about 35 GPU-hours). The per-model flags are in the placebo section of `cluster/README.md`.
3. Copy results back with sha256 checks, then run `25_cross_model.py` (its §14 is the placebo section).
4. Update report §4.5 and §5.5 with the result plus the placement-coverage caveat. Write engineering-log chapter s2_14.
5. Human items: label the 100 similarity pairs (0.60 threshold check); find a second audit rater.
6. Later: the manuscript (a method paper, per the advisor). Update the deck and log to the renamed metrics: "attention–region agreement" (was sparsity) and "explanation coverage" (was completeness).

## Working rules carried over

- Work one step at a time. Validate each step with unit tests and a real Scholar run, and record numbers before and after.
- New behaviour goes behind a flag. Frozen results are never overwritten; superseded files move to `results/…/superseded/`.
- Scholar QOS allows 2 GPUs per user, shared with other projects' jobs.
