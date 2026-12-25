# Notes for Claude Code

## First session on a new machine

If this session loaded no project memory (no `MEMORY.md` index in context), this machine is not set up yet. (On the original Windows machine the venv is `pilot/.venv`, and memory is already present.)

1. Read [docs/HANDOFF.md](docs/HANDOFF.md). It covers where code, private artifacts and data live, where the study stands, and the next steps.
2. Run `bash scripts/bootstrap.sh`. It is safe to rerun. Relay every `[TODO]` it prints to the user; they need a Hugging Face login and the Scholar SSH key, which only they can supply. Never ask for or handle the key, a password or a token in chat.
3. When it finishes cleanly, ask the user to restart Claude Code. The project memory and global `CLAUDE.md` it installed load only at session start.

## Standing rules

- **The GitHub repo is public.** Private material (advisor emails, notes, memory, dataset-derived images) goes to the private HF dataset `kamrul28890/explainable-ai-cm-artifacts`, never to git. The gitignored folders `output/`, `studies/02-vlm-xai-study/report/advisor/`, `claude-memory/` and `claude-config/` mirror it.
- After changing project memory, refresh the copy: `cp ~/.claude/projects/<slug>/memory/*.md claude-memory/ && .venv/bin/hf upload kamrul28890/explainable-ai-cm-artifacts claude-memory claude-memory --repo-type dataset`. Upload other private changes the same way, folder by folder.
- Every GPU job, smoke tests included, runs on RCAC Scholar (`ssh scholar`), never on a laptop. See `studies/02-vlm-xai-study/cluster/README.md`.
- Work on branch `scaleup/phase1`. Commit and push only when the user asks.
- Paths written for the Windows machine (`../../pilot/.venv/Scripts/python`) mean `.venv/bin/python` at the repo root on macOS/Linux.
