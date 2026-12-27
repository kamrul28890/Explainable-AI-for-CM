#!/usr/bin/env bash
# Recreate the full working setup on a fresh macOS/Linux machine. Safe to rerun:
# it never overwrites files that already exist on this machine (it may append one
# missing section to ~/.claude/CLAUDE.md).
#   bash scripts/bootstrap.sh                 # code env + private artifacts + Claude config
#   bash scripts/bootstrap.sh --with-dataset  # also the 4.5 GB ConstructionSite dataset
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd -P)"
HF_REPO="kamrul28890/explainable-ai-cm-artifacts"
ok()   { printf '  [ok]   %s\n' "$*"; }
todo() { printf '  [TODO] %s\n' "$*"; TODOS+=("$*"); }
TODOS=()

echo "1/6 Python environment"
PY="${PYTHON:-$(command -v python3.10 || true)}"
[ -n "$PY" ] || { echo "python3.10 not found: brew install python@3.10, then rerun"; exit 1; }
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
REQS=(-r requirements/base.txt)
[ "$(uname)" = Darwin ] && REQS+=(-r requirements/mac.txt)
.venv/bin/pip install -q "${REQS[@]}" -e studies/01-florence2-pilot -e studies/02-vlm-xai-study
ok ".venv ready ($(.venv/bin/python --version))"

echo "2/6 Private artifacts from Hugging Face ($HF_REPO)"
HF=.venv/bin/hf
if [ -n "${HF_TOKEN:-}" ] || $HF auth whoami 2>/dev/null | grep -q user; then
  # via a side folder: the HF repo's own README.md must not land on this repo's
  $HF download "$HF_REPO" --repo-type dataset --local-dir .hf-artifacts --quiet \
    --include "output/*" "studies/02-vlm-xai-study/report/advisor/*" "claude-memory/*" "claude-config/*" >/dev/null
  mkdir -p studies/02-vlm-xai-study/report
  for d in output claude-memory claude-config; do cp -Rn ".hf-artifacts/$d" . 2>/dev/null || true; done
  cp -Rn .hf-artifacts/studies/02-vlm-xai-study/report/advisor studies/02-vlm-xai-study/report/ 2>/dev/null || true
  ok "output/, report/advisor/, claude-memory/, claude-config/ in place"
else
  todo "run '.venv/bin/hf auth login' (read token from huggingface.co/settings/tokens), then rerun this script"
fi

echo "3/6 Claude Code config and project memory"
if [ -d claude-config ]; then
  mkdir -p ~/.claude/skills
  cp -n claude-config/CLAUDE.md ~/.claude/CLAUDE.md 2>/dev/null || true
  # an existing CLAUDE.md is kept as is; only the reports section is appended if missing
  # read it from the fresh download, as step 2 keeps an older local claude-config/
  src=.hf-artifacts/claude-config/CLAUDE.md; [ -f "$src" ] || src=claude-config/CLAUDE.md
  grep -q '^# Reports and papers' ~/.claude/CLAUDE.md || { echo; sed -n '/^# Reports and papers/,$p' "$src" | tr -d '\r'; } >> ~/.claude/CLAUDE.md
  cp -Rn claude-config/skills/. ~/.claude/skills/ 2>/dev/null || true
  # merge: keys already set on this machine win
  .venv/bin/python - <<'EOF'
import json, os, pathlib
p = pathlib.Path(os.environ["HOME"]) / ".claude/settings.json"  # same ~ as the shell
mine = json.loads(p.read_text()) if p.exists() else {}
ours = json.loads(pathlib.Path("claude-config/settings.json").read_text())
# allowlist: never take hooks, permissions or env from the downloaded copy
ours = {k: v for k, v in ours.items() if k in {"model", "effortLevel", "modelSettings", "theme", "autoUpdatesChannel", "enabledPlugins"}}
ours["enabledPlugins"] = {k: v for k, v in ours.get("enabledPlugins", {}).items() if k.endswith("@claude-plugins-official")}
plugins = {**ours.pop("enabledPlugins", {}), **mine.get("enabledPlugins", {})}
merged = {**ours, **mine, "enabledPlugins": plugins}
p.write_text(json.dumps(merged, indent=2))
EOF
  ok "~/.claude: CLAUDE.md, skills, settings (plugins listed in enabledPlugins)"
fi
if [ -d claude-memory ]; then
  # Claude Code names a project's folder after its path, every non-alphanumeric -> '-'
  MEM="$HOME/.claude/projects/$(printf '%s' "$ROOT" | sed 's#[^A-Za-z0-9]#-#g')/memory"
  mkdir -p "$MEM"
  cp -n claude-memory/*.md "$MEM"/ 2>/dev/null || true
  ok "memory -> $MEM"
fi

echo "4/6 RCAC Scholar SSH"
if [ -f ~/.ssh/rcac_scholar ]; then
  chmod 600 ~/.ssh/rcac_scholar
  grep -q '^Host scholar$' ~/.ssh/config 2>/dev/null || printf '\nHost scholar\n  HostName scholar.rcac.purdue.edu\n  User mkamrul\n  IdentityFile ~/.ssh/rcac_scholar\n' >> ~/.ssh/config
  if ssh -o BatchMode=yes -o ConnectTimeout=15 scholar true 2>/dev/null; then ok "ssh scholar works"
  else todo "'ssh scholar' failed: check the key, VPN or Purdue network"; fi
else
  todo "copy the private key to ~/.ssh/rcac_scholar (USB or password manager, never git/HF), then rerun"
fi

echo "5/6 Dataset"
if [ "${1:-}" = "--with-dataset" ]; then
  .venv/bin/python scripts/download_data.py --what dataset && ok "dataset downloaded"
else
  ok "skipped (not needed for analysis or writing; rerun with --with-dataset for images)"
fi

echo "6/6 Smoke test (CPU)"
(cd studies/02-vlm-xai-study && ../../.venv/bin/python -m pytest tests -p no:cacheprovider | tail -1) \
  || todo "study 2 tests failed: cd studies/02-vlm-xai-study && ../../.venv/bin/python -m pytest tests"

echo
if [ ${#TODOS[@]} -eq 0 ]; then echo "All set. Restart Claude Code so it loads the memory and CLAUDE.md."
else echo "Left for you:"; printf '  - %s\n' "${TODOS[@]}"; fi
