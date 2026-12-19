#!/usr/bin/env bash
# Typeset ../study2_report.md as study2_report.pdf (pandoc + Lua filter + LuaLaTeX).
# Figures first: ../../../../pilot/.venv/Scripts/python make_figures.py
set -euo pipefail
cd "$(dirname "$0")"
pandoc ../study2_report.md -f markdown+lists_without_preceding_blankline -t latex -s -N \
  --lua-filter report.lua -H preamble.tex --syntax-highlighting=none \
  -V documentclass=article -V papersize=a4 -V fontsize=10pt \
  -V geometry="margin=1.9cm,top=1.8cm,bottom=1.9cm,headsep=4mm,footskip=7mm" \
  -V mainfont="Libertinus Serif" -V sansfont="Libertinus Sans" -V monofont="Libertinus Mono" \
  -V mathfont="Libertinus Math" -V indent=true \
  -V colorlinks=true -V linkcolor=accent -V urlcolor=accent \
  -o study2_report.tex
latexmk -lualatex -interaction=nonstopmode -halt-on-error study2_report.tex >/dev/null
grep -E "Missing character|Overfull|undefined" study2_report.log | sort | uniq -c | head -40 || true
