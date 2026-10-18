#!/usr/bin/env bash
set -euo pipefail
PAPER_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$PAPER_ROOT"
pdflatex -interaction=nonstopmode -halt-on-error main.tex > build-pass1.log
bibtex main > build-bibtex.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex > build-pass2.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex > build-pass3.log
printf 'Built %s/main.pdf\n' "$PAPER_ROOT"
