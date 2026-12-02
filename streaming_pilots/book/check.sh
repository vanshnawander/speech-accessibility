#!/usr/bin/env bash
# Compile ONE chapter on its own to check it builds:  ./check.sh chapters/ch03_infrastructure.tex
# Prints only errors / overfull warnings summary. Output PDF: build/check_<name>.pdf
set -u
cd "$(dirname "$0")"
f="$1"; name=$(basename "$f" .tex)
cat > build/check_$name.tex <<TEX
\documentclass[11pt,openany]{book}
\input{../preamble.tex}
\begin{document}
\input{../$f}
\end{document}
TEX
cd build
for i in 1 2; do pdflatex -interaction=nonstopmode -halt-on-error check_$name.tex > check_$name.out 2>&1; done
if grep -q "^!" check_$name.out; then echo "BUILD FAILED"; grep -A6 "^!" check_$name.out | head -40; exit 1; fi
pages=$(grep -o "Output written on .* (\([0-9]*\) page" check_$name.out | grep -o "([0-9]* page" | tr -dc 0-9)
echo "OK: $pages pages"; grep -c "Overfull \\\\hbox" check_$name.out | sed 's/^/overfull hboxes: /'
grep "LaTeX Warning: Reference\|Undefined control" check_$name.out | sort -u | head -10
