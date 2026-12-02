#!/usr/bin/env bash
# Rebuild the book: regenerate data appendices from result files, compile 3 passes, copy the PDF.
set -e
cd "$(dirname "$0")"
python3 make_appendix.py
cd build && cp ../main.tex full.tex
sed -i 's#\\input{preamble.tex}#\\input{../preamble.tex}#; s#\\input{chapters/#\\input{../chapters/#; s#\\input{appendix/#\\input{../appendix/#' full.tex
for i in 1 2 3; do pdflatex -interaction=nonstopmode full.tex > full.out 2>&1 || true; done
grep -A5 "^!" full.out | head -20 || true
cp full.pdf ../SAPC_Streaming_ASR_Book.pdf && grep -o "Output written.*" full.out
