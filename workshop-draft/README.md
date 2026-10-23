# Workshop paper: Adapting ASR for Disordered Speech

- `paper.pdf`: the seven-page main paper, references included.
- `paper-with-appendix.pdf` (same as `neurips_2026.pdf`): main paper plus appendices A–G.
- `paper-source.zip`: LaTeX sources, tables, figures and the evidence ledger. No audio, transcripts or weights.

## What the paper says (revision of 23 October 2026)

The main text is organized around four findings, each with its own results subsection:

1. **Large models.** LoRA takes Cohere Transcribe from 18.86% to 8.41% official full-Dev WER. Full-weight continuation with a blocked SOAP optimizer gains 0.2 points on Dev-1000 but none on full Dev (8.33% at the step-1,000 checkpoint, 8.40% at the "best" step-1,200 checkpoint, beam 4, quick scorer), beam search adds 0.1–0.2 points, and four RL configurations never improved on their supervised start. The submitted Track 1 model is the step-1,000 checkpoint.
2. **Compact autoregressive models.** Moonshine Tiny reaches 16.72% quick full-Dev WER (SOAP continuation, RL, beam 4). The structured compression ladder m24 → m2s (23.77M → 2.03M parameters) goes from 22.06% to 88.47% Dev-1000 WER.
3. **Where the errors are.** Recordings over 8 s hold about two thirds of the errors of both models; cerebral palsy and Down syndrome speakers hold 53% of Cohere's; shorter inference chunks make Cohere worse.
4. **CPU streaming.** Official full-Dev scores and reference-evaluator latencies of the Tiny, 26M, 5.87M and 1.06M packages; millisecond chunk compute does not give a sub-second stable first word.

Appendices: A data, scoring, reproducibility; B objectives and optimizers (CE, KD, blocked SOAP, duration balancing, the RL reward and loss); C every Cohere continuation and why RL failed; D the compression ladder in detail; E error-analysis tables; F deployment (chunking, Tiny ONNX pilot, latency protocol, LoRA decoding comparison); G additional models and unsuccessful experiments.

## Evidence pipeline

Generated tables (`tables/updates/*.tex`), the prose macros (`tables/updates/metrics.tex`) and the main figure (`figures/updates_cohere_and_ladder.pdf`) are rendered from `evidence/updates_20261023.json`. That ledger is produced by `evidence/collect_updates_20261023.py` (run from the repository root with the `fi-bench` Python) from saved prediction files, run event logs, student designs and configurations, with SHA-256 hashes of 115 source files; it performs no inference. Hand-written tables carry the official-scorer results of the 20 October revision: `tables/adapted.tex` (now one merged Cohere row plus an "Initial" column), `tables/cpu_packages.tex` (the former CPU-accuracy and latency tables merged) and the unchanged `baselines`, `streaming_latency`, `training_recipes`, `additional_models` and `cohere_decoding` tables. `scripts/paper/verify_human_revision.py` in the repository checks those original files and the 41 source hashes behind them; it predates the merged tables and reports the row-count change in `adapted.tex` as expected.

`bash build.sh` renders the ledger, runs pdflatex and BibTeX, asserts that the main paper ends on page 7 and the appendix starts on page 8 with no overfull boxes or reference warnings, runs `evidence/verify_updates_20261023.py` (every generated row against the ledger, aggregate consistency of the analyses, citations, the headline numbers in the PDF) and writes the three deliverables. Requires pdflatex, BibTeX, PyMuPDF and Matplotlib.

Three scores appear in the paper and are always labelled: official (SCTK), quick (same normalization and reference choice, Levenshtein distance; within about 0.1 points) and the uncapped diagnostic decomposition. Dev-1000 is the fixed hashed 1,000-recording subset used for checkpoint selection.

The previous revision's "later refinement" appendix is kept for reference at `evidence/superseded_updates_20261023.tex.txt`; its content now lives in Appendices B–F.
