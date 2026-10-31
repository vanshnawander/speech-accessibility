# Workshop paper: Adapting ASR for Disordered Speech

- `paper.pdf`: the main paper (seven pages of text) with its references.
- `paper-with-appendix.pdf` (same as `neurips_2026.pdf`): main paper plus appendices A–G.
- `paper-source.zip`: LaTeX sources, tables, figures and the evidence ledger. No audio, transcripts or weights.

## What the paper says (revision of 28 October 2026)

The method section follows the order of the work: data and the three scores; choosing and adapting the pretrained models; pushing Cohere further with full-weight blocked-SOAP training and reward training; the compact models (Tiny refinement, the one-component-at-a-time compression ladder, its second training stage, the streaming CTC models); and CPU export and timing. The results are organized around four findings:

1. **Large models.** LoRA takes Cohere Transcribe from 18.86% to 8.41% official full-Dev WER. Full-weight continuation gains 0.2 points on Dev-1000 but none on full Dev (8.33% at the step-1,000 checkpoint, 8.40% at the "best" step-1,200 checkpoint, beam 4, quick scorer), beam search adds 0.1–0.2 points, and four RL configurations never improved on their supervised start. The submitted Track 1 model is the step-1,000 checkpoint.
2. **Compact autoregressive models.** Moonshine Tiny reaches 16.72% quick / 16.68% official full-Dev WER (SOAP continuation, RL, beam 4); a second RL run matches it and a 3,342-update continuation stays flat. The compression ladder m24 → m2s (23.77M → 2.03M parameters) goes from 23.76% to 88.37% greedy full-Dev WER after one epoch per rung; a further epoch plus RL brings m24 to 19.74% quick / 19.69% official and m15s2 to 28.37% / 28.31%, and second epochs gain m7g and m5g 2.4–3.3 points. RL removes most of the students' runaway transcripts.
3. **Where the errors are.** Recordings over 8 s hold about two thirds of the errors of both models; cerebral palsy and Down syndrome speakers hold 53% of Cohere's; shorter inference chunks make Cohere worse.
4. **CPU streaming.** Official full-Dev scores and latencies of seven packages. The three later ONNX packages (Tiny RL, m24, m15s2) were timed with the challenge's local decoder on one laptop thread: TTFT 415–422 ms from the start of the audio for every model (set by the 0.5 s partial schedule), the first word revised in 96–98 of 100 recordings and stable only after about 2.4 s, TTLT 152–201 ms with beam 4.

Appendices: A data, scoring, reproducibility; B objectives and optimizers; C every Cohere continuation and why RL failed; D the compression ladder, its second stage and the students' error decomposition; E error-analysis tables; F deployment (chunking, the Tiny pilot, the later packages' latency and cost, the latency protocols); G additional models and unsuccessful experiments.

## Evidence pipeline

Generated tables (`tables/updates/*.tex`), the prose macros (`tables/updates/metrics.tex`) and the main figure (`figures/updates_ladder_and_duration.pdf`) and the appendix figure of the Cohere continuations (`figures/updates_cohere_runs.pdf`) are rendered by `evidence/render_updates.py` from `evidence/updates.json`. That ledger is produced by `evidence/collect_updates.py` (run from the repository root with the `fi-bench` Python) from saved prediction files, run event logs, student designs and configurations, the official scorer's outputs, the streaming decoder's timing logs and the package cost measurements, with SHA-256 hashes of 258 source files; it performs no inference. The three Modal-only run records it reads (`m24_e2`, `m15s2_e3`, `tiny_rl_v2c2`) were copied from the training volume into `SAPC/runs/from_modal/`. Hand-written tables carry the official-scorer results of the 20 October revision: `tables/adapted.tex` and the unchanged `baselines`, `streaming_latency`, `training_recipes`, `additional_models` and `cohere_decoding` tables; the earlier rows of the generated package table are those measurements too.

`bash build.sh` renders the ledger, runs pdflatex and BibTeX, asserts that the main text ends on page 7 and the appendix starts on the page after the references, with no overfull boxes or reference warnings, runs `evidence/verify_updates.py` (every generated row against the ledger, aggregate consistency of the analyses, citations, the headline numbers in the PDF) and writes the three deliverables. Requires pdflatex, BibTeX, PyMuPDF and Matplotlib.

Three scores appear in the paper and are always labelled: official (SCTK), quick (same normalization and reference choice, Levenshtein distance; within about 0.1 points) and the uncapped diagnostic decomposition. Dev-1000 is the fixed hashed 1,000-recording subset used for checkpoint selection. Two timing protocols are labelled A (official evaluator image, four cores, onset-aligned TTFT) and B (challenge local decoder, one laptop thread, TTFT from audio start) and are not compared with each other.

The 23 October revision's "later refinement" appendix is kept for reference at `evidence/superseded_updates.tex.txt`.
