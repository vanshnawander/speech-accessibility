# Accessible ASR: NeurIPS-style research draft

The manuscript is `main.tex`; `bash build.sh` produces `main.pdf`. It uses the
unchanged `neurips_2026.sty` copied from the requested autonomous-agent paper
template at `/home/vanshnawander/Documents/autonomus-agent/paper_template/`.
The original template and checklist are preserved in `template_source/`.
The style is used in preprint mode, with anonymous placeholder authors.

This is an empirical systems draft covering completed experiments, failed
branches, and explicitly identified future work. It is not a submission,
accepted paper, controlled parameter-scaling law, or report of hidden test
scores. Authorship, data permissions, venue page limits, and a completed venue
checklist require human review before submission.

## Evidence and reproducibility

- `evidence/experiment_ledger.json`: source JSON keys, metric scopes, parameter
  counts, and source SHA-256 checksums; includes baseline and negative results.
- `evidence/claim_ledger.json`: supported, unsupported, and contradicted claims.
- `evidence/EXPERIMENT_TABLE.md` and `experiment_table.csv`: readable audit.
- `evidence/5m_latency_analysis.md` and `.json`: exact trace-based latency audit.
- `evidence/analyze_5m_latency.py`: regenerates the latency figure from saved
  reference-code traces and verifies the metrics.
- `figures/`: standalone scientific figures in PDF/PNG.
- `literature/`: verified bibliography, source/claim matrix, discovery ledger,
  and the actual autonomous-framework launch/failure/review provenance.
- `reviews/`: independent manuscript criticism, fixes, and review status.

Full-Dev results use 47,929 recordings. Compact CPU accuracy uses a disjoint
Dev1000 after Dev500 selection. Official streaming latency uses Dev123. These
are separate populations within Dev and should not be combined as a controlled
scaling curve. GPU precision, CPU precision, model lifetimes, data eligibility,
pretraining and decoding policies differ; the manuscript retains those limits.
Sensitive audio and model weights are not bundled into this paper workspace.

## Training and storage status

At the operator's request, all Modal GPU training was stopped. The last
committed 5M full recovery is step **106,000**, epoch **59**, preserved locally
with optimizer, schedule, RNG and data-cursor state. See
`artifacts/compact_ctc/long_resume/stopped_5m.json` relative to the
repository root for the stop record. The reported CPU package remains pinned
to the earlier request-time latest checkpoint, step **97,500**, epoch **54**.
No GPU jobs were launched for paper preparation or literature work.

The external 500 GB drive was disconnected and developed an NTFS metadata
error. On October 19 it was recovered read-only; its ledger records 84 completed
archives (43.75 GB). Downloads are paused at the operator's request while cloud
storage is reduced. A background read-only SHA audit checks the recovered
archives; this does not verify all extracted files. The damaged `status.json`
must not be treated as current progress. Local training has not started and
must wait for a repaired filesystem and a complete, verified dataset.

Final selections and complete latest recoveries are hash-verified in the private
[curated HF repository](https://huggingface.co/vanshnawander/sapc2-asr-best-checkpoints-20261019).
All Cohere versions remain in the separate
[Cohere archive](https://huggingface.co/vanshnawander/cohere-transcribe-sapc2-lora-20261014).
Standalone cloud logs and the exact inputs for the pending local download are
retained. Obsolete model binaries and redundant archive-staging copies were
removed only after the final-model backups were verified. The export-start
snapshots, final best-WER selection (5M step 102,000; quick Dev500 only), and
later full recovery are distinct and retain their hashes during local resume.

## Scientific claims still needing new experiments

No 1M/2M/5M model achieved both WER and CER below 20%. No model in this study
achieved stable first-word TTFT below 100 ms. CTC peak advancement, word-level
alignment analysis, and a stride-four student are prospective experiments.
Ordinary TTFT, stable first-word TTFT, word-end emission delay, chunk compute,
and model startup are different quantities. A smaller or quantized graph does
not by itself demonstrate earlier accurate stable words.
