# Indra OCR: CPU optical character recognition model and inference implementation

Citation: {Datalab} (2026). Software and model card.

Primary source: https://github.com/datalab-to/indra

Stable ID: https://github.com/datalab-to/indra

## Problem and method

The Indra recognizer is a small CTC convolutional model deployed through ONNX Runtime.

## Assumptions, datasets, metrics and limitations

Symmetric convolution and full-line squeeze/excitation are noncausal along the recognition axis; public checkout lacks a complete recognizer training recipe.

## Evidence used and quantitative scope

Supporting location: Pinned repository README and local rec.onnx graph inspection, docs/guides/INDRA_OCR_ASR_NOTES.md. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_page_or_local_source_checked. Source type: software. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
