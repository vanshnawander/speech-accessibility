# Sequence-Level Knowledge Distillation

Citation: Kim, Yoon, Rush, Alexander M. (2016). EMNLP.

Primary source: https://arxiv.org/abs/1606.07947

Stable ID: 1606.07947

## Problem and method

Sequence-level distillation trains on complete teacher-generated outputs.

## Assumptions, datasets, metrics and limitations

Original experiments are machine translation; teacher transcripts used here are sequence targets, not framewise Cohere logits.

## Evidence used and quantitative scope

Supporting location: Abstract and sequence-level distillation section. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_metadata_verified. Source type: research_paper. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
