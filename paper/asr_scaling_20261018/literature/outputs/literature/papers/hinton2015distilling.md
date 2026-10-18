# Distilling the Knowledge in a Neural Network

Citation: Hinton, Geoffrey, Vinyals, Oriol, Dean, Jeff (2015). arXiv preprint.

Primary source: https://arxiv.org/abs/1503.02531

Stable ID: 1503.02531

## Problem and method

Soft teacher probabilities can supervise a smaller student network.

## Assumptions, datasets, metrics and limitations

General distillation evidence does not establish accuracy gains for this ASR teacher/student mismatch.

## Evidence used and quantitative scope

Supporting location: Abstract and distillation method. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_metadata_verified. Source type: research_paper. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
