# Stateful Conformer with Cache-based Inference for Streaming Automatic Speech Recognition

Citation: Noroozi, Vahid, Majumdar, Somshubra, Kumar, Ankur, Balam, Jagadeesh, Ginsburg, Boris (2024). IEEE ICASSP.

Primary source: https://arxiv.org/abs/2312.17279

Stable ID: 2312.17279

## Problem and method

Explicit context restrictions and activation caches enable stateful streaming with CTC or RNNT heads.

## Assumptions, datasets, metrics and limitations

A bounded cache alone does not guarantee early, correct word emission.

## Evidence used and quantitative scope

Supporting location: Abstract; cache-aware architecture description. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_metadata_verified. Source type: research_paper. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
