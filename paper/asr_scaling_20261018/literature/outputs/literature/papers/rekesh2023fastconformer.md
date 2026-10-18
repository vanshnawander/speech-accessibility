# Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition

Citation: Rekesh, Dima, Koluguri, Nithin Rao, Kriman, Samuel, Majumdar, Somshubra, Noroozi, Vahid, Huang, He, Hrinchuk, Oleksii, Puvvada, Krishna, Kumar, Ankur, Balam, Jagadeesh, Ginsburg, Boris (2023). IEEE ASRU.

Primary source: https://arxiv.org/abs/2305.05084

Stable ID: 2305.05084

## Problem and method

Fast Conformer redesigns subsampling and attention for efficient speech recognition.

## Assumptions, datasets, metrics and limitations

Reported speedups depend on the evaluated architecture and hardware; do not transfer numerical gains to this CPU package.

## Evidence used and quantitative scope

Supporting location: Abstract; architecture and limited-context-attention sections. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_metadata_verified. Source type: research_paper. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
