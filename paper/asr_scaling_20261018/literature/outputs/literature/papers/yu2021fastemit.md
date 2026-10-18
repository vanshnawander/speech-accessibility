# FastEmit: Low-latency Streaming ASR with Sequence-level Emission Regularization

Citation: Yu, Jiahui, Chiu, Chung-Cheng, Li, Bo, Chang, Shuo-yiin, Sainath, Tara N., He, Yanzhang, Narayanan, Arun, Han, Wei, Gulati, Anmol, Wu, Yonghui, Pang, Ruoming (2021). IEEE ICASSP.

Primary source: https://arxiv.org/abs/2010.11148

Stable ID: 2010.11148

## Problem and method

FastEmit regularizes sequence-transducer emissions without external alignments.

## Assumptions, datasets, metrics and limitations

This is transducer/RNN-T work, not an implemented CTC loss or a guarantee for SAPC2 stable TTFT.

## Evidence used and quantitative scope

Supporting location: Abstract and method section. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_metadata_verified. Source type: research_paper. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
