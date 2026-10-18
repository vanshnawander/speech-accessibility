# Delayed-KD: Delayed Knowledge Distillation based CTC for Low-Latency Streaming ASR

Citation: Li, Longhao, Li, Yangze, Xue, Hongfei, Liu, Jie, Fang, Shuai, Wang, Kai, Xie, Lei (2025). Interspeech.

Primary source: https://arxiv.org/abs/2505.22069

Stable ID: 2505.22069

## Problem and method

Delayed-KD aligns offline and streaming CTC posteriors with a temporal alignment buffer.

## Assumptions, datasets, metrics and limitations

Reported Mandarin chunk/emission latency is not SAPC2 stable TTFT, and no replication was run here.

## Evidence used and quantitative scope

Supporting location: Abstract; Temporal Alignment Buffer method. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_metadata_verified. Source type: research_paper. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
