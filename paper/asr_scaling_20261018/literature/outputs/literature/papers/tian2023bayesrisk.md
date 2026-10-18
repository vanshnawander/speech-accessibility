# Bayes risk CTC: Controllable CTC alignment in Sequence-to-Sequence tasks

Citation: Tian, Jinchuan, Yan, Brian, Yu, Jianwei, Weng, Chao, Yu, Dong, Watanabe, Shinji (2023). ICLR.

Primary source: https://arxiv.org/abs/2210.07499

Stable ID: 2210.07499

## Problem and method

Bayes-risk CTC introduces preferences over CTC alignments, including early emissions.

## Assumptions, datasets, metrics and limitations

Jinchuan Tian is the first author; this is separate from Peak-First and CARL distillation.

## Evidence used and quantitative scope

Supporting location: Abstract and Bayes-risk criterion. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_metadata_verified. Source type: research_paper. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
