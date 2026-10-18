# Qwen3-ASR Technical Report

Citation: Shi, Xian, Wang, Xiong, Guo, Zhifang, Wang, Yongqi, Zhang, Pei, Zhang, Xinyu, Guo, Zishan, Hao, Hongkun, Xi, Yu, Yang, Baosong, Xu, Jin, Zhou, Jingren, Lin, Junyang (2026). arXiv preprint.

Primary source: https://arxiv.org/abs/2601.21337

Stable ID: 2601.21337

## Problem and method

Qwen3-ASR provides foundation-model-based recognition with offline and streaming inference support.

## Assumptions, datasets, metrics and limitations

The reported average TTFT of the 0.6B model is not evidence of CPU onset-based stable-first-word TTFT below100ms for the 1.7B checkpoint.

## Evidence used and quantitative scope

Supporting location: Abstract and canonical Qwen3-ASR model card. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_metadata_verified. Source type: research_paper. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
