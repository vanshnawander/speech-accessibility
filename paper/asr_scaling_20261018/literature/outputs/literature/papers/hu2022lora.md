# LoRA: Low-Rank Adaptation of Large Language Models

Citation: Hu, Edward J., Shen, Yelong, Wallis, Phillip, Allen-Zhu, Zeyuan, Li, Yuanzhi, Wang, Shean, Wang, Lu, Chen, Weizhu (2022). ICLR.

Primary source: https://arxiv.org/abs/2106.09685

Stable ID: 2106.09685

## Problem and method

LoRA trains low-rank updates while freezing pretrained weights.

## Assumptions, datasets, metrics and limitations

Parameter-efficient adaptation does not shrink the merged model into a CPU student.

## Evidence used and quantitative scope

Supporting location: Abstract and low-rank adaptation method. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_metadata_verified. Source type: research_paper. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
