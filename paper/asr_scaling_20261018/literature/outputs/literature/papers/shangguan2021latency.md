# Dissecting User-Perceived Latency of On-Device E2E Speech Recognition

Citation: Yuan Shangguan, Rohit Prabhavalkar, Hang Su, Jay Mahadeokar, Yangyang Shi, Jiatong Zhou, Chunyang Wu, Duc Le, Ozlem Kalinli, Christian Fuegen, Michael L. Seltzer (2021). Interspeech.

Primary source: https://www.isca-archive.org/interspeech_2021/shangguan21_interspeech.html

Stable ID: 10.21437/Interspeech.2021-1887

## Problem and method

Parameter count and compute proxies can be weak predictors of user-perceived latency; emission and endpointing matter.

## Assumptions, datasets, metrics and limitations

Their user-perceived latency metric is not numerically interchangeable with SAPC2 onset-to-first-word stability.

## Evidence used and quantitative scope

Supporting location: Publisher abstract; latency decomposition and experiments. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_page_or_local_source_checked. Source type: research_paper. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
