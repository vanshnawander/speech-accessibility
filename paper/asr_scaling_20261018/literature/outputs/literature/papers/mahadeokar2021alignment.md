# Alignment Restricted Streaming Recurrent Neural Network Transducer

Citation: Mahadeokar, Jay, Shangguan, Yuan, Le, Duc, Keren, Gil, Su, Hang, Le, Thong, Yeh, Ching-Feng, Fuegen, Christian, Seltzer, Michael L. (2021). IEEE SLT.

Primary source: https://arxiv.org/abs/2011.03072

Stable ID: 2011.03072

## Problem and method

Alignment-restricted RNN-T constrains emission positions using audio-text alignments.

## Assumptions, datasets, metrics and limitations

The method uses external alignment information and an RNNT lattice; applying its idea to CTC requires a new implemented objective.

## Evidence used and quantitative scope

Supporting location: Abstract and alignment-restricted loss section. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_metadata_verified. Source type: research_paper. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
