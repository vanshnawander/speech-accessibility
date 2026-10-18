# Guiding CTC Posterior Spike Timings for Improved Posterior Fusion and Knowledge Distillation

Citation: Kurata, Gakuto, Audhkhasi, Kartik (2019). Interspeech.

Primary source: https://arxiv.org/abs/1904.08311

Stable ID: 1904.08311

## Problem and method

CTC posterior spikes can be temporally inconsistent across models, obstructing framewise fusion and distillation.

## Assumptions, datasets, metrics and limitations

Matching vocabulary alone does not establish aligned frame posteriors; cross-model losses need temporal checks.

## Evidence used and quantitative scope

Supporting location: Abstract and guided CTC training method. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_metadata_verified. Source type: research_paper. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
