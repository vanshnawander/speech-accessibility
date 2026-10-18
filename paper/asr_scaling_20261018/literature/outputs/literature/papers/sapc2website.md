# Speech Accessibility Project Challenge 2: task and evaluation specification

Citation: {SAPC2 Organizers} (2026). Official challenge website and reference scoring software.

Primary source: https://xiuwenz2.github.io/SAPC2-website/

Stable ID: https://xiuwenz2.github.io/SAPC2-website/

## Problem and method

SAPC2 defines CPU streaming evaluation and the onset-based stable first-word latency and finalization protocol.

## Assumptions, datasets, metrics and limitations

The website is mutable; the exact pinned scoring code is authoritative for the local reported benchmark, not a hosted test score.

## Evidence used and quantitative scope

Supporting location: Track 2 description; pinned SAPC2 reference compute_latency.py and track2_reject_check.py at 43a5e5f074ae7793cc8cd96016048711ec94d9dc. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_page_or_local_source_checked. Source type: benchmark_specification. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
