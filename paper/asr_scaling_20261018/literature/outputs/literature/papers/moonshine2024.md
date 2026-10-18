# Moonshine: Speech Recognition for Live Transcription and Voice Commands

Citation: Jeffries, Nat, King, Evan, Kudlur, Manjunath, Nicholson, Guy, Wang, James, Warden, Pete (2024). arXiv preprint.

Primary source: https://arxiv.org/abs/2410.15608

Stable ID: 2410.15608

## Problem and method

Original Moonshine is a compact encoder-decoder Transformer using RoPE and variable-duration audio.

## Assumptions, datasets, metrics and limitations

Original Moonshine Tiny is distinct from newer cache-aware Moonshine Streaming releases.

## Evidence used and quantitative scope

Supporting location: Abstract and model architecture section. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_metadata_verified. Source type: research_paper. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
