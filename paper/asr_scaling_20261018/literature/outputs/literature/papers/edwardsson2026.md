# A 9M-parameter Mandarin pronunciation tutor

Citation: Simon Edwardsson (2026). Personal technical blog, January 31.

Primary source: https://simedw.com/2026/01/31/ear-pronunication-via-ctc/

Stable ID: https://simedw.com/2026/01/31/ear-pronunication-via-ctc/

## Problem and method

The article describes compact Conformer-CTC pronunciation assessment with Pinyin-tone targets and browser inference.

## Assumptions, datasets, metrics and limitations

Informal report, not peer-reviewed; pronunciation token/tone scores do not establish English atypical-speech WER or causal streaming latency.

## Evidence used and quantitative scope

Supporting location: Architecture, Tokenisation, Training and Honey I shrank the model sections. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_page_or_local_source_checked. Source type: technical_blog. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
