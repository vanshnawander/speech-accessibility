# Moonshine Streaming

Citation: {Hugging Face Transformers Contributors} (2026). Official Transformers model documentation.

Primary source: https://huggingface.co/docs/transformers/en/model_doc/moonshine_streaming

Stable ID: https://huggingface.co/docs/transformers/en/model_doc/moonshine_streaming

## Problem and method

Moonshine Streaming is documented as a separate model family with stateful streaming support.

## Assumptions, datasets, metrics and limitations

Do not attribute this newer streaming implementation or its latency claims to the original 2024 Moonshine Tiny checkpoint.

## Evidence used and quantitative scope

Supporting location: Overview and MoonshineStreamingForConditionalGeneration API. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_page_or_local_source_checked. Source type: software_documentation. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
