# Parakeet TDT 0.6B v3 model card

Citation: {NVIDIA} (2025). Hugging Face model card.

Primary source: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3

Stable ID: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3

## Problem and method

Parakeet TDT0.6B v3 uses a FastConformer encoder and token-and-duration transducer decoder.

## Assumptions, datasets, metrics and limitations

This is the v3 checkpoint; initialization, tokenizer and evaluated revision must match the experiment. Chunked inference scripts do not establish CPU stable TTFT.

## Evidence used and quantitative scope

Supporting location: Model-card Model Architecture section. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_page_or_local_source_checked. Source type: model_card. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
