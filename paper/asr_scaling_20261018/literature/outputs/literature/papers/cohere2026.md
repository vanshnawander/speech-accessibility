# Cohere Transcribe: cohere-transcribe-03-2026 model card

Citation: {Cohere Labs} (2026). Hugging Face model card.

Primary source: https://huggingface.co/CohereLabs/cohere-transcribe-03-2026

Stable ID: 10.57967/hf/8653

## Problem and method

Cohere Transcribe is a 2B Conformer encoder and Transformer decoder trained with supervised token cross-entropy.

## Assumptions, datasets, metrics and limitations

Primary implementation documentation, not a peer-reviewed architecture paper; autoregressive text-position logits are not CTC frame logits.

## Evidence used and quantitative scope

Supporting location: Model-card architecture, training-objective and limitations table. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_page_or_local_source_checked. Source type: model_card. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
