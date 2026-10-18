# Moondream Parakeet Ultra model card

Citation: {Moondream} (2026). Hugging Face model card.

Primary source: https://huggingface.co/moondream/parakeet-ultra

Stable ID: https://huggingface.co/moondream/parakeet-ultra

## Problem and method

Parakeet Ultra is a post-trained derivative of NVIDIA Parakeet TDT0.6B v3, retaining its tokenizer and adding a small VAD head.

## Assumptions, datasets, metrics and limitations

Ultra is a distinct checkpoint from NVIDIA v3. Its published Photon/GPU benchmark and VAD segmentation are not necessarily the runtime or segmentation used by our project.

## Evidence used and quantitative scope

Supporting location: Model-card introduction and Notes; VAD head on encoder subsampler. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_page_or_local_source_checked. Source type: model_card. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
