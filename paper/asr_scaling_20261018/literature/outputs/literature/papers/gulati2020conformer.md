# Conformer: Convolution-augmented Transformer for Speech Recognition

Citation: Gulati, Anmol, Qin, James, Chiu, Chung-Cheng, Parmar, Niki, Zhang, Yu, Yu, Jiahui, Han, Wei, Wang, Shibo, Zhang, Zhengdong, Wu, Yonghui, Pang, Ruoming (2020). Interspeech.

Primary source: https://arxiv.org/abs/2005.08100

Stable ID: 2005.08100

## Problem and method

Conformer combines convolutional local modeling and self-attention.

## Assumptions, datasets, metrics and limitations

Neither the architecture nor its published LibriSpeech results establish atypical-speech performance for a 1M student.

## Evidence used and quantitative scope

Supporting location: Architecture section and abstract. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_metadata_verified. Source type: research_paper. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
