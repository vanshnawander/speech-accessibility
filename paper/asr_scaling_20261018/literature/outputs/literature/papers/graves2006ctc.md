# Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks

Citation: Alex Graves, Santiago Fernández, Faustino Gomez, Jürgen Schmidhuber (2006). ICML.

Primary source: https://www.cs.toronto.edu/~graves/icml_2006.pdf

Stable ID: 10.1145/1143844.1143891

## Problem and method

CTC marginalizes blank/repetition alignments and admits greedy best-path decoding.

## Assumptions, datasets, metrics and limitations

Best-path decoding is approximate; CTC does not by itself enforce causal acoustics or early emission.

## Evidence used and quantitative scope

Supporting location: Sections 3.1, 3.2 and 4.1. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_page_or_local_source_checked. Source type: research_paper. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
