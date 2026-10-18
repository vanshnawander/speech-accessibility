# Quantize ONNX models

Citation: {ONNX Runtime Developers} (2026). Official ONNX Runtime documentation.

Primary source: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html

Stable ID: https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html

## Problem and method

ONNX Runtime supports dynamic/static quantization, calibration and debugging; quantization may change accuracy.

## Assumptions, datasets, metrics and limitations

Model-size reduction is not guaranteed latency reduction; no claim that quantization preserves this ASR model accuracy.

## Evidence used and quantitative scope

Supporting location: Dynamic Quantization, Static Quantization and Quantization Debugging sections. This note verifies only the claim above. We do not extract or reproduce a new numerical result from this source. Source-specific settings and metrics must be retained for any future quantitative comparison; no number is transferred into this manuscript from a discovery snippet.

## Reproducibility and relation to the present study

Verification: primary_page_or_local_source_checked. Source type: software_documentation. The source provides prior-art context or implementation semantics; our own performance must be traced to experiment artifacts. A local previously retained PDF is linked in sources.jsonl where available, with checksum verification. Canonical code is not automatically treated as the code executed in our experiments.

## Open question

Does the relevant mechanism retain accuracy and reduce official onset-based stable TTFT on atypical speech when tested on the same held-out recordings, checkpoint, hardware, and normalization? This has not been established by this literature note.
