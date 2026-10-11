# Regression tests

Run from the repository root:

```bash
conda run --no-capture-output -n fi-bench python -m pytest tests -q
```

The tests use synthetic archives, WAVs, text predictions, and checkpoint
metadata. They cover safe extraction and resume, manifest identity, training-log
recovery, Qwen retention, undefined TTFT, and official SCTK scoring. Repository
layout checks verify local paths and the flat worker layout used inside Modal.
They do not launch paid GPU jobs or decode the full Dev dataset.
