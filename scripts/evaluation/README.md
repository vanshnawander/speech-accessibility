# Evaluation workflows

All command paths are relative to the repository root. Use the `fi-bench` environment.

| File | Execution | Purpose |
| --- | --- | --- |
| [benchmark_compact_ctc.py](benchmark_compact_ctc.py) | Local CPU CLI | Measure incremental frontend/encoder/greedy-decode cost across compact CTC sizes, frame rates, thread counts and optional dynamic INT8. |
| [finalize_moonshine_full_dev.py](finalize_moonshine_full_dev.py) | Local command; no options | Download Modal predictions and score all Dev records with local SCTK. |
| [local_moonshine_track2_latency.py](local_moonshine_track2_latency.py) | Local CLI | Real-time paced local CPU Track 2 probe for selected Moonshine packages. |
| [local_parakeet_full_dev.py](local_parakeet_full_dev.py) | Local CLI | Prepare official Dev, resume local Parakeet decoding, and score accuracy and token timing. |
| [local_parakeet_refinement_dev.py](local_parakeet_refinement_dev.py) | Local CLI | Downloaded full-refinement FP32 checkpoints with BF16 autocast: complete official Dev, resumable memory-bounded batches, official overall/short/long WER and CER. |
| [local_cohere_dev.py](local_cohere_dev.py) | Local CLI | Offline BF16 Cohere baseline on 500 short/long Dev clips, official SCTK scores, and saved Parakeet comparison on the same IDs. |
| [local_cohere_dev_batched.py](local_cohere_dev_batched.py) | Local CLI | Memory-bounded full local Cohere Dev evaluation; benchmark, resume, and official scoring. |
| [local_streaming_parakeet_probe.py](local_streaming_parakeet_probe.py) | Local CLI | Measure genuine cache-aware Nemotron streaming on the local CPU. |
| [modal_full_dev.py](modal_full_dev.py) | Modal CLI | Full official Parakeet Dev validation on one L40S, followed by CPU scoring. |
| [modal_full_dev_followup.py](modal_full_dev_followup.py) | Modal CLI | Official 47,929-file Dev comparison for full-weight Ultra step 300. |
| [modal_glm_asr_nano_dev.py](modal_glm_asr_nano_dev.py) | Modal CLI | Zero-shot GLM-ASR-Nano whole-recording Dev decoding on A10 and official SCTK scoring; model and results stay on Modal. |
| [modal_moonshine_full_dev.py](modal_moonshine_full_dev.py) | Modal CLI | Parallel Modal L40S evaluation of both selected Moonshine checkpoints. |
| [modal_streaming_parakeet_probe.py](modal_streaming_parakeet_probe.py) | Modal CLI | CPU streaming Parakeet probes on Modal, with optional LoRA and official Dev sampling. |
| [moonshine_full_dev_modal_worker.py](moonshine_full_dev_modal_worker.py) | Modal worker | Resumable full Dev decoding of selected Moonshine checkpoints on Modal L40S. |
| [parakeet_full_dev_followup_worker.py](parakeet_full_dev_followup_worker.py) | Modal worker | Resumable full Dev decode of the full-weight follow-up and official scoring. |
| [parakeet_full_dev_worker.py](parakeet_full_dev_worker.py) | Modal worker | Resumable full Dev decoding and official scoring inside Modal. |
| [glm_asr_nano_dev_worker.py](glm_asr_nano_dev_worker.py) | Modal worker | Pinned GLM model staging, resumable one-shot inference, and competition scoring. |
| [quick_dev_eval.py](quick_dev_eval.py) | Local CLI | Reproducible 100-speaker SAPC dev accuracy smoke test using local checkpoints. |
| [score_moonshine_modal_segments.py](score_moonshine_modal_segments.py) | Local CLI | Score completed Modal segment predictions with the official local SCTK path. |
| [streaming_parakeet_probe_worker.py](streaming_parakeet_probe_worker.py) | Modal worker | Exercise Transformers' real cache-aware generation on 100 ms paced audio. |

For a local CLI:

```bash
conda run --no-capture-output -n fi-bench python scripts/evaluation/<file>.py
```

For a Modal CLI:

```bash
conda run --no-capture-output -n fi-bench modal run scripts/evaluation/<file>.py
```

Local CLIs with an argument parser and Modal CLIs accept `--help`. Local commands
marked **no options** perform their documented work immediately; they have no help
or action parser. Worker and helper files are called by the corresponding entrypoints.

`run_parakeet_full_dev.sh` starts local full Dev inference and scoring in fi-bench,
resolving the repository from its own location.

See [the root guide](../../README.md) and [development notes](../../docs/maintenance/DEVELOPMENT.md) for dependencies, data paths, and testing.
