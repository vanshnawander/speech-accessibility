# Training workflows

All command paths are relative to the repository root. Use the `fi-bench` environment.

| File | Execution | Purpose |
| --- | --- | --- |
| [modal_moonshine_tiny.py](modal_moonshine_tiny.py) | Modal CLI | Five full epochs of 27M Moonshine Tiny on L4, complete Train coverage and full-Dev evaluation; see [the guide](../../docs/guides/MOONSHINE_TINY_CPU.md). |
| [modal_moonshine_tiny_distill.py](modal_moonshine_tiny_distill.py), [modal_cohere_tiny_teacher.py](modal_cohere_tiny_teacher.py) | Modal CLI | Controlled Train-only sequence-distillation pilot using the selected Cohere teacher. |
| [modal_moonshine_tiny_qualification.py](modal_moonshine_tiny_qualification.py) | Modal CLI | Official sample scoring, checkpoint selection, verified ZIP extraction and a measured four-core full-Dev CPU deadline test. |
| [modal_compact_ctc.py](modal_compact_ctc.py) | Modal CLI | Audited causal Conformer-CTC training with the selected Cohere teacher, a four-GPU-hour initial comparison, measured batch policies and automatic CPU accuracy/latency evaluation. |
| [compact_ctc.py](compact_ctc.py), [compact_ctc_worker.py](compact_ctc_worker.py) | Shared model / worker | Bounded streaming caches, character CTC, teacher-label gates, feature caching and recoverable training; see [the guide](../../docs/guides/COMPACT_CTC_DISTILLATION.md). |
| [modal_cohere_lora.py](modal_cohere_lora.py) | Modal CLI | Five-epoch entire-Train encoder/decoder LoRA on L40S, Dev1000 every 1,000 steps, full Dev every epoch, recovery and verified merged ZIPs. |
| [cohere_lora_worker.py](cohere_lora_worker.py) | Modal worker | Complete coverage, duration and decoder padding bounds, token-weighted updates, exact optimizer/RNG recovery, official evaluation and merged export. |
| [modal_cohere_transcribe.py](modal_cohere_transcribe.py) | Modal CLI | Zero-shot tests, eight-epoch full-weight Cohere fitting with duration mixing, official Dev scoring and verified Track 1 ZIPs; see [the guide](../../docs/guides/COHERE_TRANSCRIBE_FULL.md). |
| [cohere_transcribe_worker.py](cohere_transcribe_worker.py) | Modal worker | Broad Train audit, prompt-aligned cross entropy, mixed batches, full-weight recovery and before/after accuracy. |
| [finetune_parakeet.py](finetune_parakeet.py) | Local CLI | Local Ultra TDT LoRA training; see docs/guides/FINETUNING.md for recipe and limitations. |
| [full_finetune_parakeet.py](full_finetune_parakeet.py) | Local CLI | Full-weight Parakeet Ultra TDT training on SAPC2. See docs/guides/FULL_FINETUNING.md. |
| [modal_full_finetune_experiment.py](modal_full_finetune_experiment.py) | Modal CLI | Bounded full-parameter follow-up from the merged Parakeet Ultra checkpoint. |
| [modal_moonshine_streaming_continue.py](modal_moonshine_streaming_continue.py) | Modal CLI | Continue Moonshine full fine-tuning from the completed first epoch. |
| [modal_moonshine_streaming_train.py](modal_moonshine_streaming_train.py) | Modal CLI | Run resumable full-weight Moonshine Streaming Medium training on Modal. |
| [modal_moonshine_refinement.py](modal_moonshine_refinement.py) | Modal CLI | Audit, smoke-test, compare AdamW/SOAP, and launch full-weight Train fitting; see [the recipe](../../docs/guides/MOONSHINE_TRAIN_FIT.md). |
| [moonshine_refinement_worker.py](moonshine_refinement_worker.py) | Modal worker | Mixed-duration full-weight training, Train NLL measurement, Dev500 scoring, and recoverable optimizer state. |
| [moonshine_refinement_utils.py](moonshine_refinement_utils.py) | Shared helper | Deterministic duration mixing, token weighting, and cosine schedule. |
| [modal_qwen3_asr.py](modal_qwen3_asr.py) | Modal CLI | Stage, evaluate, and fully train Qwen3-ASR-1.7B on the SAPC2 Modal volumes. |
| [modal_streaming_parakeet_lora.py](modal_streaming_parakeet_lora.py) | Modal CLI | LoRA experiment on NVIDIA's cache-aware streaming Parakeet family model. |
| [modal_train_parakeet.py](modal_train_parakeet.py) | Modal CLI | Modal preparation and bounded Parakeet Ultra training entry points. |
| [moonshine_streaming_continue_worker.py](moonshine_streaming_continue_worker.py) | Modal worker | Continue the completed Moonshine epoch from its exact model/optimizer state. |
| [moonshine_streaming_train_worker.py](moonshine_streaming_train_worker.py) | Modal worker | Full-weight Moonshine Streaming Medium adaptation on SAPC2 Train. |
| [parakeet_full_followup_worker.py](parakeet_full_followup_worker.py) | Modal worker | Short full-weight experiment with held-out loss and fixed 200-file Dev sample. |
| [qwen3_asr_sft_upstream.py](qwen3_asr_sft_upstream.py) | Local CLI | Qwen3-ASR supervised trainer adapted from Alibaba's Apache-2.0 upstream recipe. |
| [qwen_training_controls.py](qwen_training_controls.py) | Shared helper | Checkpoint retention and monitoring for the isolated Qwen Modal trainer. |
| [streaming_parakeet_lora_worker.py](streaming_parakeet_lora_worker.py) | Modal worker | Short streaming-model LoRA experiment with fixed held-out and Dev samples. |

Parakeet Track 1 full training: [modal_parakeet_refinement.py](modal_parakeet_refinement.py)
audits data, tests GPU recovery, compares AdamW/SOAP, and starts the resumable
full-weight run. See [the recipe](../../docs/guides/PARAKEET_TRAIN_FIT.md).

For a local CLI:

```bash
conda run --no-capture-output -n fi-bench python scripts/training/<file>.py
```

For a Modal CLI:

```bash
conda run --no-capture-output -n fi-bench modal run scripts/training/<file>.py
```

Local CLIs with an argument parser and Modal CLIs accept `--help`. Local commands
marked **no options** perform their documented work immediately; they have no help
or action parser. Worker and helper files are called by the corresponding entrypoints.

See [the root guide](../../README.md) and [development notes](../../docs/maintenance/DEVELOPMENT.md) for dependencies, data paths, and testing.
