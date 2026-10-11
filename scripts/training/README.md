# Training workflows

All command paths are relative to the repository root. Use the `fi-bench` environment.

| File | Execution | Purpose |
| --- | --- | --- |
| [finetune_parakeet.py](finetune_parakeet.py) | Local CLI | Local Ultra TDT LoRA training; see docs/guides/FINETUNING.md for recipe and limitations. |
| [full_finetune_parakeet.py](full_finetune_parakeet.py) | Local CLI | Full-weight Parakeet Ultra TDT training on SAPC2. See docs/guides/FULL_FINETUNING.md. |
| [modal_full_finetune_experiment.py](modal_full_finetune_experiment.py) | Modal CLI | Bounded full-parameter follow-up from the merged Parakeet Ultra checkpoint. |
| [modal_moonshine_streaming_continue.py](modal_moonshine_streaming_continue.py) | Modal CLI | Continue Moonshine full fine-tuning from the completed first epoch. |
| [modal_moonshine_streaming_train.py](modal_moonshine_streaming_train.py) | Modal CLI | Run resumable full-weight Moonshine Streaming Medium training on Modal. |
| [modal_qwen3_asr.py](modal_qwen3_asr.py) | Modal CLI | Stage, evaluate, and fully train Qwen3-ASR-1.7B on the SAPC2 Modal volumes. |
| [modal_streaming_parakeet_lora.py](modal_streaming_parakeet_lora.py) | Modal CLI | LoRA experiment on NVIDIA's cache-aware streaming Parakeet family model. |
| [modal_train_parakeet.py](modal_train_parakeet.py) | Modal CLI | Modal preparation and bounded Parakeet Ultra training entry points. |
| [moonshine_streaming_continue_worker.py](moonshine_streaming_continue_worker.py) | Modal worker | Continue the completed Moonshine epoch from its exact model/optimizer state. |
| [moonshine_streaming_train_worker.py](moonshine_streaming_train_worker.py) | Modal worker | Full-weight Moonshine Streaming Medium adaptation on SAPC2 Train. |
| [parakeet_full_followup_worker.py](parakeet_full_followup_worker.py) | Modal worker | Short full-weight experiment with held-out loss and fixed 200-file Dev sample. |
| [qwen3_asr_sft_upstream.py](qwen3_asr_sft_upstream.py) | Local CLI | Qwen3-ASR supervised trainer adapted from Alibaba's Apache-2.0 upstream recipe. |
| [qwen_training_controls.py](qwen_training_controls.py) | Shared helper | Checkpoint retention and monitoring for the isolated Qwen Modal trainer. |
| [streaming_parakeet_lora_worker.py](streaming_parakeet_lora_worker.py) | Modal worker | Short streaming-model LoRA experiment with fixed held-out and Dev samples. |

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
