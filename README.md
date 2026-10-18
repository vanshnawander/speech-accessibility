# Speech Accessibility ASR experiments

This workspace prepares SAPC2 data, trains and evaluates ASR models on Modal,
and builds self-contained competition submissions. Parakeet Ultra is used for
Track 1 GPU inference; Moonshine Streaming Medium is used for Track 2 CPU
streaming. Streaming Parakeet and Qwen3-ASR are additional experiment paths.
The [Cohere Transcribe workflow](docs/guides/COHERE_TRANSCRIBE_FULL.md) adds
Modal-only zero-shot evaluation, full-weight training with mixed-duration
batches, and verified Track 1 submission ZIPs.
The [entire-Train Cohere LoRA run](docs/guides/COHERE_LORA_FIVE_EPOCHS.md) trains
all 336,075 recordings for five epochs on L40S, evaluates Dev1000 every 1,000
updates and all official Dev after each epoch, then verifies merged submission ZIPs.
The [local Cohere evaluation](docs/guides/LOCAL_COHERE_DEV.md) uses the downloaded
checkpoint and official Dev data. The base model scored **18.58% WER and 12.65% CER**
on all 47,929 Dev recordings, and **15.75% WER and 10.71% CER** on the separate
short/long Dev-500 sample.
The [downloaded Parakeet refinement checkpoints](docs/guides/LOCAL_PARAKEET_REFINEMENT_DEV.md)
were also evaluated locally on all 47,929 official Dev recordings. Step 22,000
scored **13.12% WER and 8.99% CER**, improving both metrics over step 20,750.
The [GLM-ASR-Nano Dev guide](docs/guides/GLM_ASR_NANO_DEV.md) reports a
zero-shot, whole-recording result of **23.89% WER and 17.62% CER** on the
official full Dev set, with the model and results kept on Modal.

Start with [the documentation index](docs/README.md). For the latest Moonshine
scores and upload choices, read [the submission results](artifacts/moonshine_streaming/SUBMISSION_RESULTS.md).
Step 6500 scored **17.88% WER and 12.49% CER** on all 47,929 Dev recordings using
Modal GPU predictions and official local SCTK scoring. Its packaged CPU streaming
interface was tested separately on the 123-record streaming subset.

The [compact Conformer-CTC experiment](docs/guides/COMPACT_CTC_DISTILLATION.md)
adds causal CPU streaming students with cached state and the selected fine-tuned
Cohere model as a sequence-distillation teacher. Its initial comparison uses a
four-GPU-hour ceiling; model accuracy and paced latency are evaluated after fitting.

## Find the code

| Folder | Purpose |
| --- | --- |
| [scripts/data/](scripts/data/README.md) | Box transfer, Modal model staging, safe archive extraction, manifest preparation, and audits |
| [scripts/training/](scripts/training/README.md) | Local trainers, Modal GPU entrypoints, remote workers, and checkpoint controls |
| [scripts/evaluation/](scripts/evaluation/README.md) | Full Dev decoding, official scoring, quick probes, and CPU streaming latency |
| [scripts/submission/](scripts/submission/README.md) | Download checkpoints, merge/export weights, and build upload ZIPs |
| [scripts/monitoring/](scripts/monitoring/README.md) | Poll remote training and download completed models |
| [submissions/](submissions/README.md) | Editable competition `model.py` and `setup.sh` templates |
| [docs/](docs/README.md) | Workflow guides, original documents, development notes, and historical context |
| [tests/](tests/README.md) | CPU regression checks for extraction, resume, retention, scoring, and repository paths |
| [examples/](examples/README.md) | Standalone educational examples, including parameter EMA |
| [config/](config/README.md) | Private local Box configuration |
| [SAPC-template/](SAPC-template/README.md) | Competition-provided interfaces, decoding harnesses, and scoring tools |

Run commands from the repository root with the **fi-bench** environment. Local
Python entrypoints also resolve project files correctly when invoked by absolute
path from another working directory. Modal commands use the new source paths;
the file's `main` local entrypoint controls the action.

## Common commands

Inspect options without launching training or inference:

```bash
conda run --no-capture-output -n fi-bench python scripts/evaluation/local_parakeet_full_dev.py --help
conda run --no-capture-output -n fi-bench python scripts/evaluation/local_moonshine_track2_latency.py --help
conda run --no-capture-output -n fi-bench modal run scripts/training/modal_moonshine_streaming_train.py --help
```

Evaluate a selected Moonshine checkpoint on Modal, then score all segment
predictions with the official local evaluator:

```bash
conda run --no-capture-output -n fi-bench modal run scripts/evaluation/modal_moonshine_full_dev.py --step 6500
conda run --no-capture-output -n fi-bench python scripts/evaluation/score_moonshine_modal_segments.py --step 6500
```

Download the two selected Moonshine checkpoints and rebuild their Track 2 ZIPs:

```bash
conda run --no-capture-output -n fi-bench python scripts/submission/download_moonshine_selected.py
conda run --no-capture-output -n fi-bench python scripts/submission/package_moonshine_track2.py
```

Test those staged packages on the local CPU streaming subset:

```bash
conda run --no-capture-output -n fi-bench python scripts/evaluation/local_moonshine_track2_latency.py --selection both
```

Run the regression suite:

```bash
conda run --no-capture-output -n fi-bench python -m pytest tests -q
```

For training settings and resume commands, use the model-specific
[workflow guides](docs/README.md). Modal commands that execute GPU functions
consume GPU time; `--help` only displays command options.

## Find data and results

These runtime directories retain their existing locations because saved
manifests and checkpoint snapshots identify their files by path.

| Location | Contents |
| --- | --- |
| `train/`, `dev/` | Downloaded local audio and speaker metadata |
| `finetuning_data/`, `full_finetuning_data/` | Prepared local training and validation manifests |
| `local_parakeet_dev/` | Official full Dev IDs, local WAV mapping, normalized references, and readiness reports |
| `parakeet-ultra/`, `moonshine-streaming-med/` | Downloaded base model checkpoints |
| `trained_models/` | Selected downloaded adapters, merged models, and full checkpoints |
| `finetuning_runs/` | Local training histories and resumable experiment checkpoints |
| `quick_dev_results/` | Early deterministic sample evaluations |
| [artifacts/](artifacts/README.md) | Evaluation reports, staged submission folders, logs, and upload ZIPs |
| `external/` | Third-party NeMo and SCTK source trees |
| `training_deps/`, `local_eval_deps/` | Existing staged Python dependencies |

Edit source under `scripts/` and `submissions/`. Rebuild generated packages with
the corresponding packaging script. Dependencies are pinned by each Modal image
and submission `setup.sh`, since the Qwen and Parakeet/Moonshine experiments use
different Transformers stacks.

See [development notes](docs/maintenance/DEVELOPMENT.md) for path conventions and
[the migration map](docs/maintenance/layout_migration.json) for old command paths.
