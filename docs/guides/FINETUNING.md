# Parakeet Ultra fine-tuning on SAPC2

The downloaded `parakeet-ultra/` checkpoint uses Hugging Face `ParakeetForTDT` weights and tokenizer. I cloned [NVIDIA NeMo Speech](https://github.com/NVIDIA-NeMo/Speech) into `external/nemo-speech/` at commit `cf724ac337d1ebc7d0dda1e23fb80916f52927a5` and inspected its [`speech_to_text_finetune.py`](../../external/nemo-speech/examples/asr/speech_to_text_finetune.py), [`speech_to_text_finetune.yaml`](../../external/nemo-speech/examples/asr/conf/asr_finetune/speech_to_text_finetune.yaml), and [TDT loss](../../external/nemo-speech/nemo/collections/asr/losses/rnnt_pytorch.py). That NeMo entry point restores NeMo format checkpoints; Ultra is supplied as Transformers safetensors. `scripts/training/finetune_parakeet.py` therefore loads the exact local Ultra weights in Transformers and uses its native TDT loss, which is ported from NeMo's TDT loss. It adds LoRA to encoder query and value projections while freezing the original weights.

The RTX 4050 here has 6 GB VRAM. A microbatch of one, four-step gradient accumulation, bfloat16 model weights, and rank-8 LoRA (786,432 trainable parameters) fit in about 2.3 GB peak allocated memory in the pilot. The model stays in evaluation mode during gradient updates; this keeps the frozen encoder's dropout and batch-normalization behavior stable. LoRA weights still receive gradients. A controlled check found that training mode could make one recording's TDT loss jump from 0.04 to over 1,700 intermittently; the stable mode removed those spikes.

## Data split and transcript policy

`scripts/training/finetune_parakeet.py prepare` reads local `train/*.json` and WAV files. It checks for speaker overlap with `dev/`, removes annotation-only markup while retaining spoken words and punctuation, skips transcripts with unknown speech, and restricts the initial training run to 0.5–12-second clips. It reserves all recordings from 20 deterministic train speakers for validation; five recordings per speaker appear in `finetuning_data/validation.jsonl`. No dev recording is used for optimization or checkpoint selection.

The prepared data contains 251,350 eligible training recordings, about 385.54 hours, plus 100 held-out train-speaker recordings. The dev speaker overlap check found zero. The training loop uses one fixed shuffled pass through these rows and saves a resumable optimizer checkpoint at each validation point. It evaluates one recording from each of the 20 held-out train speakers for checkpoint selection. The measured pilot uses a bounded number of updates from this full train manifest; it is not a full epoch.

## Reproduce

The `fi-bench` environment on this machine has CUDA PyTorch, PEFT, and librosa. Compatible Transformers, tokenizers, and safetensors versions were installed in the workspace's `training_deps/` without changing that environment. From this workspace:

```bash
/home/vanshnawander/miniconda3/envs/fi-bench/bin/python scripts/training/finetune_parakeet.py prepare
PYTHONPATH=training_deps /home/vanshnawander/miniconda3/envs/fi-bench/bin/python scripts/training/finetune_parakeet.py train --run-dir finetuning_runs/ultra_lora_stable --steps 300 --accumulation 4 --eval-every 50
```

For an interrupted run, add `--resume` with the same configuration and a higher `--steps`. This pilot was resumed to 1000 updates. To process the entire eligible training manifest once, omit `--steps` (its default is one full pass) and use a new run directory or resume this run. With four recordings per update, a full pass takes about 62,838 updates on the current manifest. The best adapter is selected by loss on the held-out train speakers, then loaded fresh for the fixed 100-recording dev evaluation. The `comparison.json` file records baseline and best-adapter WER/CER from the same bfloat16 inference path, a per-recording win/loss count, and a paired bootstrap range. The dev score uses the quick dual-reference scorer described in `SAPC2_READING_GUIDE.md`; it is not official `sclite` scoring.

To continue this exact run through one full pass of the prepared training set:

```bash
PYTHONPATH=training_deps /home/vanshnawander/miniconda3/envs/fi-bench/bin/python scripts/training/finetune_parakeet.py train --run-dir finetuning_runs/ultra_lora_stable --steps 62838 --accumulation 4 --eval-every 100 --resume
```

This would require many hours on the laptop GPU. Checkpoints retain optimizer state and the sample cursor. Keep the original `finetuning_data/` manifests when resuming.

The model card [recommends Photon for Parakeet Ultra inference](https://huggingface.co/moondream/parakeet-ultra). The training and comparison here use Transformers for a consistent local before/after experiment. The downloaded VAD head is unused in this path. Results can differ from Photon and Codabench.

## Measured result after 1000 updates

The 1000 optimizer updates used 4000 of the 251,349 token-eligible training recordings, about 1.6% of a full pass. Held-out train-speaker loss fell from 1.328 before training to 0.723 at the selected checkpoint. The same 100 dev recordings were scored before and after, with the same model loader and normalization:

| Checkpoint | WER | CER |
|---|---:|---:|
| Downloaded Ultra (bfloat16 baseline) | 22.78% | 16.09% |
| Best LoRA adapter through step 1000 | **20.28%** | **13.95%** |
| Change | **−2.50 percentage points** | **−2.14 percentage points** |

Word-error counts improved on 22 recordings, worsened on 10, and were unchanged on 68. A paired bootstrap over these 100 recordings gave a 95% interval of approximately **−5.14 to −0.28 percentage points** for the WER change. This interval measures sampling variation within the chosen 100 recordings; it does not establish the full challenge Dev score. The prior quick evaluation used float16 inference and measured 22.65% WER; the bfloat16 baseline above is the correct before value for this fine-tuning comparison.

The run outputs are in `finetuning_runs/ultra_lora_stable/`: `comparison.json`, `train_log.jsonl`, `resume.pt`, `best_adapter/`, and before/after dev predictions. The adapter requires the original `parakeet-ultra/` model directory when loaded. Training beyond step 1000 and evaluation with the challenge's official `sclite` scorer remain to be done before choosing a final submission.
