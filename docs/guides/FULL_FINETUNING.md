# Full-weight Parakeet Ultra run on SAPC2

This is the separate, full-parameter experiment in `scripts/training/full_finetune_parakeet.py`. It does not reuse the LoRA adapter. It loads the downloaded `parakeet-ultra/` Transformers TDT checkpoint, updates all trainable weights, uses one recording per optimizer update, and schedules **two complete epochs** over the prepared train manifest. The model's encoder uses gradient checkpointing. Bfloat16 working weights and gradients stay on the GPU while FP32 master weights and Adafactor optimizer state are kept in host RAM. The implementation uses exact, chunked TDT log probabilities with a compact forward/backward dynamic program to avoid materializing the full time × text × vocabulary tensor. A numerical comparison on the same recording matched native loss within 4e-9 and joint-head gradients within 0.26% relative norm (bfloat16 rounding).

**The complete two-epoch run has not been started on the local RTX 4050.** Its 6 GB VRAM and 15 GB host RAM cannot accommodate some of the longest recordings, even with the memory-saving implementation. The script fails preflight on this machine rather than launching a job guaranteed to crash. Use a larger GPU (at least 16 GB, preferably 24 GB) with enough host RAM, or explicitly choose a policy that changes how the longest utterances are handled.

## Data and scoring

`prepare` scans every train and dev JSON/WAV pair. It verifies 16-kHz mono PCM16 audio, checks that speaker IDs do not overlap, records duration, and writes `full_finetuning_data/train.jsonl` and `dev.jsonl`. There is **no duration cutoff**. The prepared manifests contain 296,377 valid labeled train recordings (646.7 audio hours) and all 48,249 dev recordings (107.7 audio hours). Of the training entries, 1,407 ambiguous/annotation-only transcripts and one missing transcript cannot be supervised faithfully. The dev split is never used for updates. All valid dev files—not the earlier 100-file sample—are decoded at each scheduled evaluation. For training files longer than 30 seconds, conservative low-energy pause compaction preserves active speech and the original utterance-level target; the raw and effective durations are logged. This preprocessing does not make every long file fit the local hardware.

WER and CER use the same dual-reference text normalization as `scripts/evaluation/quick_dev_eval.py`; this is a consistent progress metric, **not** the competition's official `sclite` score. Every dev prediction is written to an `epoch*_eval*_predictions.jsonl` file, and the matching `*_metrics.json` gives error counts and rates.

## Schedule and outputs

The six full-dev evaluations occur after one-third, two-thirds, and all training recordings in **each** epoch. At each evaluation, the script writes a resumable checkpoint and scores the full dev split. Independently, it saves a recovery checkpoint every 5,000 updates. It retains the union of the **five most recent** and the **five lowest-dev-WER** checkpoints, so there can be up to ten directories. Each has HF model weights, FP32 optimizer/master state, and metadata. `checkpoint_index.json` identifies the latest and best snapshots. `events.jsonl` and stdout include each logged loss, gradient norm, GPU peak, elapsed time, moving-average ETA, evaluation progress ETA, full-dev WER/CER, and checkpoint events. The training ETA excludes the six dev evaluations and checkpoint-write time, so it is a lower bound for the entire run.

An interrupted run can be resumed from `checkpoint_index.json` with `--resume`. Do not edit either manifest, the seed, learning rate, or the training script while it is running. `--stop-after N` is only for a smoke test; omit it for the actual run. A recording that runs out of GPU memory is logged as `fatal_oom` and stops the run rather than being silently skipped. Since no complete training run has been launched, none of the six full-dev scores yet exists.

```bash
PYTHONPATH=training_deps /home/vanshnawander/miniconda3/envs/fi-bench/bin/python scripts/training/full_finetune_parakeet.py prepare
PYTHONPATH=training_deps /home/vanshnawander/miniconda3/envs/fi-bench/bin/python -u scripts/training/full_finetune_parakeet.py train --run-dir finetuning_runs/ultra_full_2epoch
```

The code relies on the installed CUDA PyTorch, Transformers, safetensors, and the local challenge normalizer. The architecture and TDT loss are loaded from the actual local Ultra checkpoint. NVIDIA's [NeMo ASR fine-tuning recipe](https://github.com/NVIDIA-NeMo/Speech/blob/main/examples/asr/speech_to_text_finetune.py) was inspected in `external/nemo-speech/`; it loads NeMo-format checkpoints, not this downloaded Transformers-format Ultra checkpoint. The [Transformers gradient-checkpointing guide](https://huggingface.co/docs/transformers/en/grad_checkpointing) describes the memory/recompute tradeoff used here.

## Local feasibility measurements

- Two full-weight optimizer updates and a resumable checkpoint succeeded on the RTX 4050; the initial native-loss smoke test peaked at 2.60 GB GPU allocation. Its 2.8–5.0 seconds per update projected roughly 19–34 days for 592,754 updates **before** six full-dev decodes or checkpoint I/O. The first two steps are not a reliable total-runtime benchmark, but they make clear that this is a multiweek local job.
- Native full-sequence TDT training OOMed on a 55-second clip. The chunked implementation completed that clip (5.06 GB peak) and one 180-second recording compacted to 57.6 seconds (3.04 GB peak).
- Another 180-second recording with a 1,618-character transcript retained 144.4 seconds of active speech after pause compaction and still OOMed. Offloading activations to host RAM exhausted the laptop's available RAM and the test process was killed. The full-data run therefore cannot be guaranteed—or responsibly started—on this laptop.
- The longest 180-second dev recording **did** decode successfully at 1.85 GB peak, so the blocker is training backpropagation, not dev inference.
