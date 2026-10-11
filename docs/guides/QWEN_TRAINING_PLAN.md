# Qwen3-ASR parallel training

Updated 3 October 2026. Parakeet continues in its existing L40S app; Qwen uses a separate app and output directory.

Later status, 3 October: the user stopped Qwen at 19:20 IST. Its local
polling watcher has also been stopped; it has not been resumed. Parakeet
subsequently completed through its configured early stopping at step 4800,
with best adapter step 4600. See `LOCAL_PARAKEET_FULL_DEV.md` for the saved
local snapshot and prepared full Dev evaluation. The app descriptions below
document the earlier run configuration.

## Completed evaluations and checks

Qwen3-ASR-1.7B baseline on the identical fixed Dev-200 sample: WER 20.4935%, CER 14.3357%. Parakeet baseline: WER 24.4688%, CER approximately 16.70%. Parakeet step 1500: WER 19.3570%, CER 13.0786%. These are quick sample scores rather than official leaderboard results.

Qwen completed four full-weight smoke optimizer updates on eight Train recordings, with eight heldout smoke recordings. Its saved checkpoint reloaded and transcribed a heldout clip. Smoke measured 2,038,052,480 trainable parameters, including the audio components, and 18.20 GB GPU allocation with BF16 parameters. A separate target audit verified exact supervision including EOS for both single recordings and a batch of eight.

The first batched full-run launch was stopped after detecting a processor default that forced left padding. It is preserved in `model_candidates/qwen3_asr_1_7b/full_main` for diagnosis, and is not a valid trained model candidate. The corrected run is `full_main_v2`. Parakeet was not stopped or modified.

## Corrected full run

- Current app: https://modal.com/apps/mlsys-conf/main/ap-nX1hfex2a0aCu1jkCW7ini
- Checkpoint: Qwen/Qwen3-ASR-1.7B, pinned revision `7278e1e70fe206f11671096ffdd38061171dd6e5`.
- GPU: L40S, resumed from the last complete checkpoint (300) at the user's
  request. The prior RTX PRO 6000 allocation has been stopped. Checkpoint 400
  was interrupted before its monitoring completion marker and was excluded
  from resume selection. Its updates will be replayed from checkpoint 300.
- Full fine-tuning: FP32 model/master parameters with BF16 autocast, gradient checkpointing with non-reentrant backward.
- Microbatch 8, accumulation 4, effective batch 32. Planned 9000 optimizer updates, approximately one pass over 284,695 Train recordings.
- Learning rate 2e-5, cosine decay, 180 warmup updates. Gradients are clipped by Trainer; nonfinite losses and reported gradient norms abort.
- 200 speaker-disjoint heldout Train recordings: evaluation and checkpoint every 100 updates.
- Same Dev-200 WER/CER decoding at every 100-update heldout evaluation,
  immediately after restoring the checkpoint, and after best selection.
  Scores are printed and persisted in `eval_metrics.jsonl`, with predictions
  and metrics for each evaluated step. The original reporting cadence was
  500 updates; optimizer settings and manifests remain identical.
- Early stopping: five validation checks without an improvement of 0.001.
- Every progress record includes loss EMA, peak GPU allocation, and estimated remaining time.
- L40S resume verification: updates 301–347 completed with finite losses and
  gradient norms. Peak GPU allocation reached 40.27 GB. Checkpoint 300 scored
  Dev-200 WER 21.4726%, CER 15.1948%, worse than the pretrained baseline;
  decreasing heldout loss alone has not yet established improved recognition.
  The first resumed training-only estimate was about 8.7 hours remaining.
  Frequent Dev decoding and checkpoint saves add overhead; use estimates
  after completed evaluation/save cycles for a fuller wall-clock estimate.
- GPU startup confirmed the NVIDIA RTX PRO 6000 Blackwell Server Edition.
  Initial heldout-200 loss was 0.82765. By update 63, logged loss EMA was
  0.32565, with finite gradients and approximately 40.18 GB peak allocation.
  The early ETA was about five more hours, before accounting for a full
  history of checkpoint saves and decoding evaluations.
- A 20-hour runtime guard requests validation and a resumable checkpoint before stopping. Modal function timeout is 24 hours; if the guard is reached, use the resume command to finish remaining updates.

The pinned Qwen backend does not use Trainer's `num_items_in_batch` loss normalization argument. We set `accepts_loss_kwargs=False` so gradient accumulation scales ordinary mean losses correctly. Both collator processor calls explicitly request right padding, and use the attention mask to exclude padding while retaining EOS.

## Checkpoint retention and model export

Remote directory: `sapc2-training-runs/model_candidates/qwen3_asr_1_7b/full_main_v2`.

Each checkpoint contains model weights, optimizer/scheduler state, RNG state, trainer state, monitoring EMA, and processor/tokenizer files. Retention keeps the five lowest heldout-loss checkpoints, plus the newest resumable checkpoint if it is outside those five. This can be six checkpoint directories. Fewer than five exist until five saves have completed. Resume requires all shards and state files, including the monitoring completion marker, and restores early-stopping callback state. Uncommitted progress entries are archived before resumed logging.

`checkpoint_retention.json` lists retained steps and losses. Six regression checks covered ranking, ties, invalid scores, preserving the latest optimizer state during deletion, permitted migration settings, and skipping incomplete checkpoints. On each save, files are committed to the Modal Volume. At normal completion or early stopping, Trainer reloads the best heldout checkpoint, exports it in the run root, evaluates Dev-200, and writes `run_result.json` after successful finalization.

The first committed checkpoint, update 100, was verified on Modal: two model
shards and their index, 15.2 GiB optimizer state, scheduler, RNG, trainer state,
monitoring EMA, and processor/tokenizer files were present. Its heldout-200
loss was 0.24866, improving from the initial 0.82765. Complete checkpoints
through update 300 were saved before migration; five saves complete at update 500.
The ETA after the first save was approximately six more hours. Qwen and
Parakeet losses use different objectives and cannot be compared directly;
WER/CER on the same recordings determine recognition quality.

The local `scripts/monitoring/watch_qwen_training.py` process polls every five minutes. Once the final result exists, it downloads the model shards, tokenizer/processor configuration, and metrics into `trained_models/qwen3_asr_1_7b_full_main_v2`. It checks the safetensors headers and shard index, records SHA-256 hashes, and writes `download_verified.json`. Watcher status: `artifacts/qwen_full_main_v2_watch_status.json`. The watcher depends on this local machine remaining available; the Modal training app is detached.

Parakeet's current remote directory contains `best_adapter`, `last_adapter`, and `resume.pt`, rather than five historical checkpoints. Its existing watcher downloads/packages its selected best adapter after completion. Historical retention can be added to a future Parakeet run without changing the active experiment.

## Commands

```bash
/home/vanshnawander/miniconda3/envs/fi-bench/bin/modal run --detach scripts/training/modal_qwen3_asr.py --action train-full --run-name full_main_v2

# Use only when the current app has stopped and a checkpoint exists:
/home/vanshnawander/miniconda3/envs/fi-bench/bin/modal run --detach scripts/training/modal_qwen3_asr.py --action train-full --run-name full_main_v2 --resume

/home/vanshnawander/miniconda3/envs/fi-bench/bin/modal volume ls sapc2-training-runs model_candidates/qwen3_asr_1_7b/full_main_v2

/home/vanshnawander/miniconda3/envs/fi-bench/bin/python scripts/monitoring/watch_qwen_training.py --run-name full_main_v2
```

The Qwen environment stays isolated from Parakeet: torch 2.9.1, transformers 4.57.6, qwen-asr 0.0.6, accelerate 1.12.0, datasets 5.0.1. The vendored upstream trainer retains its Apache-2.0 header, with local controls for bounded runs, correct masking/scaling, export, and retention.

`run_config.json` preserves the original experiment configuration.
`active_config.json` records the current GPU and reporting cadence, and
`hardware_history.jsonl` records the GPU and checkpoint used for each resume.
Six checkpoint/migration regression tests passed before the L40S launch.

## References

- [Official model](https://huggingface.co/Qwen/Qwen3-ASR-1.7B).
- [Official fine-tuning instructions](https://github.com/QwenLM/Qwen3-ASR/blob/main/finetuning/README.md).
- [EMA guide](EMA_TRAINING_GUIDE.md) and runnable example `examples/ema_training_example.py`.
