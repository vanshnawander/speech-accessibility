# Cohere: entire-Train LoRA on Modal L40S

The production experiment is `/runs/experiments/cohere_lora_20261014_v1` on
`sapc2-training-runs`. Detached app:
https://modal.com/apps/mlsys-conf/main/ap-L1dakMd0CrFMQkzSS5asxC.

All GPU functions request L40S. No local training runs. The source manifest has
336,075 Train recordings, 875 speakers and 742.716 hours, including the longest
180.21-second recording. None are excluded; Train and Dev speakers do not overlap.
Targets use the Parakeet cleanup convention with normalized disfluency-preserving
fallback. The audit found no unknown-token labels or targets exceeding decoder
context. Training processes complete audio; inference uses native 35-second chunks.

Rank-32 LoRA trains encoder and decoder attention and feed-forward projections:
65,798,144 parameters across 1,024 tensors. Frozen base weights are BF16;
adapter parameters and optimizer moments are FP32; computation uses BF16 autocast.
BatchNorm statistics stay frozen. Fused AdamW uses peak learning rate 1e-4,
warmup and cosine decay, weight decay .01 and gradient clipping 1.0.

The measured fastest safe policy allows 64 records per microbatch, 256 padded
audio seconds, quadratic attention cost 40,000 and four accumulated microbatches.
Production additionally bounds padded decoder tokens to 8,192. Audio duration
buckets shuffle within an epoch and mix randomly across updates according to the
remaining batch counts. Losses are weighted by valid target tokens. Every training
unit appears exactly once each epoch, for five epochs without early stopping.
CPU audio loading and feature preparation prefetch two updates ahead.

`benchmark.json` records actual L40S throughput, memory and sampled utilization.
Representative measured utilization was 85.75–98.5%, with peak memory
23.3–28.4 GB under the selected policy. `smoke.json` confirms exact optimizer,
adapter and RNG recovery: replayed updates 3–4 produced bitwise-identical weights.

Evaluation uses a fixed hash-selected Dev1000 before training and every 1,000
optimizer updates. Its baseline is 17.5197% WER / 11.8637% CER. The full baseline
runs concurrently on a second L40S while the primary L40S trains. All 47,929
official Dev recordings are decoded after each epoch. Each evaluation includes bounded generation retries;
empty and generation-capped predictions remain in scoring. Official competition
normalization and SCTK compute clipped minimum-of-two-reference WER and CER.
Dev1000 and epoch GPU decoding run synchronously at the requested boundaries;
CPU scoring runs asynchronously and final selection waits for all scores,
including the parallel full baseline.

The initial full baseline retained 41,727 predictions before a controlled
step-zero handoff. A separate L40S diagnostic verified that all adapter B tensors
were exactly zero, and that disabling those adapters reproduced identical
transcripts and generation-cap flags on 33 short/long/longest recordings, taking
2.15 seconds versus 4.30 seconds. The replacement trainer restored the saved
step-zero adapter, empty optimizer and RNG states; the background baseline
continued the existing prediction log with zero adapters disabled. No training
updates were lost. `training/code_migration.json` records old/new source hashes
and verifies that the training math, data and five-epoch recipe did not change.
The migration is permitted only before the first optimizer update, with parity
proof and an explicit handoff marker; ordinary resumes retain strict code checks.

Actual optimizer updates are logged in `training/events.jsonl`. At update 50,
peak memory was 30.60 GB, startup mean GPU utilization 67.9% (95th percentile
100%), and data wait 0.000053 seconds. These are end-to-end training observations;
the earlier representative benchmark measurements exclude data preparation.

Recovery snapshots every 100 updates contain adapter weights, optimizer moments,
parameter order, epoch cursor and Python/NumPy/CPU/CUDA RNG states. Two recovery
generations are retained; evaluation adapters are immutable. A 20-hour time slice
automatically schedules continuation using the saved state. Source-code hashes
prevent a changed recipe from silently resuming an existing experiment.

After all five epochs, the finalizer selects best full-Dev WER and CER checkpoints
(including the baseline if training regresses), merges adapters into standalone
BF16 models and reevaluates the merged weights on full Dev. It then creates
ZIPs with `model.py`, executable `setup.sh`, native decoding helper, provenance
and complete `base_model` assets. CRC and SHA checks plus inference from an
extracted ZIP under the actual setup environment gate completion. ZIPs and
comparison metrics are stored remotely; a launched job is not a completed run.
Local checkpoint and ZIP downloads were initially paused at the user's October 15 request.
`artifacts/cohere_lora/local_downloads_paused.json` prevents
`watch_cohere_lora_completion.py` from transferring files. Its status is
`artifacts/cohere_lora/download_status.json`. Checkpoints are instead backed up
directly from Modal to a private Hugging Face repository. The offline local ZIP
builder is ready for use after a later authorized download; see
[private backups and local packaging](COHERE_PRIVATE_HF_BACKUP.md).
The user subsequently authorized downloading and packaging both best models.
All five epochs completed; epoch 3 won both full-Dev metrics. See the linked
guide for the processor-layout packaging repair and final local verification.

Use the project's IPv4 wrapper and fi-bench environment:

```bash
python scripts/submission/modal_ipv4_cli.py run scripts/training/modal_cohere_lora.py --action status
```

Status is saved to `artifacts/cohere_lora/status.json`. Training events record
loss, learning rate, gradient norm, batch mixture, padding, data waiting, GPU
time, utilization and memory. `evaluations/*/*/decode_progress.json` distinguishes
baseline/evaluation work from optimizer updates. A terminal pre-training failure
may use `--action retry`; a terminal training failure with a valid checkpoint may
use detached `--action resume`. Live calls are checked to prevent duplicate
training. Automatic time slices require no manual relaunch.

The earlier local baseline achieved 18.5821% WER and 12.6495% CER on the entire
official Dev set. Its artifacts are `artifacts/cohere_local_full_dev_batched`.
Production baseline metrics use the recorded Modal inference protocol and will
be compared against identically evaluated epoch checkpoints.
