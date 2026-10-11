# SAPC2 data and Modal training

## Verified source data

On 30 September 2026, scripts/data/verify_modal_data.py found all 51 files and
721,698,520,515 bytes in the research-release Modal Volume, with no partial
files. The launcher uses the SAPC2 portion only:

| Volume path | Files | Bytes | Purpose |
|---|---:|---:|---|
| SAPC2-train-dev/ | 11 | 98,684,802,673 | Challenge Train/Dev archives and manifests |
| SpeechAccessibility_Research_Release/ | 40 | 623,013,717,842 | Research release; excluded from this run |

The remote SAPC2 CSVs contain 336,075 Train rows from 875 speakers
(742.72 audio hours) and 47,929 Dev rows from 124 speakers (106.62 audio
hours). No speaker occurs in both splits. These are source manifest counts,
before transcript and duration filtering.

The CSVs are at SAPC2-train-dev/manifest/{Train,Dev}.csv. Each
audio_filepath is relative to SAPC2-train-dev, for example
processed/Train/<speaker>/<recording>.wav. Each large split tar contains
<split>/<speaker>.tar; each speaker tar contains a metadata JSON and WAVs.
A remote sample was verified as 16 kHz mono PCM16. The remote names do not
have the local _16kHz suffix. The local JSONL manifests and local Train/Dev
counts in FINETUNING.md describe a different prepared split and must not be
copied to Modal.

## Code and persistent Volumes

scripts/training/modal_train_parakeet.py has separate actions for setup checks, tiny data
preparation, complete data preparation, a bounded LoRA GPU smoke run, and
LoRA training. scripts/data/modal_training_data.py streams the two-level archives,
rejects unsafe entries, validates every extracted WAV header and speaker JSON,
and commits each speaker. Completion markers let preparation resume after an
interruption. It builds fresh manifests from the remote CSVs, verifies every
referenced WAV, holds out 20 Train speakers with ten recordings each for LoRA
validation, and chooses 200 Dev recordings for a fixed evaluation sample.
The source Train tar also contains an empty speaker archive outside the CSV;
complete preparation skips archives with no manifest rows.

| Volume | Mounted path | Contents |
|---|---|---|
| research-release | /source | Original SAPC2 archives and CSVs |
| sapc2-prepared | /prepared | Extracted audio; smoke/ separate from complete data |
| speech-parakeet-model | /models | Public parakeet-ultra checkpoint and tokenizer |
| sapc2-training-runs | /runs | Manifests, logs, adapters, optimizer/RNG checkpoints |

The staged public model file is 1,255,353,386 bytes. The training image pins
PyTorch 2.9.1, Transformers 5.16.1, PEFT 0.20.0, and its other runtime
dependencies. LoRA trains the encoder query/value projections with rank 8;
the base weights remain frozen. Main runs use one L40S GPU with two
16-recording microbatches accumulated per optimizer update, for an effective
batch size of 32. Audio files are opened concurrently within each microbatch
to avoid serialized Modal Volume reads. A 32-recording long-clip batch exceeded L40S memory during
the backward pass. The learning rate starts at 1e-4 after
50 warmup updates and follows cosine decay to 1e-5 at update 9000,
approximately one pass over the eligible Train recordings.
Heldout Train loss is measured every 100 updates, and early stopping triggers
after five evaluations without a reduction of at least 0.001 from the
patience reference. The best adapter is selected by heldout Train loss.
The fixed 200-recording Dev sample is scored before training, every 250
updates, and after training. Each update logs instantaneous and smoothed
training loss, learning rate, peak allocated GPU memory, and an estimated
finish time. A 20-hour graceful stop preserves a resumable checkpoint
before Modal's 24-hour function limit. Dev scores use the local
dual-reference quick scorer; they are not official challenge scores.

The experimental full-weight trainer in scripts/training/full_finetune_parakeet.py is not
launched by this Modal app. Its long-recording memory and runtime requirements
need a separate GPU smoke and capacity plan if the rank-8 LoRA run does not
improve heldout loss and Dev WER enough. No rank sweep is planned.

## Verification completed

- The full source Volume inventory passed scripts/data/verify_modal_data.py.
- The remote check action found both archives, both CSVs, and the staged model.
- The remote check-model action loaded the checkpoint in the pinned image,
  loaded its tokenizer, and found exactly 786,432 trainable LoRA parameters.
- The remote smoke-data action extracted two Train speakers and one Dev
  speaker, produced the tiny manifests and Dev sample, and succeeded on rerun.
- Seven local archive/manifest tests passed, including full split selection,
  resume, path traversal, duplicate members, and invalid markers.
- A remote A10 smoke run completed an optimizer update, and a remote L4
  smoke run completed and resumed a checkpoint.
- L40S batch 32 completed a forward/backward benchmark on recordings up to
  9.8 seconds, using 32.311 GB peak allocated GPU memory. The batched TDT
  loss agreed with the mean separate-recording loss within 0.2%.
- A worst-case 32-recording batch exceeded L40S memory on clips up to
  11.92 seconds. Worst-case 16-recording L40S microbatch passed at 29.145 GB
  and 1.826 seconds for forward/backward. L4 microbatch 8 passed at 15.116 GB
  and 2.288 seconds. Two L40S microbatches are about 2.5 times faster than
  four L4 microbatches for the same effective batch of 32.
- Complete remote manifests contain 284,695 eligible-length Train rows before
  tokenizer filtering, 200 heldout Train recordings, and 200 Dev recordings.
  All 200 heldout transcripts pass the 80-token training limit.
- The first L40S run was stopped at update 16 when serialized Volume reads
  made updates take about 9–10 seconds. Concurrent WAV reads preserved the
  first batches' losses and brought the first eight updates to about 1.4
  seconds each. That detached app later stopped, with a valid checkpoint at
  update 500 and a log ending at 507. No early stop was recorded, and the
  archived app logs did not provide its termination reason.
- On 3 October 2026 the same run, `lora_l40s_b32_parallel`, resumed from
  update 500 on a confirmed NVIDIA L40S in
  [ap-a555YrGn4pV4EwTNeUOcP6](https://modal.com/apps/mlsys-conf/main/ap-a555YrGn4pV4EwTNeUOcP6).
  Adapter tensors were finite, and all 96 adapter parameters had optimizer
  state. Resume restored the optimizer, RNG, and sample cursor (16,000).
  Seven log entries beyond the saved checkpoint were archived before
  appending resumed updates, preventing duplicate steps in the learning log.
- Initial heldout Train loss was 1.25367; update 500 reduced it to 0.70034,
  with zero failed validation checks. Quick Dev WER on the fixed 200
  recordings improved from 24.47% to 20.29%. These are sample metrics using
  the quick evaluator, not the official leaderboard score.
- The first resumed validation at update 600 improved heldout loss further
  to 0.66080, with zero failed validation checks and finite gradients.
  The observed ETA after that evaluation was about 4.5 more hours to update
  9000; it is an estimate and training may finish sooner by early stopping.
  Heldout validation remains every 100 updates and Dev-200 evaluation every
  250 updates. The local download/package watcher was restarted on 3 October.

Complete CPU preparation finished. A remote check on 2 October 2026 verified
the complete manifests and reported main_prepared=true.

## Commands from this repository

Use the fi-bench Modal CLI:

    MODAL=/home/vanshnawander/miniconda3/envs/fi-bench/bin/modal

    # Completed checks, safe to repeat:
    $MODAL run scripts/training/modal_train_parakeet.py --action check
    $MODAL run scripts/training/modal_train_parakeet.py --action check-model
    $MODAL run scripts/training/modal_train_parakeet.py --action smoke-data

    # Complete data is prepared; no new prepare run is needed.

The environment flag registers GPU functions only for these commands:

    SAPC_MODAL_REGISTER_GPU=1 SAPC_MODAL_GPU_TYPE=L40S $MODAL run scripts/training/modal_train_parakeet.py --action benchmark-batch --batch-size 16 --longest

Rebuild the already extracted data manifests if the validation or Dev sample
policy changes. This scans the prepared audio and CSVs, without re-extracting
the archives:

    $MODAL run scripts/training/modal_train_parakeet.py --action rebuild-manifests

Start or resume the named L40S run with:

    SAPC_MODAL_REGISTER_GPU=1 SAPC_MODAL_GPU_TYPE=L40S $MODAL run --detach scripts/training/modal_train_parakeet.py --action train-lora --steps 9000 --run-name lora_l40s_b32_parallel
    SAPC_MODAL_REGISTER_GPU=1 SAPC_MODAL_GPU_TYPE=L40S $MODAL run --detach scripts/training/modal_train_parakeet.py --action train-lora --steps 9000 --run-name lora_l40s_b32_parallel --resume

--steps is the total target optimizer update. The resume command continues
from the last checkpoint to update 9000. Reuse the same run name and
prepared manifests when resuming. The trainer rejects changes to key
hyperparameters or manifest hashes. It commits model, optimizer, sample
cursor, and RNG state to the runs Volume at each evaluation checkpoint.
--run-name must be a single path component.

When the run finishes and writes comparison.json, download its best adapter,
check the 200-recording Dev result, and build the self-contained Track 1 ZIP:

    /home/vanshnawander/miniconda3/envs/fi-bench/bin/python scripts/submission/finalize_modal_track1.py --run-name lora_l40s_b32_parallel

The adapter and run metrics go to finetuning_runs/lora_l40s_b32_parallel/ locally; the
submission package goes to artifacts/lora_l40s_b32_parallel_track1.zip. The script
refuses to package an unfinished run or a run with fewer than 200 validation
or final Dev recordings. Its ZIP includes model.py, setup.sh, base weights,
and the downloaded adapter.

An independent local watcher (`scripts/monitoring/watch_modal_training.py`) is active. It polls
the runs Volume for `comparison.json` every five minutes, then invokes the
same finalizer. Its status is in
`artifacts/lora_l40s_b32_parallel_watch_status.json` and its log is in
`artifacts/lora_l40s_b32_parallel_watch.log`. The Modal run itself is detached;
the watcher is a separate local process.
