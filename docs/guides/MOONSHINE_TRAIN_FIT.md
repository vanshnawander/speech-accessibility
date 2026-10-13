# Moonshine full-weight Train fitting

This experiment continues the **Streaming Medium step-6500 full-weight checkpoint**.
Every model parameter remains trainable. The aim is to establish how closely the
model can fit Train, while preserving checkpoints that generalize best to Dev.
Low teacher-forced loss alone does not establish good autoregressive recognition.

## Data and batches

The source is `/runs/main/full_finetuning_data/train.jsonl`, with complete recordings
from 0.5 to 60 seconds and at most 512 target tokens including EOS. Longer examples
are excluded and counted; audio and transcripts are never truncated to meet these
limits. Speakers in `/runs/main/finetuning_data/validation.jsonl` are excluded from
Train. The audit checks checkpoint and manifest hashes, duplicate Train IDs,
tokenization, representative audio paths, and waveform durations. Exact accepted
counts and exclusions are recorded under `moonshine_refinement_v1/data/report.json`.
The October 11 Modal audit accepted **325,307** Train records: 36,505 up to
3 seconds, 200,595 from 3 to 8 seconds, 72,596 from 8 to 20 seconds, and
15,611 from 20 to 60 seconds. It excluded 7,591 held-out-speaker records and
1,739 records outside the duration bounds.

Each epoch visits every accepted Train record once. Microbatches contain shuffled
examples within broad duration ranges (0.5–3, 3–8, 8–20, 20–60 seconds).
Each optimizer update accumulates up to four microbatches drawn uniformly from
the remaining microbatches. This mixes ranges and spreads scarce short-duration
batches across the epoch; some updates can contain only one range. Forcing every
range into every update exhausted short recordings early in the original pilot;
that pilot pipeline was stopped before full training and replaced by sampler v2.
Limits are 96 examples per microbatch, 768 padded audio seconds,
and `examples * longest_duration_seconds² <= 9000`. Effective batch size varies
with duration; it is not always 384 examples. Loss and accumulated gradients are
weighted by the count of valid target tokens, including EOS.

## Optimization

Two paired pilots start from the same step-6500 weights and Train subset:

* AdamW, betas `(0.9, 0.98)`, matrix weight decay `1e-4`.
* SOAP on hidden matrices, with factors bounded to dimension 1024 and basis
  refresh every 25 updates. Embeddings, output head, convolution weights,
  normalization weights and biases still train using AdamW.

[SOAP](https://github.com/nikhilvyas/SOAP) uses Kronecker gradient-covariance
preconditioning; it is not exact Fisher K-FAC. The pinned upstream optimizer is
vendored with its license and provenance under `external/soap_optimizer`.
Its first matrix update initializes the preconditioner without changing those
matrix weights; the pilot includes that startup cost.

Unbounded [K-FAC](https://github.com/gpauloski/kfac-pytorch) is not a drop-in choice
for this model: the 32768-token output head alone needs about 4.3 GB for its two
FP32 covariance factors, before inverses and other layers. Masked, variable-length
speech also requires careful Fisher accumulation. SOAP is a bounded alternative
to test empirically, with AdamW as the comparison.

The pilot chooses the lowest fixed Train-probe NLL among candidates meeting Dev
CER and held-out-loss guardrails, when available. This is a provisional choice
from a short test, not evidence that either optimizer is globally optimal.
The full run starts again from step 6500 with the selected optimizer.

Training uses FP32 parameters/optimizer state, BF16 forward/backward autocast,
gradient clipping at norm 1, 100-update warmup, and cosine LR decay from `1e-5`
to a 5% floor. Four Train-probe evaluations without improvement halve the LR
multiplier, down to 0.125. **Dev plateau does not stop training.**

## Fit and validation evidence

* Log every update: token NLL, LR, gradient norm, batch size, audio length mix,
  padding efficiency, update time, ETA, and GPU peak/reserved memory.
* Every 250 updates and each epoch boundary: fixed 512-record Train-probe NLL,
  held-out Train loss, and speaker-balanced **Dev500 WER/CER**.
* Pilots and interruption smoke tests use Dev200, with evaluations every 20 updates.
* Every two full epochs: a fixed-weight loss pass over **every accepted Train
  record**, rather than treating online losses from changing weights as full-set NLL.

The aspiration is full Train token NLL <= 0.03. It is not a promised reachable
minimum: annotation inconsistency and architecture limits can prevent it.
The initial run has an eight-epoch budget, with resumable 21-hour slices.
An epoch cap remains explicit even when Train has not reached the target.

WER/CER during training use quick dual-reference edit distances on final
20-second-window transcripts. They are not official SCTK scores or streaming
latency measurements. Best checkpoints must later be scored on the full Dev set
using the competition inference protocol, including CPU TTFT/TTLT.

## Checkpoints and recovery

Volume `sapc2-training-runs`, root `/runs/experiments/moonshine_refinement_v1`:

* `data/`: audited immutable token cache and metadata.
* `pilots/`: separate optimizer smoke tests and paired pilots.
* `training/full_fit_v2/<optimizer>/`: full training logs and checkpoints.
* `launch_v2.json`: pilot evidence, selected optimizer, full training call ID.

Each run retains two complete trainer generations containing model, optimizer,
RNG, sampler position, schedule progress, and checkpoint rankings. Full trainer
state is committed every 100 updates and at evaluation/slice boundaries.
`best_train_fit/` holds the lowest Train-probe-loss weights; the five highest
ranked Dev CER checkpoints include the protected original checkpoint when it
remains competitive. `last_weights/` is written at slice completion. Existing
submission ZIPs remain separate from this experiment.
Previously qualifying Dev snapshots also remain on disk during training so that
an older recoverable trainer generation never points to deleted model files.

The original live worker ranks CER only. A separate CPU watcher,
`scripts/submission/modal_retain_moonshine_wer.py`, retains future best-WER
weights from exact matching durable trainer generations in
`retained_wer_models/`, without restarting or changing the running GPU worker.
Historical evaluated weights absent from both generations cannot be recovered.

Candidate packaging selects the union of the best five available WER and CER
checkpoints, with complete weights and the existing fixed CPU inference/setup
code. Snapshot reports explicitly list evaluations whose weights were absent.
The evening snapshot is under
`artifacts/moonshine_refinement/submissions/20261011_evening/`; the earlier
snapshot remains under `20261011/`. Every archive has member SHA-256 hashes and
CPU streaming contract results in its `report.json`. Competition-image and
one-record official SCTK checks are separate functional evidence, not full-Dev
streaming quality measurements. The hosted blank score/getcwd issue remains
unconfirmed without its scoring stdout/output files.

The displayed ETA extrapolates observed update and evaluation overhead. It is
revised during the run and initially excludes the cost of future full-Train
loss passes, which have not yet been measured.

## Commands

From the repository root, using `fi-bench`:

```bash
conda run --no-capture-output -n fi-bench modal run scripts/training/modal_moonshine_refinement.py --action audit
conda run --no-capture-output -n fi-bench modal run --detach scripts/training/modal_moonshine_refinement.py --action smoke
conda run --no-capture-output -n fi-bench modal run --detach scripts/training/modal_moonshine_refinement.py --action launch --pilot-steps 40 --max-epochs 8
conda run --no-capture-output -n fi-bench modal run scripts/training/modal_moonshine_refinement.py --action status
```

Launch performs the audit, completes any outstanding GPU recovery smoke tests,
runs paired GPU pilots, then spawns full training on an **L40S**. Time slices spawn their next
slice automatically after committing the resumable state. Detached Modal apps
continue when the local terminal closes. Repeating a completed smoke/pilot reuses
its recorded result. Launch checks that both GPU recovery smoke tests completed
and reuses an existing launch record rather than spawning another full run.

[Modal restarts preempted Functions on the same input](https://modal.com/docs/guide/preemption).
The worker restores the latest committed trainer state on that restart, losing
at most the updates since the last durable checkpoint. Explicit user cancellation
does not trigger the worker's time-slice continuation.

Local evidence is written under `artifacts/moonshine_refinement/`.

## October 11 launch evidence

The active detached app is
[ap-N1fJr8qpL1hs4wRTTTpVne](https://modal.com/apps/mlsys-conf/main/ap-N1fJr8qpL1hs4wRTTTpVne).
Full training call: `fc-01M4MXXMKM91AJ7NM3CZZG719B`.
The L40S worker confirmed all **265,898,113 parameters** trainable.
Sampler v2 passed both GPU interruption/recovery tests and six local tests.

Paired 40-update pilots used the same 4,096 Train records and Dev200:

| Measurement | Starting weights | AdamW at 40 | SOAP at 40 |
| --- | ---: | ---: | ---: |
| Fixed Train512 token NLL | 0.306390 | 0.261114 | 0.263144 |
| Dev200 WER | 19.864% | 21.375% | 20.218% |
| Dev200 CER | 13.322% | 13.973% | 13.346% |

**AdamW was selected for the explicit Train-fitting goal** because it achieved
the lower fixed Train-probe NLL and met the stated CER/held-out-loss guardrails.
Its best pilot Dev checkpoint was update 20 (19.673% WER, 13.109% CER), which
is retained separately from its lowest-Train-loss update 40. This short pilot
does not prove optimal hyperparameters or full-set overfitting.

The full run starts afresh from step 6500 with the chosen optimizer, not the
4,096-record pilot weights. It has **18,244 updates across eight epochs**.
Its speaker-balanced Dev500 baseline is **16.999% WER / 11.728% CER**, with one
empty output. This is a different sample from Dev200 and must not be compared
as a direct improvement over the pilot scores. All official Dev manifest speaker
fields match the parent directory of their audio paths (47,929 records checked).

The first ten full-run updates had finite loss and gradients. Their update-only
ETA was approximately 18 hours; future Dev scoring and whole-Train loss passes
add time. This is a running experiment, not an achieved Train-loss minimum.
See `artifacts/moonshine_refinement/training_live.log` and the status command
for current progress. Qualified checkpoint files remain on the runs volume.
