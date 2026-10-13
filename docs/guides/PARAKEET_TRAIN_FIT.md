# Parakeet Ultra full training for Track 1

This experiment runs alongside Moonshine, using a separate Modal app and run
directory. Track 1 decodes whole utterances with greedy TDT and encoder-derived
stopping. It does not use streaming windows or a user token cap.

## Starting weights and data

Start from the previous full-weight step 300, itself initialized from merged
LoRA step 4600. The weight SHA-256 must be
`8fecc6e7ecb091809992db111ef1fe6ee24e92fda373473978819b11fd5d0472`.
That checkpoint scored 14.9645% WER and 10.0024% CER on all 47,929 Dev records
with competition normalization and SCTK. This is an earlier measurement, not
the result of the new training run.

The audit retokenizes the broad Train manifest for Parakeet, excludes the 20
held-out Train speakers, and retains 0.5–60 second examples with 1–511 targets.
It never truncates waveforms or transcripts. Exclusions and cache hashes are
recorded in the remote `data/report.json`. TDT targets do not include EOS.

## Optimizers and full training

Run matched 40-update AdamW and SOAP pilots from identical starting weights and
sample order. SOAP is a Shampoo-based gradient covariance preconditioner; it is
not an exact Hessian or KFAC implementation. It handles non-embedding matrices,
with factors bounded to 1024 dimensions and refresh every 25 updates. Remaining
parameters use AdamW. SOAP's first matrix step initializes its preconditioner.

Prefer SOAP when its fixed Train-probe loss is within 3% of the best eligible
pilot, Dev CER is within one absolute percentage point of baseline, and held-out
loss is within 3% of baseline. Otherwise select the lowest Train-probe loss from
the eligible pilots. The comparison is provisional; 40 steps cannot establish
which optimizer will converge to the best final WER/CER.

- L40S; all model weights trainable, including normalization affine parameters.
- FP32 weights and optimizer states, BF16 autocast, gradient checkpointing.
- Stable inherited Parakeet recipe: zero encoder dropout and frozen BatchNorm
  running statistics. BatchNorm affine weights remain trainable.
- Peak learning rate 5e-6; warmup, cosine floor 5%, gradient clipping at 1,
  matrix weight decay 1e-4, no decay on vectors.
- At most 32 examples per microbatch, four accumulated microbatches per update.
  Batch size also respects padded audio, encoder attention, and TDT lattice
  bounds. Shuffled broad duration bins mix across updates throughout an epoch.
- Initial cap: eight complete eligible-Train epochs. Dev never stops training.
  Four stagnant fixed Train-probe evaluations halve the LR scale, to a minimum
  of 0.125. Whole-Train loss is measured at the final epoch only; the aspiration is
  mean record-normalized TDT NLL <= 0.03. Reaching it is not guaranteed.
  The former two-epoch exhaustive cadence was removed on 2026-10-13 because
  each pass scans 325,307 recordings (25,122 bounded microbatches) without
  training updates. Routine sampled monitoring is unchanged; it cannot certify
  that the full-Train target has been reached.

Native TDT mean loss averages each recording's negative log transcript
probability divided by its target length. Accumulation therefore weights each
microbatch by its record count, not by token count. This differs from Moonshine
cross entropy. Joint logits are recomputed in 16-frame chunks, retaining reduced
blank/label/duration probabilities. The batched analytic DP backward avoids
keeping a large Python autograd graph. Independent path enumeration and numerical
finite differences test its values and derivatives, including padded records.
Each GPU process compares loss and joint
gradients against native Transformers TDT on two real recordings before training.

## Evaluation and recovery

Main training evaluates a fixed Train probe of 512, 200 held-out Train examples,
and a speaker-balanced Dev sample of 500 every 250 updates and at epoch ends.
Pilots use Dev200. These are quick normalized dual-reference metrics; full Dev
with official SCTK is required before replacing a submission.

Keep the union of the best five WER and best five CER checkpoints, best Train
probe weights, and latest full weights with processor/tokenizer configuration.
Do not delete previously qualifying weights during the run. Two trainer state
generations preserve model, optimizer, schedule, RNG, and exact sampler position.
Twenty-one-hour slices automatically chain the next GPU call. Logs report ETA
including observed evaluation overhead; future whole-Train loss passes can add
time. Smoke tests exercise a committed interruption and restore for both methods.

Remote root: `/runs/experiments/parakeet_ultra_refinement_v1` on
`sapc2-training-runs`. Local audit and launch records:
`artifacts/parakeet_refinement/`.

```bash
conda run --no-capture-output -n fi-bench modal run --detach \
  scripts/training/modal_parakeet_refinement.py --action launch \
  --pilot-steps 40 --max-epochs 8
```

The durable launch record prevents accidentally starting duplicate full runs.
Use `--action status` to read committed results without allocating a GPU.

## Launch evidence, October 11

- App: https://modal.com/apps/mlsys-conf/main/ap-ew11irGUy1ojLb9bS3y6KB
- Full training call: `fc-01M4NHJY2ASPTCFSZ5MJQT7T6V`; optimizer SOAP.
- 627,008,134 parameters, all trainable; 325,307 eligible Train recordings.
- Eight epochs plan 50,238 optimizer updates; 500 fixed Dev records in main training.
- Native/reduced GPU loss: 0.0109916320 / 0.0109916292; joint-gradient relative
  error 0.267% under BF16. Both optimizers restored a committed interruption and
  completed four updates with Dev200 scoring.

| 40-step pilot | Initial Train probe NLL | Final Train probe NLL | Final Dev200 WER | Final Dev200 CER |
| --- | ---: | ---: | ---: | ---: |
| AdamW | 0.546155 | 0.542678 | 16.9241% | 11.3228% |
| SOAP | 0.546280 | 0.543155 | 16.9928% | 11.3363% |

Small GPU numerical differences appeared in the separate baseline evaluations;
both used the same verified source weights and fixed examples. SOAP passed the
guardrails and was within 0.1% of AdamW's final Train loss, so it was selected
under the requested preference. The short pilot does not demonstrate superior
final minima or final Dev accuracy. Peak SOAP GPU allocation was 19.26 GB.

Live stdout is in `artifacts/parakeet_refinement/training_live_v2.log`; the launch
record is `artifacts/parakeet_refinement/launch.json`. Main-training baselines
and subsequent evaluations are separate from these pilot measurements.

References: [SOAP paper](https://arxiv.org/abs/2409.11321),
[pinned Transformers TDT loss](https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/loss/loss_tdt.py).

## FP32 continuation, October 11 evening

The BF16 run produced large pre-clipping gradient norms and initially worsened
the fixed Train probe. At update 1500 its Dev500 WER was 15.3523% and CER
10.2674%, versus the initial 15.0851% / 10.1341%. These are quick sample metrics,
not full-Dev official scores. Train-probe NLL remained above the BF16 baseline.

A separate GPU diagnostic used identical update-1500 weights and two real
recordings. Native FP32 TDT NLL was 0.01329239 with gradient norm 0.81264;
native BF16 NLL was 0.01912691 with norm 220.98036. Full native/optimized FP32
gradient relative error was 0.3816%. The original short head-gradient check
alone did not expose this precision sensitivity.

Four FP32 updates restored the actual SOAP and AdamW moments and used unchanged
production batches. A fixed 64-record probe fell from 0.777215 to 0.776306;
peak allocated VRAM was 18.84 GB. One longer-batch pre-clipping norm was still
124212.5: FP32 does **not** eliminate every outlier. Global clipping at 1 and
nonfinite checks remain required. This is a correctness/precision correction,
not proof that SOAP or FP32 gives better final Dev accuracy.

The original Parakeet app was stopped, and the latest committed update **1600**
was restored into `training/full_fit_fp32_v3/soap`. Weights, optimizer moments,
epoch, sampler offset, RNG, LR scale and checkpoint rankings were preserved.
Uncommitted updates after 1600 may be replayed. The old run remains available;
Moonshine was not interrupted. Fixed-probe comparisons get a separate FP32
reference in `precision_baseline.json`, since BF16 and FP32 NLL differ.

- Active app: https://modal.com/apps/mlsys-conf/main/ap-w0B6MuLIfmp9XTfQqRparu
- Call: `fc-01M4NW1KMEM4EJ7F9MS5MD2BNS`
- Local resume evidence: `artifacts/parakeet_refinement/resume-fp32.json`
- Live log: `artifacts/parakeet_refinement/training_fp32_live.log`
- Diagnostics: `diagnose.json`, `diagnose_bf16.json`, `precision-smoke.json`
  under `artifacts/parakeet_refinement/`.

All 627M parameters remain trainable. Dev evaluation stays every 250 updates
and epoch end; eight epochs / 50,238 total updates and no Dev early stopping
remain configured. Inspect current ETA and fixed-probe loss rather than
extrapolating from the four-update smoke.
