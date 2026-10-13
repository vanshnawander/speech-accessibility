# Parakeet schedule, reliability, and resume audit

## Evaluation cost correction, later on October 13

The two-epoch full-Train loss cadence was too expensive: 325,307 recordings
require 25,122 bounded microbatches without optimizer updates. At inspection,
epoch-2 progress had reached 17,900 batches / 231,081 recordings. The exact TDT
forward alignment and audio preparation add overhead; this was an exhaustive
Train scan, not just the fixed Dev500 evaluation.

The worker now reserves exhaustive Train loss for the final epoch. Fixed
Train512/heldout200 NLL and Dev500 WER/CER retain their 250-update cadence and
epoch-end checks. This operational policy is recorded separately in
`evaluation_policy.json`, preserving immutable learning configuration and all
optimizer/scheduler state. Earlier partial epoch-2 evidence is retained but
is no longer resumed during intermediate training epochs. Sampled loss does
not certify the full-Train target of 0.03.

Before replacing the evaluator, a new CPU audit confirmed durable step 12565,
epoch 2, offset 0, and finite model/optimizer tensors. Thirteen CPU regression
tests passed, including the final-only cadence and exact loss/resume checks.
The sections below describe the earlier step-12500 resume chronologically.

Replacement app `ap-u3gvc80YISjRfwIT3jJjgD` restored step 12565 on one L40S
and logged actual training update 12570 at 5.756 seconds/update, loss 0.309664,
LR `2.1555760401067067e-6`. Live verification is recorded in
`artifacts/parakeet_refinement/eval_cost_resume_verification_20261013.json`.

## Decision

Resume from the audited step-12500 FP32 trainer checkpoint on one L40S.
Training still shows improvement on the fixed Dev500 sample: best WER is
14.0894% at step 12000; best CER is 9.4465% at step 11250. Held-out NLL
decreased from 0.369316 at step 9500 to 0.343668 at step 12565. Recent Dev
scores fluctuate, and these are quick sample scores rather than official
full-Dev results. The best saved checkpoints are preserved independently of
the current training weights.

The old app had zero active tasks and no completed result. It was closed before
resuming to prevent delayed inputs from creating duplicate workers. The exact
provider-side stop reason could not be confirmed: fetching the old call result
timed out, and the retrieved app log did not provide a failure body.

## Schedule verified against actual saved state

The audit loaded the full trainer on CPU. All model and optimizer tensors were
finite, configuration matched the checkpoint, and both trainer generations
were present. The last 100 durable update LRs matched the schedule exactly;
SOAP and AdamW parameter-group LRs matched the saved update.

| Control | Actual setting and verification |
| --- | --- |
| Warmup | First 100 updates; continues from the restored global step |
| Cosine decay | Across 50,238 planned updates, to 5% of peak LR |
| Configured peak LR | `5e-6` |
| Restored LR multiplier | `0.5`; effective peak `2.5e-6` |
| Saved step-12500 LR | `2.1592359853813313e-6` in both optimizers |
| Plateau LR adjustment | Halve multiplier after each four unsuccessful fixed Train-probe evaluations; minimum multiplier `0.125` |
| Improvement tolerance | Train-probe NLL must improve by more than `1e-4` |
| Optimizers | SOAP for eligible matrices; fused AdamW for the remaining parameters |
| Optimizer coverage | Runtime check requires every trainable parameter exactly once |
| Betas | `(0.9, 0.98)` |
| Weight decay | `1e-4` for matrices; zero for vectors/scalars |
| SOAP | Preconditioner refresh every 25 updates; maximum factor dimension 1024 |
| Gradient clipping | Norm limit 1.0, with nonfinite gradients raising an error |
| Loss weighting | Mean target-normalized per-record TDT NLL; accumulation weighted by record count |
| Batching | Maximum 32 per microbatch, four accumulated microbatches, duration/attention/joint-memory bounds |
| Precision | FP32 training retained; BF16 training previously had unstable gradients |
| Recomputation | Encoder and joint activation checkpointing enabled for training |
| BN/dropout | BN running statistics frozen; encoder dropout disabled; affine weights remain trainable |
| Evaluation | Fixed Dev500 plus Train-probe 512 and held-out 200 every 250 updates and epoch boundaries |
| Dev early stopping | Disabled intentionally; Dev ranks saved checkpoints |
| Other completion gates | Eight-epoch cap or full-Train mean normalized NLL target `0.03` |
| Model-weight EMA | Not enabled; optimizer moving averages are not model-weight EMA |
| Resume | Model, optimizer moments/preconditioners, epoch, sampler offset, CPU/CUDA RNG, LR multiplier restored |

Source evidence: `artifacts/parakeet_refinement/controls-audit.json`.
One incomplete log-tail record was reported separately; the worker preserves
interrupted tails and resumes from the durable checkpoint. The latest training
event/evaluation was step 12565, but the durable trainer was step 12500, so 65
updates must be replayed.

## Reliability fixes before resume

The old epoch-boundary code evaluated all 325,307 eligible Train records before
saving that epoch's trainer. The time-slice limit was checked only after the
entire pass. A long evaluation could therefore overrun the GPU limit and lose
unsaved updates even when training itself was healthy.

The revised worker:

- Commits the full trainer at the epoch boundary before the long loss pass.
- Saves loss-pass weighted sums, record/batch counts, model step, and sampler
  plan hash every 100 batches and at a controlled interruption.
- Resumes only against the same frozen checkpoint and identical sample plan.
- Enforces a deadline with 30 minutes reserved for cleanup/checkpoint work;
  continues unfinished evaluation through the existing time-slice mechanism.
- Handles an interrupted final-epoch loss pass as well as intermediate epochs.
- Skips alignment backward/posterior calculations during no-gradient loss
  evaluation. Training's exact loss and derivatives are unchanged.
- Restricts the training function to one container per app to avoid overlapping
  automatic continuations.

Twelve targeted CPU tests passed, including independent TDT path enumeration
and finite-difference gradients, forward-only loss equivalence, interrupted
loss-pass sample coverage/weighting, mixed-duration batching, cosine endpoints,
and SOAP optimizer restoration.

## Submission files

Packaging and downloads use CPU only. The best WER and best CER models are
separate checkpoints (12000 and 11250). After local integrity checks, their
ready filenames and all older Moonshine/Parakeet archives are listed in
[SUBMISSIONS.md](../../SUBMISSIONS.md). Incomplete downloads are identified
separately and are not presented as ready submissions.

The resumed worker may spend time on the required full-Train loss pass after
replaying the final 65 updates. Its batch progress is logged even while the
optimizer step remains at the epoch boundary; this is evaluation activity.

Resume confirmed: app `ap-YlSK0FZnaLTTmsq6ccTSwo` has one active L40S
container. Startup restored step 12500, native/reduced TDT gradient relative
error was `4.6689e-6`, and update 12510 had finite loss/gradients and LR
`2.1587141317370477e-6`. Evidence is
`artifacts/parakeet_refinement/resume_verification_20261013.json`.

Both improved ZIPs are now downloaded and verified. `SUBMISSIONS.md` indexes
34 local archive paths (23 unique physical files), plus eight clearly separated
incomplete downloads. Legacy archives have their integrity/provenance status
shown rather than being treated as current recommended submissions.
