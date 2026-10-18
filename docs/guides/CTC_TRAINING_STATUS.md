# CTC experiment status

Updated 2026-10-18 15:20 IST. This is an ongoing experiment; targets are not results.

## Longer checkpoint resumes

The user lifted the GPU budget cap and requested substantially more epochs.
All three models resumed on 2026-10-18 from complete recovery states:

| Model | Recovery update | New training target | Modal logs |
| --- | ---: | --- | --- |
| 1.06M | 60,000 | Branch epoch 90 / update 185,662; approximately 61 additional epochs, at most 8 hours | [1M run](https://modal.com/apps/mlsys-conf/main/ap-6B1FZBY3iMbdOGlfoq1D2Q) |
| 2.71M | 26,413 | Epoch 78; approximately 64 additional epochs, at most 8 hours | [2M run](https://modal.com/apps/mlsys-conf/main/ap-zElSoLSlspLQecUSpvvkun) |
| 5.87M | 22,000 | Epoch 76; approximately 64 additional epochs, at most 8 hours | [5M run](https://modal.com/apps/mlsys-conf/main/ap-SsQZLb59lkLhUln0y0blsm) |

Epoch targets are subject to the eight-hour allocation limit. The native
controller continues sequential optimizer/scheduler segments inside the same
GPU container, reusing the already verified RAM feature cache. Its transition
to segment two was observed for the 2M model; it does not stop merely because
the old cosine segment has finished.

The completed 1M schedule required an explicit extension. The original v2
branch remains untouched. The new `indra_ctc_1m_fit_v3` recovery preserves
model weights, AdamW state, Python/NumPy/Torch/CUDA RNG and the exact next data
batch; CPU preparation checked a logical hash of every preserved field and
passed a real recovered-model CTC backward pass. Only recipe/batch-plan/
scheduler headers changed. Its LR starts at the old 3e-5 ending rate, warms
gradually to 1e-4 and then decays over the extended horizon. Twenty focused
tests passed, including an identical next optimizer update across the handoff.

Fresh [CPU-only HF preservation](https://modal.com/apps/mlsys-conf/main/ap-UD3OAKjmIL8Yi3I3JVHwU1)
runs until 2026-10-18 18:30 UTC, covering these GPU allocations. Newly saved
weights and recovery pointers are uploaded to the same private repository.
All old checkpoints and source snapshots remain available. Current run
metadata is in `artifacts/compact_ctc/long_resume/manifest.json`.

Last best quick Dev500 scores before this restart were 67.90% WER / 37.02%
CER for 1M, 97.25% / 92.33% for 2M and 59.79% / 40.49% for 5M. These remain
poor compact-model results; more training is not evidence that the requested
under-20% goal has been achieved. The live train/Dev curves remain decisive.

## Current measurements

Both original models resumed their exact optimizer, data cursor and random
states on 2026-10-18. Training uses the shared, verified 560.65-hour mel cache
and previously generated, filtered Cohere supervision. No second teacher
transcription pass is needed.

| Model | Parameters | WER | CER | State |
| --- | ---: | ---: | ---: | --- |
| Adapted streaming Conformer | 26,457,601 | 27.36% | 16.31% | Disjoint CPU Dev1000, INT8, 80 ms attention lookahead |
| Original causal Indra-inspired character model | 1,062,215 | 72.19% | 40.90% | Best quick Dev500 after 30 epochs |
| 1M fitting continuation | 1,062,215 | Pending | Pending | GPU allocation launched; warm start from best 1M, no augmentation/dropout |
| Native compressed 2M variant | 2,707,201 | Pending | Pending | GPU allocation launched; adapted encoder block 15 retained |
| Native compressed 5M variant | 5,873,921 | Pending | Pending | GPU allocation launched; adapted blocks 0, 7 and 15 retained |

These diagnostics select checkpoints. Final CPU packages must separately pass
frontend/cache/transcript parity, FP32-versus-INT8 accuracy selection, official
scoring on a disjoint Dev1000, and paced Dev123 latency measurement. Both
subsets belong to official Dev; neither is an unseen test population.

The completed baseline CPU package has 9.90 ms p95 chunk compute and compute
RTF 0.0611 on Modal at four ORT threads; paced speech latency is measured
separately. These are host-specific measurements. A ZIP timestamp failure was
fixed without changing the source files; the package is now saved before the
paced pass, and paced progress is checkpointed after every recording.

Recent original training GPU utilization was approximately 77–82%. New GPU
allocations include model/cache loading in their fixed deadlines. Their
sustained training throughput and utilization must be read from live metrics;
allocation alone is not utilization.

## Checkpoints and logging

Private backup repository:
<https://huggingface.co/vanshnawander/sapc2-streaming-ctc-20261018>.
CPU-only preservation began at 2026-10-17 19:48 UTC. An independent full-file
audit at 2026-10-18 04:25 UTC verified all 243 unique preserved files
(7,397,891,622 bytes) against HF LFS SHA-256 or Git blob hashes, with zero
missing or mismatched files. The new watcher captures all three variant
families, recovery pointers and immutable generations. It has an explicit
09:20 UTC deadline; a separately bounded final upload is available afterward.

The original workers write loss, gradients, learning rate, data wait and GPU
utilization to `training/events.jsonl` and `training/progress.json`, with Dev
metrics in `training/best.json`. They did not print those metrics to the Modal
console. All new workers print loss, gradients, throughput and GPU utilization
every 25 updates, and train/Dev WER/CER at evaluation intervals. The CPU backup
monitor also prints `training_metrics` every approximately 30 seconds.

New recovery checkpoints include model, optimizer, scheduler horizon/position,
Python/NumPy/Torch/CUDA RNG, source/config hashes and exact epoch/batch position.
Resume tests reproduce the next optimizer update exactly. New checkpoints are
immutable; small latest pointers identify complete generations. Training
originally overwrote the recovery/latest filenames. Generations overwritten
before preservation started cannot be reconstructed; the HF catalog does not
claim they were saved. Data, transcripts and per-record predictions are
excluded from the HF backup.

## Accuracy work and budget

The requested goal is WER and CER below 20% with CPU streaming. No compact
variant has met it yet. A native CPU diagnostic of the original 1M model gave
65.00% WER / 33.68% CER on Train128 and 67.84% / 38.26% on Dev128: it still
underfits its training probe. Its continuation tests fitting capacity without
SpecAugment/dropout and keeps human plus filtered Cohere transcript targets.
Acoustic-feature KD was disabled because the proposed teacher time alignment
failed checks on the actual model. This failure is not silently overridden.

The 2.71M and 5.87M variants retain the adapted frontend, tokenizer, CTC head
and selected encoder layers. Human/Cohere CTC and frozen-teacher CTC logit KL
use matching native vocabularies and actual returned frame grids. Their real
CPU preflights passed finite/nonzero gradients, future perturbation checks,
serialization and reachable streaming-cache parity. Train/Dev probes determine
whether fitting improves or an overfit gap appears.

The user increased the total cap to **$50**, covering this CTC experiment only.
The resource ledger is
`artifacts/compact_ctc/budget_continuation_20261018.json`. Its conservative
allocation ceiling for completed/reserved work is $40.65, with $9.35 reserved
for useful further training. Initial new GPU caps are two hours each for the
2M/5M variants and one hour for the 1M continuation, including startup.
This is a resource/time estimate, not a billing invoice. Unlaunched optional
1M acoustic-feature KD, duplicate PyTorch evaluation and full-Dev qualification
jobs were removed from the plan. Disjoint CPU Dev1000
accuracy and paced Dev123 latency remain required.

## Explicit resume commands

Run from the repository through `scripts/submission/modal_ipv4_cli.py run
--detach`. Use `scripts/training/modal_pretrained_ctc_5m.py --action resume
--variant 2m` or `--variant 5m` for a fresh, bounded native allocation. For the
1M branch use `scripts/training/modal_indra_ctc_feature_kd.py --action train
--allocation NEW_UNIQUE_TOKEN`; despite the historical filename this branch
is explicitly CTC-only. It restores full state after its first warm start.

Only launch another allocation when it fits the remaining budget. A new token
does not extend an old deadline. Active-allocation locks reject overlap; a
CPU-only expired-lock release requires the original owner and elapsed deadline.
Keep the source/config snapshots alongside recovery weights when restoring.
