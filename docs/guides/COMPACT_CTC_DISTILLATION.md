# Compact Conformer-CTC for low-latency Track 2 ASR

See [current training status, checkpoint backups and budget](CTC_TRAINING_STATUS.md)
for the latest runs. The sections below also retain earlier experiment designs;
their planned work must not be read as completed training or measured accuracy.

This experiment targets CPU streaming, using the already-trained Cohere model
as an offline teacher. The initial comparison has a four-GPU-hour ceiling,
including the completed integration pilot. Training data and model weights stay
on the existing Modal volumes. This document distinguishes measured engineering
results from ASR results that require completed training and evaluation.

## $30 pretrained accuracy experiment (in progress)

See [Indra OCR source review and applied CPU/batching ideas](INDRA_OCR_ASR_NOTES.md)
for the subsequent user-requested reference, pinned graph inspection, and
measured ONNX preflight. The teacher pass completed 259,522 recordings and
248,881 passed the auxiliary-target gate; the remaining records use gold labels.

The user subsequently authorized $30 for this Conformer-CTC experiment alone,
excluding concurrent Moonshine work. The scratch student's early Dev100 CPU
streaming score was 99.85% WER / 91.45% CER, so it did not establish usable ASR.
Its last recovered checkpoint was update 6,200; the four-arm comparison did
not finish. No converged small-model result is claimed.

The accuracy path is implemented in `modal_pretrained_ctc.py`,
`pretrained_ctc_worker.py`, `pretrained_ctc_stream.py`, and
`pretrained_ctc_cpu_worker.py`. It starts from NVIDIA's
[`stt_en_fastconformer_hybrid_medium_streaming_80ms`](https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_medium_streaming_80ms),
revision `4207369a331fbeb613ec686cba970c2f76f8c30d` (CC BY 4.0).
The encoder weights and CTC head are retained exactly; removing the RNNT head
leaves 26,457,601 parameters. Despite the name, the serialized attention
context is `[70,13]`. Adaptation explicitly trains `[70,0]` and `[70,1]` with
equal probability, corresponding to zero/80 ms added attention lookahead.
This is not the full end-to-end latency.

The 80-mel frontend has a 25 ms window, 10 ms hop and no utterance-wide
normalization. Incremental centered STFT waits for real samples, withholds
unavailable frames and prunes audio history. Its outputs matched the complete
frontend. Cached CTC decoding matched NeMo's native implementation on nine
cases (three recordings at each of three contexts). Before adaptation, actual
Dev100 CPU streaming WER/CER was 67.25%/45.79% at zero lookahead and
82.71%/69.16% at 80 ms. These are diagnostic baselines, not acceptable outcomes.

The audited pretrained-tokenizer manifest contains 279,349 recordings,
560.65 hours and 855 speakers. It excludes 48,656 records containing symbols
the original SentencePiece vocabulary cannot represent; no audio or label is
truncated to fit CTC. Dev speakers are excluded. Human targets remain on every
record. Verified merged epoch-3 Cohere transcripts add a weight-0.2 CTC loss
when nonempty, uncapped, alignable and within 30% CER of the human label.
Teacher coverage is recorded explicitly when the labeling time cap expires.

Training uses BF16 compute, FP32 CTC/parameters, fused AdamW, gradient clipping,
the original online augmentation, mixed durations and eight planned epochs,
bounded by a 100-minute soft / two-hour hard training limit after the
user requested training both this model and a separate approximately 1M student.
The LR warms for 300 updates then cosine-decays from 2e-4 over the actual plan.
Recovery preserves optimizer, cursor and all RNG states. The GPU integration
pilot passed four updates, including long audio. Real backward benchmarks also
exercised Cohere auxiliary targets. Initial WAV-backed batches achieved only
7–8% average GPU utilization despite good kernel throughput, identifying an
input bottleneck. A separate CPU job now stages deterministic float16 mel
features; the complete approximately 32 GB feature cache fits in training RAM.
Batch sizes are re-benchmarked with that cache before training: 96/192/384
records with duration-ratio and padded-time limits. Each candidate runs for
25 seconds after warm-up, measures real backward passes and gradient clipping,
and reports useful audio per wall second, data waits and peak memory. OOM
candidates are rejected. The controller refuses full training unless a
candidate reaches at least 60% sustained NVML utilization; that is a minimum
gate rather than a claim of full utilization. It selects the fastest eligible
policy by useful throughput. NVML sampling
includes loading, evaluation and checkpoint gaps; allocation is not utilization.

The bounded pipeline permits one L40S teacher function for at most one hour,
one main L40S training function for at most two hours (soft stop at 100 minutes),
short GPU checks and CPU preparation/evaluation. CPU/RAM hard limits and no
automatic GPU continuations constrain cost. The shared continuation ledger reserves $10 for prior
work, at most $8.50 for this model, $9.50 for the 1M experiment and $2
unallocated. This is a conservative
resource/time estimate, not an invoice. A failed Modal dependency deployment
was stopped before student training and archived before the corrected launch.

Checkpoint/context selection uses a quick Dev500 diagnostic. The final exact
submission wrapper uses 100 ms CPU audio chunks, official SCTK scoring on a
disjoint Dev1000, thread-count benchmarking, and paced official Dev123 latency.
The model package and report are saved beneath
`pretrained_medium/evaluation/` on `sapc2-training-runs`. Actual accuracy,
latency and completion must be read from that report before claiming success.

A separate `--action optimize-cpu` CPU-only action is prepared for the exported
trained checkpoint. It checks ONNX/native-cache, frontend and transcript parity,
then compares FP32 and MatMul-only INT8 using the same Dev500 selection set.
INT8 is eligible only within 0.5 WER and 0.3 CER percentage points of FP32;
the fastest eligible backend is scored on the disjoint Dev1000 and paced
Dev123. It creates an exact standalone submission package with only NumPy,
ONNX Runtime, SentencePiece and threadpoolctl dependencies. This action has
not run on a trained checkpoint yet. Its hard two-hour CPU cap (four cores,
16 GiB) adds at most about $0.64 at the recorded rates, within the remaining
$15 resource estimate. No GPU is allocated for export, quantization or scoring.

## What the article actually establishes

[Simon Edwardsson's article](https://simedw.com/2026/01/31/ear-pronunication-via-ctc/)
describes a Conformer encoder with a CTC head for Mandarin pronunciation
assessment. Each pinyin syllable and tone is a separate output token. Training
uses approximately 300 hours from AISHELL-1 and Primewords with SpecAugment.
The author compares 75M, 35M and 9M models; the smallest reports 5.27% token
error and 98.29% tone accuracy. INT8 reduces its reported FP32 footprint from
37 MB to approximately 11 MB, for browser deployment.

Viterbi forced alignment and filtering blank-dominated scoring frames support
pronunciation feedback; these are downstream scoring operations. The post
does not describe knowledge distillation, a streaming cache, causal attention,
the exact layer configurations, optimizer, or a complete reproducible training
recipe. Its demo does not establish those missing details. The new architecture
here is our implementation, rather than a recovered copy of the author's code.
Mandarin token error and tone accuracy cannot predict SAPC2 English WER.

CTC is useful for direct, inexpensive decoding, but does not guarantee that a
model faithfully reports every atypical pronunciation or avoids language bias.
Those behaviors need evaluation on the target population.

## Why this fits the repository

The competition interface and scorer are authoritative:

- [Track 2 contract](../../SAPC-template/track2_starting_kit/README.md): CPU only,
  16 kHz mono, 100 ms chunks and five streaming methods.
- [Official decoder](../../SAPC-template/track2_starting_kit/local_decode.py):
  separate unpaced accuracy and paced latency passes.
- [Official scoring](../../SAPC-template/utils/evaluate.py): SCTK, normalized
  dual references, and clipped minimum-of-two-reference WER/CER.
- [Official latency](../../SAPC-template/utils/compute_latency.py): first text,
  first stable word and final-visible latency, using MFA speech start.

The existing Moonshine wrapper refreshes a growing-window hypothesis every two
seconds. Its measured ASR accuracy is a useful baseline, but that scheduling
introduces substantial partial-output delay. The compact model processes every
incoming chunk with bounded state. A Conformer is not automatically streaming;
causality has to cover its frontend, normalization, attention and convolutions.

## Teacher selection and supervision

Use the selected, **merged epoch-3** Cohere checkpoint, rather than the base:

```
/runs/experiments/cohere_lora_20261014_v1/merged/epoch_03
weights SHA-256:
142e6a67d2e491f8a5c76c5cd50eb013731f38907293f6d13f058005d13d6413
```

The verified merged model scored **8.4131% WER / 5.6031% CER** over all 47,929
official Dev recordings; see the downloaded checkpoint's `provenance.json` and
[the backup and verification guide](COHERE_PRIVATE_HF_BACKUP.md).
The original Cohere checkpoint is a large Conformer encoder plus an
autoregressive Transformer decoder, trained with cross entropy; see
[Cohere's model card](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026)
and the local `cohere-transcribe/config.json`.

Cohere's decoder logits index **text-generation positions**, while CTC logits
index **audio frames**, with different token vocabularies and a blank symbol.
Direct framewise KL between them is undefined without a compatible alignment
and output head. The implemented first experiment uses sequence-level
distillation, inspired by the general method of
[Kim and Rush](https://arxiv.org/abs/1606.07947): decode teacher transcripts once,
map them to the student's character vocabulary and compute an auxiliary CTC
loss on those sequences. This paper supplies the general idea, not evidence of
improvement for this ASR task.

Every recording keeps its human-label CTC loss. After 50 updates in the bounded
comparison, add `0.2 * teacher_CTC` for usable predictions, normalized over the
whole batch rather than only accepted examples. Empty, generation-capped,
unalignable or highly disagreeing teacher predictions receive no auxiliary
loss. The disagreement gate is normalized character edit distance <= 0.3;
it is a starting hyperparameter, not calibrated confidence. Teacher errors,
especially deleted disfluencies, remain a real limitation. The gold-only arms
test whether this auxiliary objective helps at all.

The worker pins teacher weights, input manifest, prediction coverage and
prediction hashes. It reuses native 35-second teacher chunks, capped-generation
retry and original-recording reassembly from the existing Cohere worker. Dev
audio and labels never enter teacher-target generation or student updates.

## Student architecture

Implemented in [compact_ctc.py](../../scripts/training/compact_ctc.py):

```
16 kHz mono PCM
  -> 25 ms Hann / 10 ms hop, 80 fixed log-mel bins
  -> feature LayerNorm at each individual time step
  -> stack 2 frames and project (50 encoder frames/second)
  -> sinusoidal position encoding
  -> 6 causal Conformer blocks
  -> linear character head, CTC blank + space + apostrophe + a-z + 0-9
  -> incremental greedy CTC collapse, partial callback every changed hypothesis
```

Each block uses half-step feed-forward residuals, causal attention with 64 past
encoder frames, a gated pointwise/depthwise/pointwise convolution module,
another half-step feed-forward residual and LayerNorm. The depthwise kernel is
15 and the feed-forward expansion is four. Both attention K/V and convolution
history are cached separately at every layer. No utterance statistics or
normalization across time can expose future audio. Positional offsets continue
across chunks. The CTC previous-token state also continues across chunk
boundaries, including blanks and repeated letters.

| Comparison student | Width | Layers | Parameters | Encoder lookahead |
| --- | ---: | ---: | ---: | ---: |
| Smaller | 128 | 6 | 2,321,351 | 0 |
| Larger | 192 | 6 | 5,177,671 | 0 |

Frame stacking is deliberately cheaper than a learned convolutional subsampler.
The 20 ms frame interval reduces stacking delay and makes dense character
targets easier to align. Feature availability still includes a 25 ms analysis
window and up to 10 ms of stacking, plus the competition's 100 ms delivery
cadence and actual computation. This is not a promise of 35 ms TTFT: acoustic
evidence and CTC emission timing determine when text becomes recognizable.

There is no autoregressive decoder, beam search, external language model,
endpoint wait, or re-encoding of the audio prefix. The final flush processes
only incomplete features/stacks. The wrapper is
[submissions/track2/compact_ctc/model.py](../../submissions/track2/compact_ctc/model.py).
It needs the model helper and an actual trained checkpoint beside it; it is
not yet a verified competition ZIP.

## Measured CPU engineering results

On the local **Intel Core i7-13620H**, PyTorch 2.9.1, three repeats of a real
4.13-second SAPC recording, untrained FP32 weights:

| 20 ms student | Threads | Median chunk compute | p95 chunk compute | Compute RTF |
| --- | ---: | ---: | ---: | ---: |
| 2.32M | 1 | 4.33 ms | 4.60 ms | 0.0450 |
| 2.32M | 4 | 3.81 ms | 3.97 ms | 0.0399 |
| 5.18M | 1 | 6.09 ms | 6.83 ms | 0.0638 |
| 5.18M | 4 | 4.43 ms | 4.72 ms | 0.0466 |

These measurements include the frontend, cached encoder and greedy text update
for each 100 ms input chunk. They are unpaced processing-cost measurements on
one recording, not TTFT, word stability, accuracy, broad tail-latency evidence,
or a competition runtime measurement. CPU architecture, concurrent workers,
recording length, trained emissions and thread scheduling can change results.
The synthetic-audio comparison additionally tested a 9.2M student and dynamic
INT8 linear layers. INT8 was slower for the smaller models, so quantization is
not enabled by default. ONNX/ORT or static INT8 are future measured comparisons,
not completed optimizations.

Raw local evidence:

- `artifacts/compact_ctc/cpu_benchmark.json`: 18 size/thread/precision cases.
- `artifacts/compact_ctc/cpu_real_audio_benchmark.json`: initial 40 ms frame rate.
- `artifacts/compact_ctc/cpu_stack2_real_audio_benchmark.json`: 20 ms frame rate.

## Data audit and bounded GPU experiment

Source data is already staged at `/source/SAPC2-train-dev/manifest/Train.csv`
and `/prepared/processed/Train/`. The first 40 ms audit inspected all 336,075
Train rows: exclude the 7,595 recordings belonging to the 20 student-heldout
speakers, 469 unknown/markup labels, 6 empty labels and 24 unalignable targets.
It accepted 327,981 recordings from 855 speakers, totaling 721.5889 hours,
including the complete 180.21-second recording. All 200 heldout utterances
remain valid. The completed 20 ms audit accepts **328,005 recordings and
721.6114 hours**: all 24 previously unalignable examples now fit. Counts and
hashes are recorded, rather than silently dropping
long audio or hiding impossible labels with `zero_infinity=True`.

The student-heldout speakers were seen by the previously fitted Cohere teacher.
That makes heldout CTC loss a training diagnostic, rather than a completely
teacher-independent validation benchmark. Official Dev remains separate.

The completed L40S integration pilot used 17 Train recordings, including the
longest, generated actual teacher targets and completed 20 updates with finite
loss and gradients. Eleven auxiliary targets were usable at the final update.
Its fitting phase took 85.6 seconds. This establishes pipeline operation,
not useful recognition accuracy or convergence.

The initial comparison uses one L40S allocation with a **3.5-hour hard timeout**,
leaving half an hour of the user's four-GPU-hour ceiling for the pilot,
the approximately ten-minute utilization correction below and overhead.
It schedules no further GPU allocation:

1. Choose up to 1,024 Train recordings per duration bin (<=3, 3-8, 8-20 and
   >20 seconds), include the longest recording and run the teacher for at most
   approximately 20 minutes, checked between batches. If that expires, all
   arms use exactly the same completed-teacher subset, with derived provenance.
2. Cache only that bounded corpus's fixed features in CPU RAM. This removes
   repeated WAV decoding, FFTs and numerous tiny host-to-device transfers.
3. Benchmark real forward/backward updates for batch limits of 64, 128 and
   256 records with duration/attention caps, include the longest recording,
   reject OOM or >85% VRAM policies and choose measured throughput per width.
4. Run width-128 and width-192 students, both with teacher targets and gold-only
   controls. Each arm receives approximately 30 minutes, checked after updates.
   Use FP32 parameters, BF16 encoder computation, FP32 CTC, fused AdamW,
   peak LR 1e-3, 100-update warmup and a 2,000-update cosine-decay horizon,
   clipping at one and short vectorized
   SpecAugment masks. Complete-coverage deterministic epoch plans mix duration
   ranges. The 400-epoch ceiling supports the time-limited pilot; it is not a
   claim that this run reaches 400 epochs or convergence.
5. Save model, optimizer, sampler cursor, Python/Torch/CUDA RNG and ranking
   state. Checkpoint every 50 updates; log loss, norm, LR, throughput, peak
   memory and sampled GPU utilization. Changed code/data/objective identities
   cannot silently resume an existing run.
6. Automatically schedule **CPU-only** evaluation: official Dev1000 WER/CER,
   CPU thread comparison, and the paced official 123-record streaming set for
   first text, first stable word and final flush latency. Latest checkpoints
   are compared after equal wall budgets; heldout-best snapshots are retained
   separately. This is an initial sample comparison, not full Dev scoring.

The code contains a separate full-corpus teacher/training path, but those
actions are not launched by the four-hour comparison. Full-corpus fitting
requires a later budget decision. A model that emits blank text quickly is
not a latency winner: assess accuracy, empty predictions, TTFT stability,
per-chunk p95, throughput and final latency together. Early partials may be
characters rather than completed words.

### Live utilization correction

A direct 20-sample NVML probe during the first teacher pass measured a mean
13.75% GPU utilization, with values from 0% to 65%. That was insufficient.
The first pass used mixed-duration groups capped at 16 records and 128 padded
seconds, with CPU preparation between GPU decoding calls. It was stopped
before any student update. The checked handoff retained all **3,115** committed
teacher transcripts, archived the old run and recorded the original/new code
and data identities in `comparison_4h/handoff.json` and the teacher execution
history. No other Modal experiments were stopped.

The replacement sorts remaining clips by duration, permits up to **64 records
and 1,024 padded seconds**, and prepares one batch ahead on CPU while the GPU
decodes the current batch. Native generation remains bounded at 32 chunks with
OOM bisection. Batching can change borderline numerical predictions, so the
transition is explicitly recorded. A 250 ms NVML sampler now includes gaps
between batches/updates; throughput, data waiting, memory and average/recent
utilization are written into teacher `live.json` and student events. Improved
utilization must be assessed from these measurements, not inferred from a
running allocation or VRAM use alone.

The short-budget student schedule was also made explicit: a 100-update warmup
and 2,000-update decay horizon, rather than warming over a large fraction of
the nominal 400-epoch safety ceiling. This change occurred before student
training began. The completed CPU evaluation smoke loaded the pilot checkpoint,
ran the actual official scorer and exercised paced callbacks/MFA latency. Its
100% WER on two examples is expected from the 20-update integration checkpoint;
it establishes evaluation operation and provides no useful accuracy result.

## Commands and durable evidence

Use the existing fi-bench environment and IPv4 wrapper:

```bash
# Read-only remote progress; downloads small JSON only.
python scripts/submission/modal_ipv4_cli.py run \
  scripts/training/modal_compact_ctc.py --action status

# Start the bounded comparison once. It refuses an already-started run.
python scripts/submission/modal_ipv4_cli.py run --detach \
  scripts/training/modal_compact_ctc.py --action compare

# Repeat CPU evaluation after training, reusing completed per-arm results.
python scripts/submission/modal_ipv4_cli.py run --detach \
  scripts/training/modal_compact_ctc.py --action evaluate

# Local CPU processing-cost benchmark, no training or remote calls.
python scripts/evaluation/benchmark_compact_ctc.py --stack 2 \
  --widths 128 192 --threads 1 2 4 --output /tmp/ctc_cpu.json

python -m pytest tests/test_compact_ctc.py tests/test_compact_ctc_worker.py -q
```

Remote experiment root: `/runs/experiments/compact_ctc_20261016_v1` on
`sapc2-training-runs`. Read `comparison_4h/phase.json`, `gpu_benchmark.json`,
per-arm `events.jsonl` and `progress.json`, then `evaluation/summary.json`.
`complete.json` means the bounded GPU comparison finished; CPU evaluation may
still be pending. Report actual completion and measured accuracy before
claiming the student works as an ASR system.

Tests cover whole-recording versus irregular-chunk equivalence at both frame
rates, no future dependency, bounded caches, padding after learned normalization,
repeated-character CTC feasibility, teacher gates, speaker leakage and bitwise
CPU optimizer/RNG recovery. GPU kernels can be nondeterministic; CPU replay
evidence does not assert bitwise GPU replay. An unrelated existing static-path
test currently rejects the `local_packager` variable in
`scripts/submission/modal_cohere_hf_backup.py`; the new upload paths were checked
independently without changing that existing work.

Architecture background: the original
[Conformer paper](https://arxiv.org/abs/2005.08100) explains the combination of
attention and convolution. Causal masks, cache behavior, frontend, vocabulary,
loss gates and training policy here are project-specific choices to validate.
