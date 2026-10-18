# Moonshine Tiny for four-core Track 2

This experiment targets the CPU-only 15,000-second Track 2 limit. The evaluator
has four workers/cores, as confirmed by the user. All weights, training and
runtime measurements run on Modal. The verified submission ZIP is now downloaded
locally. Parakeet training remains stopped.

## Verified progress, 16 October 2026

The entire-Train supervised run finished all **five epochs and 6,535 optimizer
updates on L4**. Full-Dev official SCTK results use all 47,929 recordings:

| Checkpoint | WER | CER |
| --- | ---: | ---: |
| Untrained | 39.5012% | 27.0259% |
| Epoch 1 | 22.1905% | 15.4462% |
| Epoch 2 | 21.0273% | 14.7134% |
| Epoch 3 | 20.2735% | 14.1695% |
| Epoch 4 | 20.0772% | 13.9881% |
| Epoch 5, best for both metrics | **20.0050%** | **13.9535%** |

Relative reductions versus the matching untrained GPU baseline are 49.36% WER
and 48.37% CER. These are GPU BF16 evaluation results, not final CPU submission
metrics. Epoch 5's FP32 ONNX export is complete and records source weights SHA256
`352b7e4380b2447126aecf2dba05c68ca04461b1c553f8fe0c823363d9f5db12`.
The final recovery checkpoint also contains optimizer/RNG state.

The completed Cohere distillation pilot did not improve the fixed Dev1000
sample, so the selected submission retains supervised epoch 5.

## Final CPU qualification and local ZIP, 17 October 2026

The exact extracted epoch-5 FP32 ONNX ZIP passed the four-core test:

- All 47,929 Dev recordings: official **20.1048% WER / 14.0539% CER**;
  zero empty outputs.
- Full Dev accuracy plus 123 paced streaming recordings and measured setup:
  **11,287.20 seconds**, below the 15,000-second limit. SCTK scoring is separate
  from the timed budget.
- Four workers, one CPU thread each; no GPU. The original custom paced probe
  reported ordinary median TTFT 0.619 seconds and median TTLT 0.122 seconds.
  These were not TTFT-stable results. Applying the current SAPC scorer to those
  saved events gives median TTFT-stable 1.713 seconds. A separate audit of the
  exact same ZIP with the unmodified SAPC sender/decoder in the pinned runtime
  is recorded under `artifacts/moonshine_tiny/latency_audit/`; its official
  results supersede the custom probe for latency comparisons.
- ZIP CRC, every extracted member hash, executable setup, and exact export
  provenance verified. Earlier baseline preflight also checked short/median/
  180.12-second inputs, chunk invariance, callbacks, reset and repeated EOF.

Local submission: `artifacts/submission_ready/track2/moonshine_tiny_submission.zip`
(240,381,080 bytes). SHA256:
`05ed528ca7122dd033fedfd5b2f43b8db7f7417ad29a9b67277c690b400c8e87`.
The downloaded ZIP and every member were reverified against the exact archive
used by CPU qualification. Local verification:
`artifacts/submission_ready/track2/moonshine_tiny_submission.verification.json`.
Full CPU report: `artifacts/moonshine_tiny/cpu_qualification.json`.

## Official SAPC latency audit, 18 October 2026

The same immutable ZIP was extracted, every member hash checked, and its actual
setup script run in the pinned competition Docker runtime on four Modal CPU
cores. The unmodified SAPC `local_decode.py` sender/decoder and current
`compute_latency.py` at commit `43a5e5f074ae7793cc8cd96016048711ec94d9dc`
were used for all 123 official Dev streaming recordings, with 1,600-sample
chunks, 100 ms pacing, one model thread, two-second partials and 20-second
bounded windows. No GPU was allocated; the ZIP was not modified.

| Metric | Median/P50 | P90 |
|---|---:|---:|
| Ordinary TTFT | 613.54 ms | 1,461.26 ms |
| TTFT-stable | 1,720.08 ms | 3,770.14 ms |
| TTLT | 170.65 ms | 313.61 ms |

The current SAPC Pareto latency is `(P50 TTFT-stable + P50 TTLT) / 2`, here
**945.37 ms**. TTFT-stable measures the earliest event after which the first
word has settled to its final value, relative to sender start plus MFA speech
onset. TTLT measures the final-visible timestamp relative to sender start plus
actual audio duration. Model loading precedes the audio-send timestamps.

All 123 batch/streaming final transcripts matched after official normalization.
There were zero early stable first-word emissions, so both current official
rejection checks passed. The actual hosted evaluation may use different CPU
hardware; these are measured Dev-set reference-code results.

These official values supersede the earlier custom-probe ordinary TTFT/TTLT
values of 619.19/122.24 ms. The old sender used monotonic deadlines and sent
EOF at exact audio duration; the official sender sleeps after every chunk,
including the final partial chunk, and stamps final visibility after joining
the decoder. The old trace also omitted a TTFT-stable summary; rescoring its
saved events gives 1,713.47 ms TTFT-stable, not 619.19 ms.

Results: `artifacts/moonshine_tiny/latency_audit/official_latency.json`.
Raw timing events: `official.partial_results.json`; fresh Pass 1:
`official.predict.csv`; matching MFA manifest: `Dev_streaming.csv`, in that
same directory. The worker is `scripts/evaluation/moonshine_tiny_official_latency.py`
and its CPU Docker launcher is `modal_moonshine_tiny_official_latency.py`.

## Model and training

- Original `moonshine-ai/moonshine-tiny`, 27,092,736 trainable parameters;
  revision `390624ed33d594443aa4aa221f5b9f283b545b5a`.
- Initial weights SHA256:
  `867cd2215804859c55aa972d740bd5002be149b4e7526328c895d2408848c736`.
- Entire audited Train: 336,075 complete recordings, 875 speakers, 742.716 audio
  hours. Zero exclusions and no Dev speaker overlap. The longest recording is
  180.21 seconds; the longest target has 676 tokens. Both are supported by the
  measured memory policy, rather than removed or silently truncated.
- Five full epochs, 6,535 planned optimizer updates. Full-parameter AdamW,
  FP32 weights/moments, BF16 compute, peak LR 5e-5, 5% warmup, cosine decay,
  weight decay 0.01, betas (0.9, 0.98), gradient clip 1.
- Duration buckets mixed across updates, at most 256 recordings per
  microbatch, 1,536 padded audio seconds, 60,000 squared-duration attention
  cost, 32,768 padded decoder tokens, accumulation 2. Every recording appears
  exactly once per epoch. Token-weighted gradients account for changing batch
  sizes. CPU feature preparation is prefetched.
- EOS is retained in the loss even though PAD and EOS both have ID 2.
  Explicit shifted decoder inputs and aligned CE avoid version-dependent loss
  alignment. Every trainable parameter must receive a finite gradient.
- Checkpoints save model, optimizer, Python/NumPy/Torch/CUDA RNG and the exact
  data cursor every 100 updates. A restore/replay smoke test passed bitwise.
- Fixed Dev1000 evaluation every 1,000 steps, plus all 47,929 Dev recordings
  after each epoch. Initial baseline uses the same protocol. GPU metrics use
  BF16 greedy final windows; they are distinct from the final CPU ZIP results.

The generic SCTK helper originally chose a different hashed subset from the
Tiny decoder. The Tiny scoring entrypoints now bind `manifest_rows` to
`moonshine_tiny_worker.dev_rows`; the CPU qualification coordinator also repairs
finished evaluations from the already-running trainer. A regression test checks
the actual prediction/reference construction for all 1,000 selected IDs.

## GPU sizing and measured performance

The baseline originally ran on L40S. Eight live inference samples averaged
15.75% utilization (maximum 34%), using about 3.75 GiB. At the user's request,
that call was stopped before the first optimizer update and migrated to L4.
Committed baseline predictions were retained. The handoff verifies initial
weight hashes, empty optimizer state and cursor/epoch/step all zero; the source
change is explicitly recorded in `l4_handoff.json` on the runs volume.

L4 benchmark, including real backward and AdamW updates:

| Maximum microbatch | Regular recordings/sec | Peak allocated GB | Sampled mean utilization |
| --- | ---: | ---: | ---: |
| 128 | 434 | 5.32 | 68.8% |
| 256 | 633 | 7.11 | 73.7% |
| 384 | 386 | 15.39 | 83.3% |

The 256 policy wins on throughput. A higher utilization percentage alone does
not justify a slower batch policy. These are benchmark measurements, not a
claim about average utilization across the ongoing full training run. Tiny
training, distillation and candidate GPU evaluation functions request L4.
CPU waiters, export, scoring and CPU qualification request no GPU.

The first live L4 optimizer updates exposed a separate cold-volume I/O
bottleneck: around 19% mean utilization, with update 20 waiting 6.65 of its
8.01 seconds for inputs. Profiling 256 uncached regular recordings measured
6.95 seconds with 12 readers, 1.44 seconds with 64, and 1.10 seconds with 128;
feature processing itself took 0.32–0.36 seconds. The concurrency-only input
adapter uses 128 readers and four collation workers with the existing two-update
lookahead. A Modal CPU preflight compared every actual input tensor on 48
recordings and passed bitwise. The trainer resumes from a committed optimizer
checkpoint, retaining its batch order, loss, weights, optimizer and RNG state.
See `input_preflight.json`, `input_handoff.json` and `input_pipeline.json`.

After resuming step 100 with the input adapter, live step 120 processed 384
recordings in 1.136 seconds, with 0.000022 seconds of input wait. Its NVML
sampler averaged **84.24%** over 151 samples, peaking at 100%. A separate eight
one-second `nvidia-smi` sample observed 89–100%. This confirms improved actual
training utilization on L4; the run is still in progress.

## Cohere distillation comparison

The frozen teacher is Cohere LoRA epoch 3, the selected best WER/CER model.
Teacher SHA256:
`142e6a67d2e491f8a5c76c5cd50eb013731f38907293f6d13f058005d13d6413`.

The completed pilot transcribed 4,096 Train-only recordings, stratified across
four duration ranges through 20 seconds. It accepted 3,866 targets and rejected
230, retaining the original human labels. It rejects capped, empty, implausible
or repetitive outputs and teacher targets with Train-reference WER above 25%.
No Dev audio or references generate pseudo-labels.

The queued student pilot starts from the best supervised full-Dev checkpoint,
uses human and accepted teacher targets for two pilot epochs at LR 5e-6 on L4,
and measures the same Dev1000 before and after. A sample improvement must pass
the explicit WER/CER gate before spending GPU time on a full-Dev comparison.
Only a full-Dev WER improvement with non-regressing CER selects the distilled
candidate for packaging. Teacher target acceptance is not evidence that the
student improved. CPU waiting does not reserve a GPU.

## CPU measurements and submission qualification

The wrapper uses ONNX Runtime CPU with one thread per worker, cached token
decoding and bounded 20-second audio windows. It produces real partial text
every two seconds in both ingestion passes. The original Tiny encoder is not
an incremental audio encoder. It never detects a no-op callback or disables
partial inference in the accuracy pass.

Baseline, 100 hash-selected Dev recordings, one CPU thread:

| Export | Partial interval | Mean compute sec/file | Quick WER | Quick CER |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 2 sec | 0.912 | 30.16% | 20.78% |
| Dynamic INT8 MatMul/Gemm | 2 sec | 1.094 | 81.01% | 74.92% |
| Dynamic INT8 MatMul/Gemm | 4 sec | 0.656 | 81.01% | 74.92% |

Naive INT8 is rejected. FP32 is the qualification candidate. These sample scores
are quick normalized edit distances, not official full-Dev SCTK results. A
four-worker extrapolation is not a completed 15,000-second test.

The completed initial GPU baseline has official SCTK **39.5012% WER / 27.0259%
CER** on all 47,929 Dev recordings, and **35.6836% WER / 24.0822% CER** on the
fixed Dev1000 sample. CPU FP32 and GPU BF16 batch/window metrics are separate
measurements. Future checkpoints must improve against their matching baseline.

The queued qualification pipeline:

1. Scores and compares baseline plus five complete supervised Dev evaluations.
2. Waits for the controlled distillation decision; exports the selected model.
3. Creates a root-layout ZIP with `model.py`, executable `setup.sh`, complete
   ONNX/tokenizer assets, provenance and SHA256 manifest. Checks every ZIP CRC
   and extracted member hash against the original export.
4. Runs the extracted ZIP in the pinned competition runtime image
   `xiuwenz2/sapc2-runtime@sha256:bc58ba72721bb17c2f7b7c3f00df2b888e3300f3711d9dbf0977fef49c19c406`.
5. Installs using the actual packaged setup script, then measures an
   uninterrupted full-Dev accuracy pass with four worker processes and one
   thread each, followed by the official 123-record real-time paced streaming
   subset using the same algorithm. An outer process-group timeout enforces the
   combined 15,000-second setup/inference budget.
6. Scores the actual CPU hypotheses using competition normalization and SCTK.
   Scoring is separate from the timed setup/inference budget and is labeled so.

Full CPU qualification is complete; its measured results and local ZIP are
listed above. The sample projections below are preserved as experiment history.

## Running jobs and artifacts

All remote paths below are inside `sapc2-training-runs`:
`/runs/experiments/moonshine_tiny_20261016_v1/`.

- Human training: `training/human/{config,latest,progress}.json`, `events.jsonl`.
- Official metrics: `evaluations/<tag>/{full,sample_1000}/results.json`.
- Checkpoint selection: `comparison.json`.
- Teacher pilot: `distillation/teacher_pilot/report.json`.
- Student comparison: `distillation/student_pilot/decision.json`.
- CPU deadline/ZIP: `cpu_qualification/{workflow,package_report,report}.json`.
- Extracted CPU hypotheses and streaming timings:
  `cpu_qualification/accuracy/full/`.

Local logs and JSON reports: `artifacts/moonshine_tiny/`. The CPU-qualified
submission ZIP is downloaded under `artifacts/submission_ready/track2/`; raw
training checkpoints remain on Modal.

Entrypoints, from the `fi-bench` environment:

```bash
python scripts/submission/modal_ipv4_cli.py run scripts/training/modal_moonshine_tiny.py --action status
python -m pytest -q tests/test_moonshine_tiny.py
```

Active detached applications at launch:

- Completed human L4 run after the input handoff: `ap-qb1zmUHqFy0YSLd0f8UMxD`
  (call `fc-01M51MJQHR03JAFS4BQS7MAPS7`).
- Distillation pilot: `ap-7lxu7bZcl0dI72PKHTuZ1F`,
  call `fc-01M525AXPQD1KBDS5SZPYWY4S4`.
- CPU qualification: `ap-n5VeDAHwONoDqAmM3AUCuR`,
  call `fc-01M525AWFXP267EFP2BJ61BWBQ`.

Earlier CPU coordinator instances were stopped and replaced while correcting
source mounts and the SCTK image's missing pinned TorchMetrics dependency.
They did not run model training or reserve a GPU. The supervised trainer's
worker source remains frozen; input concurrency is a separately hashed adapter.

Do not launch duplicate training, pilot or qualification jobs. Inspect their
persisted state and active Modal calls before any resume.
