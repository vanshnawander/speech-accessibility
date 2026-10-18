# CPU submission packaging for the three compact CTC variants

The CPU-only launcher is `scripts/training/modal_ctc_track2_variants.py`.
It handles the current `indra_ctc_1m_fit_v3`, `pretrained_ctc_2m_v1` and
`pretrained_ctc_5m_v1` training roots. It snapshots a SHA-256-verified selected
checkpoint before export, so ongoing GPU training cannot replace the model
partway through CPU evaluation. Snapshots live under each root's
`cpu_candidates/<selected checkpoint SHA-256>/`.

The official evaluator snapshot is pinned to SAPC-template commit
`43a5e5f074ae7793cc8cd96016048711ec94d9dc` in
`artifacts/compact_ctc/track2_official/source.json`. The
[official policy](https://xiuwenz2.github.io/SAPC2-website/) uses CER as the
primary accuracy metric and the average of median TTFT-stable and median
TTLT for latency. Track 2 is CPU-only. The starting kit specifies 16 kHz mono
float32 chunks of 1,600 samples, a five-method `Model` API and 15,000 seconds
per submission.

## Commands

```bash
# All three actual selected checkpoints: bounded CPU export checks.
python scripts/submission/modal_ipv4_cli.py run --detach \
  scripts/training/modal_ctc_track2_variants.py --variant all --action smoke

# CPU export, backend selection, disjoint accuracy, ZIP and official policy checks.
python scripts/submission/modal_ipv4_cli.py run --detach \
  scripts/training/modal_ctc_track2_variants.py --variant all --action package
```

No functions in this launcher request GPUs. Each package job has four CPU
cores, 16 GiB RAM, a two-hour timeout and no automatic retries.

### Packaging the latest recovery rather than the best checkpoint

Save the committed `training/latest.json` pointer locally, then pass it with
`--variant 5m --action package --recovery-pointer /path/to/reference.json`.
The launcher verifies that immutable recovery's SHA-256, training configuration,
step and data cursor, restores its model state strictly into the checked native
architecture, and exports a separate immutable CPU candidate. It does not
change the live run's best selection. The full recovery remains available for
optimizer/RNG/data-cursor resume; the `.nemo` contains the same learned model
for export and inference.

For a benchmark inside the official Docker image, run
`scripts/evaluation/modal_ctc_official_latency.py --candidate-root <absolute candidate path>`
through the Modal launcher. It verifies and extracts the exact ZIP, executes its
setup script, and uses the pinned SAPC sender/decoder and scorer on all 123
official streaming recordings. Docker results and resumable per-record traces
live in the candidate's `official_docker_latency/` directory. The runtime image
digest is recorded in the report; four CPU cores are allocated and no GPU is
requested. `scripts/submission/fetch_ctc_cpu_package.py` downloads the candidate
and validates the ZIP and every member checksum; `--official` includes the
Docker qualification report and traces.

## Qualification

1. Verify cached encoder states/frontend and decoded Torch/ONNX parity. The
   1M exporter also tests dynamic feature chunk sizes with trained tensors.
2. Compare FP32 and dynamic INT8, with one, two and four CPU threads. Choose
   the fastest p95 option within 0.5 WER and 0.3 CER percentage points of FP32
   on Dev500. This gate does not imply equal FP32/INT8 predictions.
3. Report WER/CER on disjoint Dev1000 using the competition's normalization,
   two references, per-utterance clipping and SCTK. This is not full Dev.
4. ZIP standalone inference files at the archive root. Dependencies are
   NumPy, ONNX Runtime, SentencePiece and threadpoolctl; no Torch, NeMo,
   teacher, audio, transcripts or optimizer is required by the submission.
   `setup.sh` creates an isolated virtual environment. `model.py` can be
   loaded by the evaluator's base interpreter with `Model()`.
5. Measure all 123 official streaming files at real-time 100 ms pacing in
   fresh processes. Save each completed recording so latency work can resume.
6. Extract the exact ZIP, run its actual setup script and test its CPU runtime
   with network calls disabled. Check empty/short inputs, callback strings,
   repeated EOF, reset isolation and CPU execution providers.
7. Run a fresh Pass 1 on those same 123 recordings and the current official
   `track2_reject_check.py`. Require normalized final transcripts to match
   Pass 2 on every recording and early stable first-word emissions on at most
   5% of scored streaming recordings.

Only `track2_contract.json` with `ready_for_submission: true` establishes
local contract qualification. Export success or a ZIP file alone does not.
These local checks do not establish acceptance on the organizers' hardware
or satisfy the separate accuracy goal of WER/CER below 20%.

## October 18 verification

All three real checkpoints passed CPU export checks. On the five-record native
streaming parity sample, one-thread ONNX chunk p95 was 3.30 ms for 2M and
8.20 ms for 5M. These measure processing cost, not official TTFT-stable/TTLT.
The 1M dynamic state parity maximum absolute error was 6.11e-5. Fifteen local
regression tests passed, including selected-checkpoint race detection, ZIP
byte verification, early-emission/mismatch rejection and paced resume.

Full package jobs were launched concurrently while the three GPU jobs kept
training. Their log is `artifacts/compact_ctc/track2_variants_package_20261018.log`;
results appear in `artifacts/compact_ctc/track2_variants/` as each job completes.

## GPU efficiency audit

The resumed runs' measured average NVML utilization was approximately 57%
for 1M and 69–70% for 2M/5M. The 1M data wait was only about 10–30 microseconds,
so feature loading was not its bottleneck. Its median 25-update span was
1.068 seconds, versus 6.851 seconds immediately after a checkpoint: roughly
5.78 seconds of checkpoint/commit overhead every 250 updates. Dev evaluation
took about 0.52 seconds. Native checkpoint commits took about 6.2 seconds;
their 500-update cadence has a smaller proportional cost.

A 1,000-update checkpoint cadence would reduce the estimated 1M checkpoint
share of wall time from about 35% to 12%, while increasing recovery exposure
from approximately 11 to 43 seconds of compute. This is an estimate, not a
measured speedup. Changing the active frozen runtime requires a controlled
checkpoint handoff; the current jobs were left running with their verified
recovery guarantees. Large unused GPU memory alone is not evidence that a
larger batch will improve convergence. The 2M model remains severely underfit
and needs architectural/optimization investigation beyond utilization.

## Local download

The separate CPU exporter `scripts/data/modal_local_training_export.py`
snapshots all three recoveries and stages checksummed tar shards. The detached
`scripts/data/download_local_training.py` downloads and extracts them to
`/media/vanshnawander/New Volume/sapc2-local-training/`.

The inventory contains **327,963 files and 115,043,820,657 bytes (115.04 GB)**
unpacked: final Train audio, full official Dev audio/manifests, shared features,
human/Cohere targets, selected Cohere teacher, completed baseline inputs,
three coherent full recoveries, selected checkpoints and source snapshots.
Keeping both transfer archives and extracted data needs approximately 231 GB,
plus metadata and the local code copy, within the 500 GB drive's capacity.

`status.json` records progress, `completed.json` records verified shards,
and `download.log` records retries. The downloader reserves 20 GiB free and
stops if the drive is unmounted, rather than filling the system partition.
The extracted `assets/runs`, `assets/prepared` and `assets/source` preserve
original paths for container bind mounts and checksum-compatible local resume.
Snapshots reflect export start; Modal training may subsequently advance.

Downloads resume at shard boundaries: completed, SHA-verified and extracted
shards are skipped. An interrupted transfer restarts that shard; an already
verified archive can be extracted again without downloading it. Ordinary
shards target 512 MiB, but a single larger asset occupies its own shard (the
Cohere teacher archive is 4.13 GB). Restart only after the existing downloader
has exited; its destination lock prevents duplicate writers:

```bash
python scripts/data/download_local_training.py \
  --destination '/media/vanshnawander/New Volume/sapc2-local-training'
```

## Latest 5M recovery package, October 18

Checkpoint **step 97,500, epoch 54** was the latest committed recovery when
this packaging request started. Its full recovery SHA-256 is
`0cbfd692ec500289fc700ff2bb2e20197a2d6268f8764cb261c95511423aa89a`.
The inference `.nemo` SHA-256 is
`866103cb30a031e5f008287287d91711e5bd45d72caee2928257ff194673f636`.
The model has **5,873,921 parameters**. Training continued independently.

The standalone ZIP uses **FP32 ONNX Runtime with four inference threads**.
INT8 passed the accuracy gate but had slightly slower full-selection chunk
p95 (4.45 ms versus 4.43 ms). Disjoint Dev1000 accuracy was **53.3127% WER /
34.7135% CER**; this remains above the requested accuracy target. Full Dev was
not scored for this snapshot.

The official Docker run used four CPU cores and all 123 official streaming
recordings, real-time 100 ms chunks, the pinned reference sender/decoder and
scorer. Each recording ran in a fresh process; model loading preceded audio
timing. The ZIP's actual setup and `Model()` API were tested separately.

| Metric | Median | P95 |
|---|---:|---:|
| TTFT | 594.98 ms | 1196.63 ms |
| TTFT-stable | 697.96 ms | 1917.15 ms |
| TTLT | 59.43 ms | 98.90 ms |

The median-based Pareto latency was **378.69 ms**. Normalized final transcripts
matched for **123/123 recordings**, with **zero early stable emissions**.
The local Track 2 contract passed. These are Dev measurements on Modal CPU
hardware inside the pinned runtime image, rather than a hosted test score.

The ZIP is **62,512,649 bytes**, SHA-256
`7fe7b0dec7d23ae350319f78a4187fceb7f0243bef036c53a547c963f5e98169`.
Workspace links are `artifacts/submission_ready/track2/ctc_5m_step97500_submission.zip`
and `ctc_5m_step97500.nemo`; their bytes are stored on the external drive under
`sapc2-local-training/latest-checkpoints/5m_step97500/`. That folder also has the
**70,760,577-byte full optimizer/RNG/data-cursor recovery checkpoint**. The
complete Docker report is
`artifacts/compact_ctc/latest_packages/5m_step97500_official_docker.json`.
Downloaded raw traces, batch predictions and the SHA-verified streaming
manifest are in `artifacts/compact_ctc/latest_packages/5m_step97500_verified/`.
Local recomputation exactly reproduced both the Docker latency metrics and
the official rejection-check results; the submission's `.verification.json`
records this independent check.
The initial CPU app was stopped after committing accuracy and the ZIP, so the
paced test ran once in the official image; its original pending report is
superseded by the candidate's `official_docker_latency/report.json`.

## 5M fitting diagnostic, October 18

The production 5M configuration retains two frequency masks of maximum width
27, ten time masks of relative width 0.05, and encoder/attention dropout 0.1.
An isolated fifteen-minute maximum GPU diagnostic was CPU-preflighted and run
from the same learned model and optimizer state, without changing production
training. All three arms used the same 128 complete TRAIN recordings, 32
disjoint TRAIN controls and learning rate 1e-4. This subset contains 32 training
recordings in each of four duration buckets from 1.5 to 8 seconds, so it does
not represent the whole corpus.

| Arm | Updates | Repeated TRAIN128 WER / CER | Unseen TRAIN32 WER |
|---|---:|---:|---:|
| Original augmentation/dropout + human/Cohere/native KD | 400 | 4.97% / 2.48% | 41.67% |
| Augmentation/dropout disabled, same joint objective | 100 | 1.44% / 0.69% | 38.24% |
| Augmentation/dropout disabled, human CTC only | 100 | 1.44% / 0.38% | 42.16% |

Every arm began at 34.16% WER / 22.46% CER on the repeated subset. The original
checkpoint can memorize this subset, and removing regularization accelerated
that fitting. These figures do not demonstrate improved full-corpus or Dev
accuracy. At 100 updates, the original arm's unseen-control WER was 37.25%,
so this small test does not establish that removing regularization improves
generalization. No diagnostic model was promoted to the production selection.
The diagnostic's recent GPU use reached approximately 96% with batches already
resident on GPU. Full recovery states for all arms are saved under
`pretrained_ctc_5m_v2/training/`, separately from the active v1 run.

Code: `scripts/training/modal_ctc_fit_diagnostic.py` and
`scripts/training/ctc_fit_diagnostic.py`. Results:
`artifacts/compact_ctc/fit_diagnostic/report.json`.
