# Cohere Transcribe full training and Track 1 ZIPs

All model downloads, audio reads, training, inference, official scoring, archive
creation and GPU validation run on Modal. The host uploads code and receives
small JSON records only. Existing Moonshine/Parakeet apps are unaffected.

Model: `CohereLabs/cohere-transcribe-03-2026`, revision
`d552dadc2922ba6f6c1f994f8db904d52dcaf942`. The authenticated account passed
the gated-model access check on October 12. Its token is passed to staging as
a transient Modal secret; it is never written into source or submissions.

## Pipeline

The detached launch stages the model and audits the broader Train manifest,
then scores a deterministic Dev32 sample and the five longest Dev recordings.
A four-update full-weight GPU smoke checks explicit cross-entropy alignment,
commits at update two, reloads weights/optimizer/RNG/sampler and finishes four
updates. Once the sample/recovery/long-clip checks pass, full fitting runs on
H100 alongside all 47,929 official baseline Dev recordings on A100-80GB.
Baseline scoring and ZIP validation finish independently. On training completion,
the finalizer requires the baseline job to succeed, scores and packages the best
retained WER/CER candidates, and writes the before/after comparison.

Remote root on `sapc2-training-runs`:
`/runs/experiments/cohere_transcribe_20261012_v1/`. The model is on
`sapc2-cohere-transcribe-model`. Source/prepared audio uses the existing
`research-release` and `sapc2-prepared` volumes.

`launch.json` prevents ordinary duplicate launches. `workflow.json` records
the current phase or an explicit failure. Twenty-hour graceful training slices
commit their recovery state and schedule the next slice. After training, the
final evaluation/packaging call runs automatically. Do not manually queue a
second trainer while a live one is active.

## Full data and duration mixture

Retokenize `/runs/main/full_finetuning_data/train.jsonl`; exclude all 20 heldout
Train speakers from `/runs/main/finetuning_data/validation.jsonl` and every Dev
speaker. Retain whole 0.5–60 second recordings with 1–511 text tokens plus EOS.
Never truncate waveforms or transcripts. Record exclusions, accepted counts,
speaker sets and source/cache hashes. All 200 heldout recordings remain validation.

Use the existing `moonshine_refinement_utils.update_plan`: shuffle within
0.5–3, 3–8, 8–20 and 20–60 second bins, then accumulate up to four microbatches
drawn across remaining duration bins throughout each epoch. Every accepted
record occurs exactly once per epoch; scarce ranges are not forced into every
update and exhausted early. Starting H100 limits are eight examples per
microbatch, 120 padded seconds and `count * longest_seconds**2 <= 7200`.
Effective batch size varies with duration. Weight accumulated mean losses by
valid text/EOS token counts. Log duration-bin counts, microbatch sizes,
effective recording count, longest recording and padding efficiency.

Teacher forcing keeps the full English/punctuation control prompt, masks prompt
and padding loss, and aligns each next text token with its preceding input.
The training processor accepts whole 60-second clips and rejects accidental
audio chunking. Inference and saved processor assets keep native 35-second
energy-boundary chunking and original-recording transcript reassembly.

## Fitting and recovery

- H100; **every model parameter trainable**. FP32 weights/AdamW moments,
  BF16 autocast, non-reentrant gradient checkpointing. BatchNorm running
  statistics stay frozen; affine parameters train, as in Parakeet.
- AdamW `(0.9, 0.98)`, peak LR `1e-5`, warmup 100, cosine floor 5%, matrix
  decay `1e-4`, zero vector decay and global clipping at norm 1.
- Up to eight complete eligible-Train epochs. Dev plateau never stops training.
  Four stagnant fixed Train-probe evaluations halve LR scale, down to 0.125.
- Every 250 updates and epoch boundary: fixed Train512 token NLL, heldout200
  NLL and balanced Dev500 quick normalized dual-reference WER/CER.
- Every two complete epochs: a fixed-weight loss pass over all eligible Train.
  Stop if token NLL <= 0.03, otherwise at eight epochs. The fit target is an
  aspiration; it does not promise low recognition error.
- Commit every 100 updates and at evaluations/slice boundaries. Restore full
  weights, optimizer, RNG, epoch/update cursor, LR state and ranking state.
  Check hashes and optimizer coverage; keep two recovery generations.
- Retain the union of best five Dev WER/CER weights and best Train-probe weights.
  Preserve previously qualifying candidate weights. Full official SCTK scores
  are required before reported comparison and submission packaging.

AdamW is the initial Cohere optimizer. The prior Parakeet/Moonshine SOAP pilots
do not establish the best optimizer for this larger model.

## Submission verification

Archives contain root `model.py`, `setup.sh`, `cohere_decoding.py`, `provenance.json` and complete
`base_model/` weights/processor files. The exact interface is `Model()` and
`predict(wav_path) -> str`. Loading uses `local_files_only=True`, requiring no
Hub credentials or model download during ingestion.

The packaging image executes the real `setup.sh` under Python 3.11: an isolated
venv with matched CUDA PyTorch/torchaudio/torchvision and pinned Transformers.
The base interpreter checks import paths and versions. This verifies setup;
it does not claim exact reproduction of the hosted competition image.

Require complete official full-Dev scoring and matching evaluated weights.
Check ZIP member names, CRC and every member SHA-256. Extract the actual ZIP,
instantiate its wrapper on A100-80GB, and compare two deterministic recordings
plus the longest recording against native single-record decoding. Also record
whether each matches the saved batched full-Dev prediction, since padding and
GPU arithmetic can affect borderline hypotheses. A native parity or archive
failure stops publication and is recorded in workflow status.

Generation uses 512 new tokens, with a 1,000-token retry if EOS is absent.
Retain and score the final bounded output if the retry still reaches its limit;
never drop that recording from the benchmark. Flag affected original IDs and
report their count alongside official metrics. The submission uses the same
bounds and returns a string for these difficult inputs. Native chunks with
entirely empty outputs reassemble to an empty string rather than raising.

Remote files relative to the experiment root:

```
submissions/baseline/cohere_baseline_track1_submission.zip
submissions/full_adamw_v1/cohere_full_adamw_v1_track1_submission.zip
submissions/full_adamw_v1_cer/cohere_full_adamw_v1_cer_track1_submission.zip
```

Each has `report.json` containing archive/member hashes, official metrics and
extracted-wrapper GPU evidence. Finetuned ZIPs exist only after successful checks.

## Commands and evidence

```bash
# Durable status; no CUDA build or GPU allocation.
conda run --no-capture-output -n fi-bench modal run \
  scripts/training/modal_cohere_transcribe.py --action status

# Complete pipeline, including final ZIPs; detach is required.
SAPC_COHERE_REGISTER_WORK=1 conda run --no-capture-output -n fi-bench \
  python scripts/submission/modal_ipv4_cli.py run --detach \
  scripts/training/modal_cohere_transcribe.py --action launch --max-epochs 8
```

Individual `stage`, `audit`, `decode`, `score`, `package`, `finish` actions use
`SAPC_COHERE_REGISTER_WORK=1`. Select `baseline`, `full_adamw_v1` or
`full_adamw_v1_cer`. `--limit 0` is full Dev, a positive limit is a deterministic
sample, and a negative limit selects the longest recordings. Inspect live state
and call IDs before manually resuming interrupted training.

Local JSON is in `artifacts/cohere_transcribe/`, and image/launch logs are in
`artifacts/cohere_transcribe_launch_v10.log`; current live logs are in
`artifacts/cohere_transcribe_live_v10.log`. Prompt-alignment, mixture/coverage,
remote registration and CLI/syntax checks passed. The complete suite passed
59 tests plus six subtests. The static upload-path validator now expands every
constant filename loop, fixing its earlier failure on the existing
Parakeet/Moonshine refinement scripts without changing those workflows.
Consult live status for measured accuracy and
completed archives; no training completion or final score is asserted in advance.

The latest detached app is
[ap-CViMXHfH9rMaBFyHtNBgjQ](https://modal.com/apps/mlsys-conf/main/ap-CViMXHfH9rMaBFyHtNBgjQ).
Pipeline `fc-01M4R8YFTZ7WJ7C3378SYXGB53` completed its launch checks;
full training is `fc-01M4R91EVAM8SWDSPE2EQ3SVCS`, and baseline finalization
is `fc-01M4R91EJGCEV59ZMCK1NCGCB0`.
Staging completed with weights
SHA-256 `987bd3e141c7bfdb5a78f5db11397ee7737308357e6cc0a3f36a4979b158137a`.
The real submission setup script passed its dependency/interface build checks.
The audit accepted 325,307 recordings from 855 Train speakers. Dev32 decoding
completed on L40S with 12.80 GB peak allocation and about 58.4 RTFx. Subsequent
evaluation uses A100-80GB to match the competition GPU; main training uses H100.
The official Dev32 sample scored **25.9740% WER / 17.3991% CER**. This is a
32-record diagnostic, not the full-Dev benchmark. The official scorer image
includes the same pinned torchmetrics dependencies as the existing GLM evaluation.
The H100 smoke accepts native single-chunk-zero metadata for whole long inputs;
regressions reject split and reordered audio/target mappings. Failed attempts
retain their history; cached model, audit and predictions are reused on retry.

The four-update H100 smoke completed and verified restoration at update two
with 2,006 optimizer states and the exact sampler cursor. All **2,065,647,872
parameters** were trainable. Worst-case accumulated batches used four
two-record microbatches of roughly 60-second recordings; peak VRAM was
**38.82 GB**. Fixed smoke Train-probe token NLL fell from 0.61240 to 0.53497;
this tiny fit test does not establish Dev generalization.

The five longest official Dev recordings scored **8.8664% WER / 5.3520% CER**
with zero capped outputs. Before resuming the baseline in parallel, 2,304 of
47,929 recordings were decoded, including one flagged capped output. Consult
live status for the current count, full scores, and completed archives.

The main run has begun optimizer updates with mixed durations. Examples include
32-record updates mixing short/medium clips, 22-record updates mixing short,
medium and long clips, and 27-record updates mixing medium and both longer
ranges. Initial peak memory was about 39.02 GB, with finite loss and gradients.
Its balanced Dev500 starting estimate was **19.3635% WER / 13.1500% CER** using
the quick scorer; it is not an official full-Dev result.
