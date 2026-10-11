# Local Parakeet Ultra full Dev evaluation

## Modal full Dev result, 3 October 2026

The saved step-4600 adapter was evaluated on an L40S against the full
official Dev manifest: **47,929 recordings, 124 speakers, 106.6167 hours**.
Using the competition's two-reference normalized `sclite`/SGML scorer, the
result is **WER 15.0411%** and **CER 10.1198%**. The result is saved locally in
`artifacts/parakeet_full_dev_step004600/results.json`; the same folder has
all 47,929 predictions in `predictions.csv`, the scorer output, run config,
and batch audit. The Modal run is
https://modal.com/apps/mlsys-conf/main/ap-DQ1rqsm1qoih9l3scn1ypP.

Inference used BF16 greedy TDT decoding with batches up to 32 and a padding
budget of 320 audio seconds. The eight-clip audit found one phrase changed
between batch and single-recording decoding, so this score describes the
recorded batch-32 inference setting. This local Dev result is not a
leaderboard submission. The separate local latency benchmark below remains
available and has not been started.

Prepared on 3 October 2026. Evaluation has **not** started. No local GPU was
initialized during preparation. Parakeet reached its configured early stopping
at update 4800 during preparation, after five checks without the required
0.001 heldout-loss improvement; it was not manually stopped or restarted.
Qwen was stopped by the user and its local polling watcher was stopped too.
Parakeet's final Dev-200 result is WER 17.2556%, CER 11.4471%, compared with
the baseline's 24.4688% and 16.7048%. These are the existing quick sample
scores, not full Dev measurements. The completed download watcher also saved
`artifacts/lora_l40s_b32_parallel_track1.zip`.

## Saved adapter

- Run: `lora_l40s_b32_parallel`.
- Immutable snapshot: `trained_models/parakeet_ultra/lora_l40s_b32_parallel/step_004600/`.
- Adapter files: `adapter/adapter_config.json` and `adapter/adapter_model.safetensors`.
- Saved step: **4600**, selected by lowest heldout Train validation loss:
  **0.4673398027310032**. This is the trainer's `best_adapter`, whose selection
  criterion is heldout loss. Training may save a newer best adapter later.
- Rank 8, alpha 16, encoder q/v LoRA: 96 tensors, 786,432 parameters.
- Repeated downloads matched byte for byte; every tensor passed a CPU
  finiteness check. Adapter/model/config SHA-256 hashes, selection history,
  and capture time are saved in `snapshot.json` and `train_log.jsonl`.
- Adapter weight SHA-256:
  `3adc51040689e7200e72e8b9fe1f4c5a719a940ff511677bb6706f8515bbba2c`.
- Base weights are already local in `parakeet-ultra/` (1,255,353,386 bytes).
  The base and adapter stay separate and are loaded together using PEFT.

To capture a later best snapshot without stopping Modal training:

```bash
CUDA_VISIBLE_DEVICES='' /home/vanshnawander/miniconda3/envs/fi-bench/bin/python scripts/submission/download_parakeet_best.py
```

The helper retries if the best step or adapter bytes change during capture.
Existing snapshots are preserved. `local_parakeet_dev/snapshot_path.json`
points to the selected snapshot for the evaluation command.

## Full Dev data and scoring

`local_parakeet_dev/Dev_full.csv` contains the **47,929 official Dev recordings**
from **124 speakers**, totaling **106.6166 hours**. WAV headers were checked:
16 kHz, mono, PCM16. Durations range from 1.13 to 180.12 seconds. No duration,
token-count, transcript-complexity, or training eligibility filter is applied.

The local directory contains 48,249 recordings. The 320 recordings outside
the official Dev manifest are listed in `local_only_recordings.csv` and do
not enter the official Dev score. Local filenames end in `_16kHz.wav`;
they are explicitly mapped to the official IDs without this suffix.
All official IDs have matching local audio and duration within 0.02 seconds.

The downloaded official source is `Dev_official_source.csv`, from
`research-release/SAPC2-train-dev/manifest/Dev.csv`. Its row order and already
normalized dual references are preserved. Raw JSON metadata differs from the
official raw reference on 4,078 rows; the official references are used.
`reference_metadata_differences.json` lists these IDs. This avoids silently
scoring against a different annotation source.

WER/CER use the supplied competition `utils/evaluate.py` pipeline:
hypothesis normalization, two `sclite` alignments, SGML reconstruction with
UNK handling, and the competition's independent minimum-over-two-reference
word/character metrics, including per-recording clipping. All 47,929
predictions are required before a full score can be written. These are local
Dev results, not a leaderboard submission.

The [NIST SCTK source](https://github.com/usnistgov/SCTK) was built locally at
commit `9688a26882a688132a5e414cadcb4c19b6fffaba`; `sclite` is available in
`external/SCTK/bin/`. It is not installed system-wide.

## Local latency protocol

Parakeet Ultra's current inference path processes the complete recording.
The local benchmark measures **offline decoding latency**, with batch size 1:

| Field | Definition |
| --- | --- |
| `ttft_sec` | First nonempty text observed from the generation streamer, measured from the full-WAV request start. Includes WAV reading, feature extraction, GPU transfer, encoder, and decoding up to that text. |
| `ttlt_sec` | Final transcript returned minus the same request start. Audio is fully available at request start, so this is completion delay after audio availability. |
| `first_token_sec`, `last_token_sec` | First and last generated nonblank, nonspecial token observed on the CPU, relative to request start. |
| `buffered_ttft_from_audio_start_sec` | Audio duration plus offline TTFT: a calculated estimate for a system that buffers the full recording before inference. No real-time playback is simulated. |
| `rtf` | Completion time divided by recording duration. |

The streamer observes actual generated tokens through Transformers'
[generation streamer interface](https://huggingface.co/docs/transformers/main/en/internal/generation_utils).
Decoder-start IDs, blanks, and whitespace do not count as first text.
Empty transcripts have null TTFT and remain included in accuracy and TTLT.
The observer decodes each cumulative token prefix; that CPU overhead is
included. Its final text must match the generated transcript exactly.

GPU work is synchronized at request start and completion. Two synthetic
warmups are excluded from the measured records; model loading is also
excluded. Per-recording latencies, mean, p50/p90/p95/p99, aggregate RTF,
empty-output count, and peak allocated GPU memory are saved. Batch size 1
provides per-request latency rather than throughput batch timings.

These measurements are **not the competition's Track 2 streaming latency**:
that protocol sends 100 ms chunks in real time, uses the speech-start MFA
alignment for TTFT, and imposes CPU execution. The current adapter and
wrapper do not implement that streaming interface.

## Start later, when the GPU is free

From the repository root, this command performs inference, then scoring:

```bash
bash scripts/evaluation/run_parakeet_full_dev.sh
```

To lock evaluation to this exact captured step even after downloading newer
snapshots:

```bash
bash scripts/evaluation/run_parakeet_full_dev.sh \
  --snapshot trained_models/parakeet_ultra/lora_l40s_b32_parallel/step_004600/snapshot.json
```

Use `--device cuda:1` to choose another visible GPU. The script uses the
fi-bench Python and staged Transformers 5.16.1, tokenizers 0.23.2,
safetensors 0.8.0, PEFT 0.20.0, torch 2.9.1, and local torchmetrics 1.8.2.
The shared fi-bench environment was not upgraded. Model loading is offline.

Resume an interrupted evaluation with the **same command**. Already decoded
IDs are skipped. A partial final JSONL record is archived and recovered;
duplicate IDs, corrupt earlier records, and changed weights/data/settings
are rejected. An exclusive output lock prevents two evaluators from writing
the same result directory. The future run reports an ETA every 25 recordings.
If a long clip exceeds local GPU memory, the process fails without skipping
that recording; existing predictions remain available for resume.

Run stages separately if desired:

```bash
# CPU-only readiness check, no inference:
CUDA_VISIBLE_DEVICES='' /home/vanshnawander/miniconda3/envs/fi-bench/bin/python scripts/evaluation/local_parakeet_full_dev.py check

# Start GPU inference only when ready:
/home/vanshnawander/miniconda3/envs/fi-bench/bin/python -u scripts/evaluation/local_parakeet_full_dev.py infer

# CPU-only scoring after all recordings are decoded:
CUDA_VISIBLE_DEVICES='' /home/vanshnawander/miniconda3/envs/fi-bench/bin/python scripts/evaluation/local_parakeet_full_dev.py score
```

Default result directory: `local_parakeet_dev/step_004600/`.

- `evaluation_config.json`: weights, dataset, code/dependency hashes, GPU,
  precision, decoder settings, warmup count, and timing protocol.
- `predictions.jsonl`: durable per-recording text and latency, used for resume.
- `predictions.csv`: competition decoder output format.
- `wer_cer.json`: full Dev word/character scores from the supplied pipeline.
- `latency.json`: latency and memory summary.
- `results.json`: combined results and reproducibility information.
- `sclite/`: normalized hypotheses and alignment output.

## Verification completed

Eight CPU-only synthetic regression checks passed: first-text timing,
empty-output timing, interrupted-tail recovery, duplicate/corrupt-log
rejection, missing-newline recovery, official ID/reference/order mapping
including long recordings, percentile summaries, complete-set scoring
guards, and real `sclite` plus competition SGML/UNK scoring on synthetic text.
Python compilation, shell syntax, dependency imports, model hashes, and
full Dev file availability were checked. The real checkpoint has not been
loaded for GPU inference; actual GPU decoding and latency measurement remain
for the explicitly requested future run.
