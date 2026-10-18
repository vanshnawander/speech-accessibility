# Local Cohere Transcribe Dev evaluation

Use the downloaded `cohere-transcribe/` checkpoint and the audited
`local_parakeet_dev/Dev_full.csv` manifest. The local RTX 4050 has 6 GB of VRAM;
BF16 model weights fit, with native audio chunks decoded in bounded batches.
Model loading and inference are offline, using fi-bench and the existing staged
Transformers 5.16.1 dependencies. No packages are installed or upgraded.

The completed 500-recording baseline scored **15.75% WER and 10.71% CER**.
The sample includes 250 clips up to eight seconds and 250 longer clips,
including 50 over 35 seconds. It spans all 124 Dev speakers. On these same IDs,
saved fine-tuned Parakeet step-4600 predictions scored **14.45% WER and 9.35% CER**.
See `artifacts/cohere_local_dev500/REPORT.md` and `results.json` for duration
breakdowns and the two repetitive, generation-capped outputs included in scoring.

The completed full Dev baseline scored **18.58% WER and 12.65% CER** across all
47,929 official recordings. The same-set Parakeet step-4600 comparison scored
**15.04% WER and 10.12% CER**, exactly matching its earlier full Dev report.
Short clips up to eight seconds scored 22.55% WER / 15.28% CER for Cohere,
compared with Parakeet's 14.96% / 10.30%. Longer clips scored 15.77% / 10.75%,
compared with Parakeet's 15.10% / 9.99%.

The full run has exactly one prediction for every official Dev ID, with no
duplicates, omissions, or OOM fallback. Its 36 generation-capped and 11 empty
outputs remain included. Detailed scores and settings are saved under
`artifacts/cohere_local_full_dev_batched/`. Cohere is worth a controlled
fine-tuning run focused on short clips while retaining long clips in the
training mixture. These baseline results do not establish the eventual gain.

The short/long mixture deliberately differs from the full Dev distribution.
WER and CER are reference-length-weighted aggregate scores; the two groups do
not contribute equal metric weight. Treat this as a baseline and a fine-tuning
candidate assessment, rather than evidence of fine-tuning improvement.

All local scoring uses the competition's supplied normalized dual references,
normalization, SCTK, SGML/UNK handling, and clipped minimum-over-two-reference
metrics. Fine-tuned Parakeet is compared using its saved full Dev predictions
on exactly the same IDs, without rerunning the model.

Run the completed sample's scorer or create a fresh repeat:

```bash
PY=/home/vanshnawander/miniconda3/envs/fi-bench/bin/python
$PY scripts/evaluation/local_cohere_dev.py score
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $PY scripts/evaluation/local_cohere_dev.py run --output artifacts/cohere_local_dev500_repeat
```

The full local run uses all **47,929 recordings, 124 speakers, 106.6166 hours**,
with no duration/transcript filtering. Maximum duration is 180.12 seconds.
Run or resume the batched full Dev evaluator:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $PY -u scripts/evaluation/local_cohere_dev_batched.py run
```

Default output: `artifacts/cohere_local_full_dev_batched/`. The runner uses up to
16 recordings per processor call, a 120-second padding budget, and up to eight
native chunks per GPU call. OOM bisects the native chunk batch; a single-chunk
failure stops the run with prior predictions intact. Every recording remains
eligible. Each chunk allows 512 new tokens; unfinished chunks retry alone with
1000. Generation-capped outputs remain in accuracy scoring.

The benchmark on 16 short clips and the eight longest Dev recordings had no
OOM. Peak GPU allocation was 5.063 GB for the longest batch. Batch inference
was 6.35 times faster for short clips and 1.47 times faster for the longest
recordings than single-record decoding. Transcripts matched for 15/16 short
and 7/8 long recordings; full-set scores describe the recorded batched setting.
The benchmark and transcripts are retained in `batch_benchmark.json`.

The initial 1,052 single-record full Dev predictions were preserved when
switching execution to batching. `execution_history.json` records the original
settings, exact saved prediction hash, and transition. The complete result
therefore combines this single-record prefix and the subsequent batched outputs.
The finished 500-recording sample remains a separate evaluation.

`predictions.jsonl` is saved and fsynced after each batch. An output lock prevents
concurrent writers. Interrupted final JSONL tails are recovered by the existing
local evaluator helper; duplicate/foreign IDs and changed settings are rejected.
Resume uses the same command, weights, code, and output directory. `progress.json`
contains completed counts and an estimate based on the current session. Since
clips are processed by increasing duration, early estimates understate remaining
long-clip cost.

Once all predictions are present, the runner automatically produces `results.json`
with full, short, long, and duration-stratum official WER/CER for Cohere and the
saved Parakeet comparator. `scores/` retains all references, predictions, SCTK
alignments, and metrics. Timings are batch-amortized and are not per-request
latency or a competition streaming benchmark.
