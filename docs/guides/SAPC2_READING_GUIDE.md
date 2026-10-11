# SAPC2 speech accessibility challenge: reading guide and 100-file dev check

## What this workspace contains

The `dev/` and `train/` directories contain 16 kHz WAV files and speaker JSON metadata. Each JSON `Files` entry links a `Filename` to a human transcript at `Prompt.Transcript`. The `SAPC-template/` directory contains the competition preprocessing, example submissions, local decoders, and scoring code. The two downloaded checkpoints are `parakeet-ultra/` and `moonshine-streaming-med/`.

The template calls this challenge **SAPC2**. Its two tracks share ASR accuracy scoring but have different inference contracts:

| Track | Submission method | Evaluation environment | Additional requirement |
|---|---|---|---|
| 1: unconstrained ASR | `Model.predict(wav_path) -> str` | GPU (template states one A100 80 GB) | Transcribe an entire WAV file. |
| 2: streaming ASR | `set_partial_callback`, `reset`, `accept_chunk`, `input_finished` | CPU only | Consume 16 kHz mono float32 audio in 100 ms chunks, emit partials, and finish promptly. |

See [`track1_starting_kit/README.md`](../../SAPC-template/track1_starting_kit/README.md), [`track2_starting_kit/README.md`](../../SAPC-template/track2_starting_kit/README.md), and their `local_decode.py` files for the exact interfaces. Track 2's local decoder runs an accuracy pass and a separate real-time simulated pass for partial-result timing.

## Quick dev result (26 September 2026)

I selected **100 recordings from 100 distinct dev speakers**, one per speaker, by a fixed SHA-256 ordering. All are 16 kHz mono PCM WAVs between 0.5 and 30 seconds. The sample totals **743.442 seconds (12.39 minutes)**. Both models saw the same files. This is a speaker-balanced smoke test, so it does not estimate the full Dev score with high precision and may differ from a uniformly sampled utterance set.

| Local checkpoint | WER ↓ | CER ↓ | Exact normalized transcript | Empty output |
|---|---:|---:|---:|---:|
| Parakeet Ultra | **22.65%** | **15.71%** | 40/100 | 2/100 |
| Moonshine Streaming medium | **48.33%** | **40.55%** | 32/100 | 30/100 |

WER is word edits divided by reference words; CER is character edits divided by reference characters, including spaces. Lower is better. The exact-match column counts a hypothesis matching either normalized reference. The Parakeet result used the checkpoint's **blank token** as its decoder start token; using its padding token incorrectly omitted the beginning of many utterances.

Scoring follows the template's English text normalization and per-utterance **minimum of two references**: one retains annotated disfluencies and one removes parenthesized disfluencies. WER and CER choose the better reference independently and clip each recording's edit count at its reference length. `sclite` was not installed here, so this quick check uses local edit distance instead of the template's SGML alignment and special `unk` handling. None of the selected raw references contained `unk`. Treat these as **rough local metrics, not official challenge scores**.

The Moonshine run used Hugging Face Transformers to generate from **each complete WAV file**. It measures whole-file transcription accuracy of the downloaded streaming-capable checkpoint, not true chunked streaming behavior. No latency result is claimed. Its 30 empty outputs deserve inspection before deciding whether the checkpoint is suitable for Track 2.

Parakeet Ultra was loaded through Transformers with a manually constructed 128-bin feature extractor because the downloaded directory has no processor/preprocessor config. Its VAD head weights were unused by that loader. The [model author recommends Photon for inference](https://huggingface.co/moondream/parakeet-ultra), so a Photon run could produce a different WER. The result is useful for initial model comparison, not a verified Photon or Codabench result.

## Files produced and how to reproduce

- `quick_dev_results/dev_100.csv`: selected IDs, paths, durations, and reference text.
- `quick_dev_results/parakeet_predictions.csv` and `moonshine_predictions.csv`: raw transcripts in the template's `id,raw_hypos` format (plus inference seconds).
- `quick_dev_results/parakeet_details.csv` and `moonshine_details.csv`: normalized references, predictions, and per-file error counts for inspection.
- `quick_dev_results/parakeet_metrics.json` and `moonshine_metrics.json`: aggregate results.
- `scripts/evaluation/quick_dev_eval.py`: deterministic sampler, local inference, and quick scorer.

In a Python environment with CUDA PyTorch, Transformers 5.16.1, NumPy, librosa, and compatible tokenizers/safetensors, run from this workspace root:

```bash
python scripts/evaluation/quick_dev_eval.py prepare
python scripts/evaluation/quick_dev_eval.py infer --model parakeet
python scripts/evaluation/quick_dev_eval.py infer --model moonshine
python scripts/evaluation/quick_dev_eval.py score --model parakeet
python scripts/evaluation/quick_dev_eval.py score --model moonshine
```

Inference appends to its prediction CSV and resumes by ID. To start a fresh inference run, first move its existing prediction CSV to another filename. The current machine used its `fi-bench` CUDA environment and temporarily staged a newer local Transformers build in `/tmp/sapc_transformers_516`; that temporary path is not a permanent dependency setup.

## How the template is organized

1. [`preprocess.sh`](../../SAPC-template/preprocess.sh) configures environment paths, extracts archives, generates 16 kHz audio/manifests, and optionally builds a streaming latency subset. Its `DATA_ROOT`, `PROJ_ROOT`, and environment placeholders need configuration for this machine. The files here are already 16 kHz WAVs, but there is **no prepared `manifest/Dev.csv`** in this workspace.
2. [`utils/manifest.py`](../../SAPC-template/utils/manifest.py) combines speaker JSON transcripts with a split-list `Dev.txt` into `id`, `speaker`, `etiology`, `audio_filepath`, `duration`, and `text`. The normalizer adds the two reference columns. The official full-manifest route requires the challenge's split-list file and matching directory layout; the quick sampler reads the local `dev/` tree directly.
3. [`track1_starting_kit/local_decode.py`](../../SAPC-template/track1_starting_kit/local_decode.py) loads a submission `Model` once, calls `predict()` for each manifest WAV, and writes `id,raw_hypos`.
4. [`track2_starting_kit/local_decode.py`](../../SAPC-template/track2_starting_kit/local_decode.py) feeds 1,600-sample chunks to `accept_chunk()` and collects `input_finished()` text for accuracy. Its second pass sends chunks at 100 ms intervals and records partial callbacks and final timing.
5. [`evaluate.sh`](../../SAPC-template/evaluate.sh) prepares reference `.trn` files, normalizes hypotheses, invokes SCTK `sclite`, and computes min-two-reference WER/CER. For Track 2 it also calls latency and stable-prefix scripts. `DATA_ROOT`, `PROJ_ROOT`, and `SCTK_DIR` are placeholders to set.
6. [`generate_streaming_subset.sh`](../../SAPC-template/steps/preprocess/generate_streaming_subset.sh) builds `Dev_streaming.csv` for latency tests: 3–30 s duration filter, VAD, Montreal Forced Aligner speech timing, agreement/tail-gap filters, then one recording per speaker. This is **different from the 100-file sample here**. Latency uses `mfa_speech_start` in that manifest.

Track 2's [`compute_latency.py`](../../SAPC-template/utils/compute_latency.py) reports time to first text (TTFT), time to a stable first word, and time from oracle audio end to final text (TTLT), with median and high-percentile summaries. The partial-result JSON and `mfa_speech_start` values are required for comparable latency measurement.

## What to do next

For **Track 1**, wrap Parakeet Ultra in `Model.predict(wav_path)`, settle on an inference engine, and package `model.py`, dependency setup, and model files for the challenge runtime. The bundled Parakeet example uses a *different* NVIDIA v2 checkpoint and cannot simply be submitted unchanged for Ultra. Compare the wrapper's output with this sample, then score a larger official Dev manifest with the template's `sclite` pipeline.

Parakeet Ultra has since been fine-tuned with encoder LoRA on the local train set. The first 1000 updates reduced WER from 22.78% to 20.28% on the same 100 dev recordings under a consistent bfloat16 loader. See [`FINETUNING.md`](FINETUNING.md) for the script, data split, checkpoints, and measured CER change.

For **Track 2**, implement Moonshine's five-method CPU interface with real 100 ms chunk processing and meaningful partial callbacks. The present Transformers whole-clip path is only an accuracy probe. The [Moonshine Streaming model documentation](https://huggingface.co/docs/transformers/en/model_doc/moonshine_streaming) describes the architecture; the [Moonshine Voice streaming API](https://github.com/moonshine-ai/moonshine/blob/main/python/README.md) is another implementation route to examine. Verify that whichever runtime you choose loads this *medium* checkpoint and works on CPU within the competition time limit. Run the template's two-pass local decoder and latency subset after the adapter exists.

Finally, inspect the per-file errors, especially Moonshine's empty outputs and short/atypical speech. Use the full official Dev manifest for model selection and keep any tuning separate from a final held-out evaluation.
