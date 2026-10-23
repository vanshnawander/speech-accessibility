---
license: cc-by-nc-4.0
language: en
library_name: transformers
tags: [automatic-speech-recognition, dysarthric-speech, speech-accessibility, sapc2, cohere]
---

# Cohere Transcribe (2B) for dysarthric speech: full-weight SFT, duration-balanced epoch, step 1200 (SAPC2)

Fine-tuned for the Speech Accessibility Project Challenge 2 (SAPC2): English speech from
speakers with ALS, cerebral palsy, Down syndrome, Parkinson's disease and stroke.
Continued full-weight SOAP fine-tuning (peak LR 5e-6, cosine, duration-balanced sampling with a repeat cap of 2, 256 recordings per update, BatchNorm frozen) from the step-1000 checkpoint published as sapc2-cohere-transcribe-sft. Step 1200 was the best Dev-1000 point of the run at the time of upload. Weights are FP32 (8.3 GB); license follows the base model (CC-BY-NC-4.0).

## Dev evaluations

Dev-1000 is a fixed 1,000-recording subset of the official Dev set (ids chosen by hash). Scores
use the competition normalizer against the better of the two references; they are within
about 0.1 points of the official SCTK scorer on the same predictions.
Best: step 1200 at 7.37% WER / 4.64% CER.

| step | Dev-1000 WER | CER | best so far |
|---:|---:|---:|:---:|
| 0 | 7.58% | 4.82% | yes |
| 200 | 7.79% | 4.93% |  |
| 400 | 7.79% | 4.88% |  |
| 600 | 7.79% | 4.82% |  |
| 800 | 7.81% | 4.98% |  |
| 1000 | 7.51% | 4.69% | yes |
| 1200 | 7.37% | 4.64% | yes |
| 1400 | 7.56% | 4.81% |  |
| 1600 | 7.50% | 4.81% |  |
| 1800 | 7.64% | 4.87% |  |
| 2000 | 7.70% | 4.87% |  |
| 2200 | 7.49% | 4.74% |  |
| 2400 | 7.59% | 4.78% |  |

Starting checkpoint on full Dev (47,929 recordings, beam 4): 8.33% WER / 5.60% CER. Dev-1000 moves about +/-0.2 points between evaluations at this level; the table above shows every evaluation of the run.

## Training recipe

```json
{
  "objective": "sft",
  "init": "/runs/experiments/asr_balanced_fast_rl_20261021_v2/cohere/snapshots/step_0001000",
  "peak_lr": 5e-06,
  "epochs": 1,
  "balanced": true,
  "balance_max_repeats": 2,
  "policy": {
    "max_items": 256,
    "padded_seconds": 2048,
    "attention_cost": 60000,
    "decoder_tokens": 32768,
    "accumulation": 1
  },
  "seed": 20261102
}
```

Optimizer: blocked SOAP (Adam in a Shampoo eigenbasis), FP32 weights with BF16 autocast.
Code: the `moonshine` package in the project repository (training, distillation, RL and
evaluation), with resumable checkpoints.

## Files

Hugging Face format (`config.json`, `model.safetensors`, tokenizer/processor files). Load with
`transformers` (`MoonshineForConditionalGeneration` or `CohereAsrForConditionalGeneration`).
