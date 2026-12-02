---
language:
- en
license: cc-by-4.0
library_name: nemo
base_model: nvidia/stt_en_fastconformer_hybrid_large_streaming_multi
pipeline_tag: automatic-speech-recognition
tags:
- automatic-speech-recognition
- streaming
- cache-aware-streaming
- fastconformer
- rnnt
- nemo
- dysarthric-speech
- atypical-speech
- speech-accessibility
---

# SAPC streaming FastConformer 114M (c5 latency soup)

A small **CPU-friendly, truly streaming** English ASR model for dysarthric and other atypical speech,
fine-tuned for the Speech Accessibility Project Challenge (SAPC). It is the best **accuracy–latency
trade-off** of our experiments so far: 13.45% WER / 9.18% CER on the full SAPC Dev set with 160 ms chunks,
and a median time to the first stable word of 0.76 s.

- Architecture: NeMo FastConformer hybrid RNN-T/CTC, 114M parameters, cache-aware streaming
  (left context 70 frames = 5.6 s; right context 1 frame → 160 ms chunks, or 6 frames → 560 ms chunks).
- Decoding: **greedy RNN-T** (no beam search, no language model).
- Weights: uniform average ("model soup") of 10 fine-tuned runs (details below).

## Results on SAPC Dev (full Dev set: 47,929 utterances, 106.6 h)

Greedy RNN-T decoding, true chunk-by-chunk streaming. WER and CER use the SAPC normalizer, with each
utterance scored against its best reference.

| Chunk (right context) | WER % | CER % |
|---|---|---|
| **160 ms** (`[70, 1]`) | **13.45** | **9.18** |
| 560 ms (`[70, 6]`) | 12.90 | 8.85 |

By etiology:

| Etiology | Utterances | WER 160 ms | CER 160 ms | WER 560 ms | CER 560 ms |
|---|---|---|---|---|---|
| Parkinson's disease | 14,543 | 8.34 | 4.91 | 7.96 | 4.73 |
| ALS | 10,232 | 12.37 | 8.97 | 11.83 | 8.70 |
| Stroke | 3,963 | 14.27 | 9.67 | 13.67 | 9.18 |
| Down syndrome | 7,719 | 18.64 | 12.72 | 18.05 | 12.31 |
| Cerebral palsy | 11,472 | 22.53 | 16.57 | 21.63 | 15.93 |
| **All** | **47,929** | **13.45** | **9.18** | **12.90** | **8.85** |

### Latency (SAPC Track 2 streaming harness, CPU)

Measured on 114 Dev recordings streamed in real time; times are from the start of speech
(forced-alignment onset).

| Chunk | Median TTFT-stable | p90 TTFT-stable | Median TTFT | Median TTLT |
|---|---|---|---|---|
| **160 ms** | **0.762 s** | 1.535 s | 0.745 s | 0.110 s |
| 560 ms | 0.989 s | 1.928 s | 0.975 s | 0.110 s |

TTFT-stable is the time until the first partial word that is never revised later; TTLT is the time
from the end of the audio to the final transcript. About 0.40 s of TTFT is the speaker's own time to say
the first word. On a consumer x86 CPU, one 160 ms streaming step takes about 49 ms with 4 threads (roughly
0.3× real time).

## Training

- **Base model:** `nvidia/stt_en_fastconformer_hybrid_large_streaming_multi`, first fine-tuned on
  SAPC Train in earlier rounds of this project.
- **Ten fine-tuned members** (16,000 steps each, AdamW, LR 5e-5 (one at 1e-4), effective batch of about 60 s × 6,
  EMA 0.9995), all trained with multi-lookahead contexts `[70, 1]` (and `[70, 6]` for most), and with an
  RNN-T **delay penalty** (λ 0.005–0.01, mostly 0.0075) that makes the model emit words earlier.
- **Training data:**
  - SAPC Train audio with its verbatim transcripts.
  - The same SAPC Train audio with transcripts produced by a larger offline teacher model
    (sequence-level knowledge distillation).
  - LibriSpeech train-clean-100.
  - Per-etiology sampling shares that oversample cerebral palsy and Down syndrome.
  - Speed (0.8–1.2×) and volume augmentation on the dysarthric speech.
- **Model soup:** the released weights are the plain average of the ten members' weights. On a
  1,000-utterance Dev subset the soup was 0.27 WER better at 160 ms than its best member.

No synthetic speech was used for this model. No training or evaluation data is distributed with it.

## Usage

```python
from huggingface_hub import hf_hub_download
import nemo.collections.asr as nemo_asr

path = hf_hub_download("vanshnawander/sapc2-streaming-fastconformer-114m", "model.nemo")
model = nemo_asr.models.ASRModel.restore_from(path, map_location="cpu")
model.encoder.set_default_att_context_size([70, 1])   # 160 ms chunks; [70, 6] for 560 ms
model.change_decoding_strategy(decoder_type="rnnt")   # greedy RNN-T head
print(model.transcribe(["audio_16khz_mono.wav"]))
```

For true streaming, feed audio chunk by chunk through NeMo's cache-aware streaming API
(`conformer_stream_step`) with the same context size.

## Limitations

- WER is still much higher for cerebral palsy (22.5%) and Down syndrome (18.6%) than for Parkinson's
  disease (8.3%).
- English only, 16 kHz mono audio.
- Tuned on SAPC read and spontaneous speech; other domains are not evaluated here.
- Latency numbers come from the SAPC Track 2 harness on one CPU and depend on hardware and threads.
