CPU streaming FastConformer-CTC

The generated submission contains model.nemo, runtime.json, model.py and
pretrained_ctc_stream.py. Run setup.sh, then use the five-method Track 2 Model API.
Input is mono float32 PCM at 16 kHz; the official decoder delivers 100 ms chunks.

This pure CTC model adapts NVIDIA's pretrained hybrid medium FastConformer:
https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_medium_streaming_80ms
Revision: 4207369a331fbeb613ec686cba970c2f76f8c30d. Original weights are licensed
CC BY 4.0: https://creativecommons.org/licenses/by/4.0/
Changes: removed RNNT head, retained CTC head, adapted the encoder and CTC head
to SAPC2 Train with human labels and filtered transcripts from the selected
Cohere teacher, and explicitly trained zero/80 ms attention lookahead.

The accompanying evaluation report states sample scope, WER/CER, measured CPU
chunk latency and official paced streaming latency. The model name alone is
not evidence of an 80 ms end-to-end delay. Frontend, chunking, speech content
and computation all contribute to observed latency.
