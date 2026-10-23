"""SAPC2 Track 1 interface for the fine-tuned Cohere Transcribe model (GPU, whole recordings).

Decoding policy (the same one the Dev scores on the model card were measured with)
  - Weights and computation in BF16; one recording at a time.
  - Cohere's native long-audio handling: recordings longer than 35 s are split into 35 s
    chunks with 5 s overlap by the processor, the chunk texts are reassembled in order.
    Shorter recordings are decoded whole. Decoding in shorter chunks measured worse on Dev.
  - Generation budget per chunk: 32 + 12 tokens per second of audio, about three times what
    speech needs, so a runaway decode still ends and a long chunk is never cut short.
  - Beam width is read from decoding.json next to this file ({"beams": N}); default 1.

Environment: the venv that setup.sh creates (pinned torch/transformers) is put first on
sys.path so the evaluator's own packages are not used for inference.
"""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sites = sorted(Path('/opt/sapc_cohere_venv/lib').glob('python*/site-packages'))
if sites:
    if len(sites) != 1:
        raise RuntimeError('Ambiguous submission environment')
    sys.path.insert(0, str(sites[0]))

import numpy as np

SAMPLE_RATE = 16000
CLIP_SECONDS = 35.0          # Cohere's shipped chunk length for long audio
TOKENS_BASE = 32
TOKENS_PER_SECOND = 12


def read_wav(path):
    """Float32 mono 16 kHz samples from a WAV file (any PCM width; stereo is averaged)."""
    import soundfile
    audio, rate = soundfile.read(str(path), dtype='float32', always_2d=True)
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        import librosa
        audio = librosa.resample(audio, orig_sr=rate, target_sr=SAMPLE_RATE)
    return np.ascontiguousarray(audio, dtype=np.float32)


class Model:
    def __init__(self):
        import torch
        from transformers import AutoProcessor, CohereAsrForConditionalGeneration
        if not torch.cuda.is_available():
            raise RuntimeError('This submission needs a CUDA GPU')
        folder = HERE / 'base_model'
        for name in ('config.json', 'model.safetensors', 'tokenizer.json'):
            if not (folder / name).is_file():
                raise FileNotFoundError(folder / name)
        settings = json.loads((HERE / 'decoding.json').read_text()) if (HERE / 'decoding.json').exists() else {}
        self.beams = int(settings.get('beams', 1))
        self.processor = AutoProcessor.from_pretrained(str(folder), local_files_only=True)
        self.processor.feature_extractor.max_audio_clip_s = CLIP_SECONDS
        self.model = CohereAsrForConditionalGeneration.from_pretrained(
            str(folder), local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
        self.model.generation_config.max_length = None
        self.max_new_tokens = int(TOKENS_BASE + TOKENS_PER_SECOND * CLIP_SECONDS)

    def predict(self, wav_path: str) -> str:
        import torch
        audio = read_wav(wav_path)
        if len(audio) == 0:
            return ''
        inputs = self.processor([audio], sampling_rate=SAMPLE_RATE, language='en', punctuation=True,
                                return_tensors='pt')
        chunks = inputs.pop('audio_chunk_index')          # (recording index, chunk index or None) per chunk
        inputs = inputs.to('cuda')
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                         num_beams=self.beams, length_penalty=1.0, use_cache=True)
        texts = self.processor.tokenizer.batch_decode(output, skip_special_tokens=True)
        pieces = sorted((-1 if chunk is None else chunk, text.strip()) for (_, chunk), text in zip(chunks, texts))
        return ' '.join(text for _, text in pieces if text)
