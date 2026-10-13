"""Self-contained Cohere Transcribe Track 1 whole-recording inference."""
from pathlib import Path
import sys
import wave

sites = sorted(Path('/opt/sapc_cohere_venv/lib').glob('python*/site-packages'))
if sites:
    if len(sites) != 1:
        raise RuntimeError('Expected one isolated dependency environment')
    sys.path.insert(0, str(sites[0]))

import numpy as np
import torch
from transformers import AutoProcessor, CohereAsrForConditionalGeneration
from cohere_decoding import reassemble_english


class Model:
    def __init__(self):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Track 1 requires a CUDA GPU supporting BF16')
        folder = Path(__file__).resolve().parent / 'base_model'
        for name in ('config.json', 'model.safetensors', 'tokenizer.json', 'preprocessor_config.json'):
            if not (folder / name).is_file():
                raise FileNotFoundError(folder / name)
        self.processor = AutoProcessor.from_pretrained(str(folder), local_files_only=True)
        self.model = CohereAsrForConditionalGeneration.from_pretrained(
            str(folder), local_files_only=True, dtype=torch.float32).to('cuda').eval()

    def predict(self, wav_path: str) -> str:
        with wave.open(str(wav_path), 'rb') as stream:
            if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000, 1, 2):
                raise ValueError('Expected 16 kHz mono PCM16 WAV')
            frames = stream.getnframes()
            samples = np.frombuffer(stream.readframes(frames), dtype='<i2')
        if len(samples) != frames:
            raise ValueError('Truncated WAV')
        audio = samples.astype(np.float32) / 32768.
        inputs = self.processor([audio], sampling_rate=16000, language='en',
                                punctuation=True, return_tensors='pt')
        chunks = inputs.pop('audio_chunk_index')
        inputs = inputs.to('cuda', dtype=torch.bfloat16)
        prompt = inputs['decoder_input_ids'].shape[1]
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            output = self.model.generate(**inputs, do_sample=False, num_beams=1,
                                         max_new_tokens=512, use_cache=True)
            if any(not (sequence[prompt:] == self.model.config.eos_token_id).any() for sequence in output):
                output = self.model.generate(**inputs, do_sample=False, num_beams=1,
                                             max_new_tokens=1000, use_cache=True)
        texts = reassemble_english(self.processor.tokenizer.decode(output, skip_special_tokens=True), chunks)
        if len(texts) != 1 or not isinstance(texts[0], str):
            raise RuntimeError('Expected one whole-recording transcription')
        return texts[0].strip()
