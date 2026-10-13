"""Track 1 inference matching the refinement evaluator's FP32 weights and BF16 computation."""
from pathlib import Path
import sys
import wave

sites = sorted(Path('/opt/sapc_ultra_venv/lib').glob('python*/site-packages'))
if sites:
    if len(sites) != 1:
        raise RuntimeError('Expected one submission dependency environment')
    sys.path.insert(0,str(sites[0]))

import numpy as np
import torch
from transformers import ParakeetFeatureExtractor, ParakeetForTDT, ParakeetProcessor, ParakeetTokenizer


class Model:
    """Load complete trained weights once and transcribe one competition WAV at a time."""

    def __init__(self):
        """Preserve master weights; inference uses the same autocast policy as Dev scoring."""
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Track 1 requires a CUDA GPU supporting bfloat16')
        folder = Path(__file__).resolve().parent/'base_model'
        for filename in ('config.json','model.safetensors','tokenizer.json'):
            if not (folder/filename).is_file():
                raise FileNotFoundError(folder/filename)
        self.model = ParakeetForTDT.from_pretrained(str(folder),local_files_only=True,
                                                   dtype=torch.float32).to('cuda').eval()
        self.model.generation_config.decoder_start_token_id = self.model.config.blank_token_id
        self.processor = ParakeetProcessor(
            feature_extractor=ParakeetFeatureExtractor(feature_size=128),
            tokenizer=ParakeetTokenizer.from_pretrained(str(folder),local_files_only=True))
        self.suppress_tokens = list(range(self.model.config.vocab_size,
            self.model.config.vocab_size+len(self.model.config.durations)))

    def predict(self,wav_path):
        """Decode all frames of a 16 kHz mono PCM16 WAV using native TDT stopping."""
        with wave.open(str(wav_path),'rb') as stream:
            if (stream.getframerate(),stream.getnchannels(),stream.getsampwidth()) != (16000,1,2):
                raise ValueError('Expected 16 kHz mono PCM16 WAV')
            frames = stream.getnframes()
            audio = np.frombuffer(stream.readframes(frames),dtype='<i2')
        if audio.size != frames:
            raise ValueError('Truncated WAV')
        audio = audio.astype(np.float32)/32768.
        inputs = self.processor(audio,sampling_rate=16000,return_tensors='pt',
                                return_attention_mask=True).to('cuda').to(dtype=torch.bfloat16)
        with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
            result = self.model.generate(**inputs,suppress_tokens=self.suppress_tokens)
        return self.processor.decode(result.sequences[0],skip_special_tokens=True).strip()
