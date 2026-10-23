"""Standalone Cohere epoch export with explicitly selected deterministic decoding."""
from pathlib import Path
import json
import sys
import wave

sites=sorted(Path('/opt/sapc_cohere_venv/lib').glob('python*/site-packages'))
if sites:
    if len(sites)!=1:raise RuntimeError('Expected one isolated dependency environment')
    sys.path.insert(0,str(sites[0]))

import numpy as np
import torch
from transformers import AutoProcessor,CohereAsrForConditionalGeneration
from cohere_decoding import reassemble_english
from decoding_runtime import encode,generate,to_device


class Model:
    def __init__(self):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('This Cohere Track 1 package requires BF16-capable CUDA')
        root=Path(__file__).resolve().parent
        self.settings=json.loads((root/'decoding_config.json').read_text())
        if self.settings['do_sample'] is not False or self.settings['num_beams'] not in (1,2,4):
            raise ValueError('Unexpected decoding settings')
        torch.set_num_threads(4)
        self.processor=AutoProcessor.from_pretrained(root/'base_model',local_files_only=True)
        self.model=CohereAsrForConditionalGeneration.from_pretrained(root/'base_model',local_files_only=True,
            dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()

    def predict(self,wav_path: str) -> str:
        with wave.open(str(wav_path),'rb') as f:
            if (f.getframerate(),f.getnchannels(),f.getsampwidth())!=(16000,1,2):
                raise ValueError('Expected 16 kHz mono PCM16 WAV')
            frames=f.getnframes();audio=np.frombuffer(f.readframes(frames),dtype='<i2')
        if len(audio)!=frames:raise ValueError('Truncated WAV')
        inputs=self.processor([audio.astype(np.float32)/32768.],sampling_rate=16000,language='en',punctuation=True,return_tensors='pt')
        chunks=inputs.pop('audio_chunk_index');texts=[]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for index in range(len(chunks)):
                chunk=to_device(inputs,index,index+1);encoded,_=encode(self.model,chunk)
                prompt=chunk['decoder_input_ids'].shape[1]
                sequences,_=generate(self.model,chunk,encoded,self.settings['num_beams'],self.settings['length_penalty'],self.settings['max_new_tokens'])
                sequence=sequences[0]
                if self.model.config.eos_token_id not in sequence[prompt:]:
                    sequences,_=generate(self.model,chunk,encoded,self.settings['num_beams'],self.settings['length_penalty'],self.settings['retry_max_new_tokens'])
                    sequence=sequences[0]
                texts.append(self.processor.tokenizer.decode(sequence,skip_special_tokens=True))
                del chunk,encoded
        result=reassemble_english(texts,chunks)
        if len(result)!=1:raise RuntimeError('Expected one original recording')
        return result[0].strip()
