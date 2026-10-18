"""Self-contained BF16 merged Cohere LoRA Track 1 whole-recording inference."""
from pathlib import Path
import sys
import wave

sites=sorted(Path('/opt/sapc_cohere_venv/lib').glob('python*/site-packages'))
if sites:
    if len(sites)!=1: raise RuntimeError('Expected one isolated dependency environment')
    sys.path.insert(0,str(sites[0]))

import numpy as np
import torch
from transformers import AutoProcessor,CohereAsrForConditionalGeneration
from cohere_decoding import reassemble_english


class Model:
    def __init__(self):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('Track 1 requires BF16-capable CUDA')
        folder=Path(__file__).resolve().parent/'base_model'
        self.processor=AutoProcessor.from_pretrained(str(folder),local_files_only=True)
        self.model=CohereAsrForConditionalGeneration.from_pretrained(
            str(folder),local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()

    def predict(self,wav_path: str) -> str:
        with wave.open(str(wav_path),'rb') as stream:
            if (stream.getframerate(),stream.getnchannels(),stream.getsampwidth())!=(16000,1,2):
                raise ValueError('Expected 16 kHz mono PCM16 WAV')
            frames=stream.getnframes(); audio=np.frombuffer(stream.readframes(frames),dtype='<i2')
        if len(audio)!=frames: raise ValueError('Truncated WAV')
        inputs=self.processor([audio.astype(np.float32)/32768.],sampling_rate=16000,
                              language='en',punctuation=True,return_tensors='pt')
        chunks=inputs.pop('audio_chunk_index'); prompt=inputs['decoder_input_ids'].shape[1]
        texts=[]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for index in range(len(chunks)):
                chunk={k:v[index:index+1].to('cuda',dtype=torch.bfloat16) if v.is_floating_point()
                       else v[index:index+1].to('cuda') for k,v in inputs.items()}
                output=self.model.generate(**chunk,do_sample=False,num_beams=1,max_new_tokens=512,use_cache=True)
                if not (output[0,prompt:]==self.model.config.eos_token_id).any():
                    output=self.model.generate(**chunk,do_sample=False,num_beams=1,max_new_tokens=1000,use_cache=True)
                texts.append(self.processor.tokenizer.decode(output[0],skip_special_tokens=True))
        result=reassemble_english(texts,chunks)
        if len(result)!=1: raise RuntimeError('Expected one original recording')
        return result[0].strip()
