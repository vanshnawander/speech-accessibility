import json
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'submissions/track1/cohere_beam'))
from decoding_runtime import encode,generate,to_device
import torch
from transformers import AutoProcessor,CohereAsrForConditionalGeneration
import soundfile as sf
out=ROOT/'artifacts/cohere_decoding_local_20261020'
torch.set_num_threads(4)
path=ROOT/'trained_models/cohere_transcribe/cohere_lora_20261014_v1/best_wer/base_model'
print('loading',flush=True)
processor=AutoProcessor.from_pretrained(path,local_files_only=True)
model=CohereAsrForConditionalGeneration.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
audio,sr=sf.read(ROOT/'cohere-transcribe/demo/voxpopuli_test_en_demo.wav',dtype='float32')
inputs=processor([audio],sampling_rate=sr,language='en',punctuation=True,return_tensors='pt');chunks=inputs.pop('audio_chunk_index')
chunk=to_device(inputs,0,1)
report={'gpu':torch.cuda.get_device_name(),'audio_seconds':len(audio)/sr,'checks':[]}
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
 encoded,seconds=encode(model,chunk)
 for b in (1,2,4):
  torch.cuda.reset_peak_memory_stats()
  sequences,elapsed=generate(model,chunk,encoded,b)
  entry={'beams':b,'encoder_seconds':seconds,'decoder_seconds':elapsed,'peak_allocated_gb':torch.cuda.max_memory_allocated()/1e9,'text':processor.tokenizer.decode(sequences[0],skip_special_tokens=True)}
  print(json.dumps(entry),flush=True);report['checks'].append(entry)
 # Check that encoder reuse gives exactly the native generation output.
 native=model.generate(**chunk,do_sample=False,num_beams=1,max_new_tokens=512,use_cache=True).cpu().tolist()
 reused,_=generate(model,chunk,encoded,1)
 assert native==reused,'Encoder reuse changed greedy generation'
 report['native_greedy_parity']=True
 # Probe a longer synthetic chunk; the main run checks actual full-length Dev recordings.
 audio_long=audio.repeat(4) # used only for a memory/integration probe, never scored.
 inputs=processor([audio_long],sampling_rate=sr,language='en',punctuation=True,return_tensors='pt');inputs.pop('audio_chunk_index');chunk=to_device(inputs,0,1)
 encoded,seconds=encode(model,chunk)
 torch.cuda.reset_peak_memory_stats();sequences,elapsed=generate(model,chunk,encoded,4,maximum=512)
 report['long_chunk_probe']={'encoder_seconds':seconds,'decoder_seconds':elapsed,'peak_allocated_gb':torch.cuda.max_memory_allocated()/1e9,'generated_tokens':len(sequences[0])}
 print(json.dumps(report['long_chunk_probe']),flush=True)
(out/'preflight.json').write_text(json.dumps(report,indent=2)+'\n')
print('preflight_passed',flush=True)
