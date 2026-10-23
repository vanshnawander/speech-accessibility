"""CPU-only integrity, optimizer/RNG and native ASR loading verification."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoProcessor,MoonshineForConditionalGeneration
root=Path(sys.argv[1]).resolve();checkpoint=root/'checkpoint'
manifest=json.loads((root/'download_manifest.json').read_text());latest=manifest['latest']
for record in manifest['files']:
 path=root/record['path']
 if path.stat().st_size!=record['bytes']:raise RuntimeError('Size mismatch '+record['path'])
 with path.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
 if actual!=record['sha256']:raise RuntimeError('Hash mismatch '+record['path'])
state=torch.load(checkpoint/'trainer.pt',map_location='cpu',weights_only=False)
required={'optimizer','parameter_names','python_rng','numpy_rng','torch_rng','cuda_rng','jobs','pending'}
if not required<=set(state):raise RuntimeError('Incomplete resume state')
if not state['optimizer']['state'] or not state['cuda_rng']:raise RuntimeError('Missing optimizer or device RNG state')
torch.set_num_threads(4)
model,info=MoonshineForConditionalGeneration.from_pretrained(checkpoint,local_files_only=True,dtype=torch.float32,output_loading_info=True)
if info['missing_keys'] or info['unexpected_keys'] or info['mismatched_keys']:raise RuntimeError('Native weights did not load exactly: '+str(info))
parameters=sum(p.numel() for p in model.parameters())
if parameters!=27092736:raise RuntimeError('Wrong Tiny architecture')
if state['parameter_names']!=[n for n,_ in model.named_parameters()]:raise RuntimeError('Optimizer parameter ordering differs from native loader')
processor=AutoProcessor.from_pretrained(checkpoint,local_files_only=True)
inputs=processor([np.zeros(16000,dtype=np.float32)],sampling_rate=16000,padding=True,return_attention_mask=True,return_tensors='pt')
model.eval();started=time.monotonic()
with torch.inference_mode():tokens=model.generate(**inputs,max_new_tokens=8,do_sample=False,num_beams=1)
text=processor.batch_decode(tokens,skip_special_tokens=True)
result={'state':'verified','step':latest['step'],'phase':latest['phase'],'epoch_one_based':latest['epoch']+1,'cursor':latest['cursor'],
 'files_hash_checked':len(manifest['files']),'parameters':parameters,'native_load_missing_keys':list(info['missing_keys']),'native_load_unexpected_keys':list(info['unexpected_keys']),
 'optimizer_parameter_order_matches':True,'optimizer_states':len(state['optimizer']['state']),'optimizer_and_rng_present':True,
 'cpu_generation_smoke':{'audio_seconds':1,'max_new_tokens':8,'four_threads':True,'seconds':time.monotonic()-started,'decoded_text':text,
 'purpose':'Serialization and CPU inference check on synthetic silence; no accuracy or Track 2 runtime claim.'}}
(root/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
(root/'README.md').write_text(f'''# Moonshine Tiny: latest committed balanced checkpoint

Downloaded and hash-verified from Modal. **Step {latest['step']:,}, balanced epoch {latest['epoch']+1}, cursor {latest['cursor']:,}.**
Tiny training is stopped. This is the latest committed recovery; it is not a claim that this checkpoint has the best Dev score.

- `checkpoint/`: complete native Hugging Face model, tokenizer, processor and generation configuration; `trainer.pt` contains SOAP moments/covariances, parameter order, training RNG and queued job metadata.
- `run_artifacts/`: run configuration, bootstrap provenance, balanced sampling, validation, event logs, official evaluation artifacts and available results.
- `source/`: core training source matches the checkpoint's recorded SHA-256 hashes; supporting training/evaluation recipes are included.
- `inference_source/`: existing CPU submission source for reference. New weights have not been exported to ONNX or qualified against the 15,000-second Track 2 limit.
- `download_manifest.json`, `SHA256SUMS`, `verification.json`: source paths, file inventory, checksums and CPU loading results.

All {len(manifest['files'])} downloaded/source files were checked. Native CPU loading recovered all {parameters:,} parameters with no missing or unexpected keys, and optimizer parameter ordering matches. A four-thread synthetic-audio generation check passed. Source audio remains on Modal.

The latest model's exact Dev WER/CER is not asserted. Evaluations in `run_artifacts/` identify their own checkpoint steps; do not relabel an earlier evaluation as step {latest['step']}.
''')
print(json.dumps(result,indent=2))
