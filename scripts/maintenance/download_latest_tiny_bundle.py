"""Download and verify the stopped Tiny run: latest full recovery plus related artifacts."""
import concurrent.futures,hashlib,json,shutil,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/submission'))
from modal_ipv4_cli import ipv4_session
import modal._utils.http_utils as http_utils
http_utils._http_client_with_tls=ipv4_session
import modal
volume=modal.Volume.from_name('sapc2-training-runs')
remote='experiments/asr_balanced_fast_rl_20261021_v2/tiny'
latest=json.loads(b''.join(volume.read_file(remote+'/latest.json')))
out=ROOT/'artifacts'/f"moonshine_tiny_balanced_20261021_step_{latest['step']:07d}"
out.mkdir(parents=True,exist_ok=True)
(out/'latest.json').write_text(json.dumps(latest,indent=2)+'\n')
checkpoint=remote+'/'+latest['checkpoint']
entries=list(volume.iterdir(remote,recursive=True));selected=[];catalog=[]
for entry in entries:
 path=entry.path.lstrip('/');relative=Path(path).relative_to(remote)
 if int(entry.type)!=1:continue
 catalog.append({'path':str(relative),'bytes':entry.size})
 if path.startswith(checkpoint+'/'):
  selected.append((path,out/'checkpoint'/Path(path).relative_to(checkpoint),entry.size))
 elif relative.parts[0] not in ('initial','recovery','snapshots'):
  selected.append((path,out/'run_artifacts'/relative,entry.size))
(out/'remote_file_catalog.json').write_text(json.dumps(catalog,indent=2)+'\n')
def download(item):
 source,target,size=item;target.parent.mkdir(parents=True,exist_ok=True)
 if not target.exists() or target.stat().st_size!=size:
  partial=target.with_name(target.name+'.partial')
  for attempt in range(3):
   try:
    with partial.open('wb') as stream:
     for chunk in volume.read_file(source):stream.write(chunk)
    if partial.stat().st_size!=size:raise RuntimeError('Incomplete download '+source)
    partial.replace(target);break
   except Exception:
    if attempt==2:raise
    time.sleep(1)
 return str(target.relative_to(out)),size
print(json.dumps({'state':'downloading','step':latest['step'],'checkpoint':checkpoint,'files':len(selected),'bytes':sum(i[2] for i in selected),'local':str(out)}),flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as pool:
 for name,size in pool.map(download,selected):
  if size>10_000_000:print(json.dumps({'downloaded':name,'bytes':size}),flush=True)
def digest(path):
 with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
for name,key in [('model.safetensors','weights_sha256'),('trainer.pt','trainer_sha256')]:
 if digest(out/'checkpoint'/name)!=latest[key]:raise RuntimeError('Remote checkpoint digest mismatch: '+name)
config=json.loads((out/'run_artifacts/config.json').read_text());sources=out/'source';sources.mkdir(exist_ok=True)
for name,expected in config['source_hashes'].items():
 source=ROOT/'scripts/training'/name
 if digest(source)!=expected:raise RuntimeError('Local trainer source differs from recorded checkpoint: '+name)
 shutil.copyfile(source,sources/name)
for relative in ('scripts/training/modal_asr_balanced.py','scripts/training/asr_balanced_images.py','scripts/training/moonshine_tiny_worker.py','scripts/training/moonshine_tiny_utils.py','scripts/training/moonshine_tiny_input.py','scripts/evaluation/quick_dev_eval.py','scripts/evaluation/glm_asr_nano_dev_worker.py','docs/guides/ASR_BALANCED_FAST_RL.md'):
 source=ROOT/relative;target=sources/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
for source in (ROOT/'submissions/track2/moonshine_tiny').rglob('*'):
 if source.is_file() and source.suffix in ('.py','.sh','.md','.txt','.json') and source.stat().st_size<5_000_000:
  target=out/'inference_source'/source.relative_to(ROOT/'submissions/track2/moonshine_tiny');target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
manifest=[{'path':str(p.relative_to(out)),'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ('download_manifest.json','SHA256SUMS')]
(out/'SHA256SUMS').write_text(''.join(f"{item['sha256']}  {item['path']}\n" for item in manifest))
record={'state':'downloaded_and_hash_verified','source_volume':'sapc2-training-runs','remote_run':remote,'remote_checkpoint':checkpoint,'latest':latest,
 'local_directory':str(out),'files':manifest,'training_sources_match_recorded_hashes':True,'datasets':'Audio remains on Modal; training/decode data provenance is in run_artifacts.',
 'inference_source_note':'Reference CPU submission source is included; it has not been exported or runtime-qualified with these new weights.'}
(out/'download_manifest.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({'state':record['state'],'local':str(out),'files':len(manifest),'bytes':sum(i['bytes'] for i in manifest)}),flush=True)
