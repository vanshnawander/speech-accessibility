"""Fetch only a fixed official Dev1000 and the epoch-five adapter for local decoding."""
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import wave

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/cohere_decoding_local_20261020'
sys.path.insert(0, str(ROOT/'scripts/submission'))
from modal_ipv4_cli import ipv4_session
import modal
import modal._utils.http_utils as http_utils
http_utils._http_client_with_tls = ipv4_session
multiprocessing.cpu_count = lambda: 4


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.next')
    pending.write_text(json.dumps(value, indent=2) + '\n'); pending.replace(path)


def main():
    from huggingface_hub import HfApi, hf_hub_download
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT/'hf_inputs.json').exists():
        repo_id='vanshnawander/cohere-transcribe-sapc2-lora-20261014'
        revision='74b3aa4cdaeb10d2c1b615e78dc8b874a57d3a18'
        info=HfApi().model_info(repo_id,revision=revision,files_metadata=True)
        files=[{'path':f.rfilename,'size':f.size,'sha256':f.lfs.sha256 if f.lfs else None}
               for f in info.siblings if f.rfilename.startswith(('base_model/','snapshots/step_018411/adapter/'))]
        write(OUT/'hf_inputs.json',{'repo_id':repo_id,'revision':revision,'files':files})
    source = ROOT/'local_parakeet_dev/Dev_official_source.csv'
    expected = 'c61a993372b6195099c56fab7d9c5ffc4f72dd23caeb266740b51eb081fa4b96'
    if sha(source) != expected:
        raise ValueError('Official manifest identity differs')
    rows = list(csv.DictReader(source.open()))
    assert len(rows) == 47929 and len({r['speaker'] for r in rows}) == 124
    selected = sorted(rows, key=lambda r: hashlib.sha256(('cohere-beam-local-dev1000-v1:' + r['id']).encode()).digest())[:1000]
    selected.sort(key=lambda r: (float(r['duration']), r['id']))
    manifest = OUT/'sample.csv'
    local = []
    for row in selected:
        remote = Path(row['audio_filepath'])
        if remote.parts[:2] != ('processed', 'Dev') or '..' in remote.parts:
            raise ValueError('Invalid remote Dev audio path')
        local.append({**row, 'remote_audio_filepath': str(remote),
                      'audio_filepath': str(OUT/'inputs/audio'/remote)})
    if manifest.exists() and list(csv.DictReader(manifest.open())) != local:
        raise ValueError('Fixed sample changed')
    with manifest.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(local[0])); w.writeheader(); w.writerows(local)
    write(OUT/'sample_report.json', {'records':len(local), 'speakers':len({r['speaker'] for r in local}),
        'audio_hours':sum(float(r['duration']) for r in local)/3600,
        'duration_min':min(float(r['duration']) for r in local), 'duration_max':max(float(r['duration']) for r in local),
        'source_manifest_sha256':expected,'sample_sha256':sha(manifest),
        'selection':'Smallest salted SHA256 of official Dev recording IDs, seed cohere-beam-local-dev1000-v1; no text/error/duration filtering; same IDs for all six conditions',
        'scope':'Development subset comparison; not full Dev, not test, not disjoint from prior full-Dev model selection'})
    volume = modal.Volume.from_name('sapc2-prepared', create_if_missing=False)
    volume.hydrate()
    completed_path = OUT/'inputs/audio_checksums.json'
    completed = json.loads(completed_path.read_text()) if completed_path.exists() else {}
    def fetch(row):
        target = Path(row['audio_filepath']); target.parent.mkdir(parents=True, exist_ok=True)
        uid = row['id']
        if target.is_file() and uid in completed and sha(target) == completed[uid]['sha256']:
            return uid, completed[uid]
        for attempt in range(4):
            try:
                pending = target.with_suffix('.wav.part')
                with pending.open('wb') as f:
                    for block in volume.read_file(row['remote_audio_filepath']):
                        f.write(block)
                    f.flush(); os.fsync(f.fileno())
                with wave.open(str(pending), 'rb') as f:
                    if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000,1,2):
                        raise ValueError('Expected 16k mono PCM16')
                    duration = f.getnframes()/16000
                    if abs(duration-float(row['duration'])) > .02:
                        raise ValueError('Audio duration differs from official Dev')
                    if len(f.readframes(f.getnframes())) != f.getnframes()*2:
                        raise ValueError('Truncated audio')
                pending.replace(target)
                return uid, {'sha256':sha(target),'bytes':target.stat().st_size,'duration':duration,'remote':row['remote_audio_filepath']}
            except Exception:
                if attempt == 3: raise
                time.sleep(2*(attempt+1))
    started = time.time()
    def download_adapter():
        meta = json.loads((OUT/'hf_inputs.json').read_text())
        destination = OUT/'inputs/epoch5_adapter'
        for name in ('adapter_config.json','adapter_model.safetensors'):
            remote = 'snapshots/step_018411/adapter/'+name
            path = Path(hf_hub_download(repo_id=meta['repo_id'], revision=meta['revision'], filename=remote,
                local_dir=str(destination), token=True))
            expected_file = next(r for r in meta['files'] if r['path']==remote)
            if path.stat().st_size != expected_file['size'] or (expected_file['sha256'] and sha(path)!=expected_file['sha256']):
                raise ValueError('Epoch-five adapter hash/size differs')
        config_path = destination/'snapshots/step_018411/adapter/adapter_config.json'
        write(OUT/'inputs/epoch5_adapter_identity.json', {'repo_id':meta['repo_id'],'revision':meta['revision'],
            'directory':str(config_path.parent),'adapter_sha256':sha(config_path.parent/'adapter_model.safetensors'),
            'epoch':5,'step':18411})
        print(json.dumps({'event':'epoch5_adapter_verified'}),flush=True)
    with ThreadPoolExecutor(1) as hf_pool, ThreadPoolExecutor(8) as pool:
        adapter = hf_pool.submit(download_adapter)
        futures = [pool.submit(fetch,row) for row in local]
        for i,future in enumerate(as_completed(futures),1):
            uid,info = future.result(); completed[uid]=info
            if i%25==0 or i==len(local):
                write(completed_path,completed)
                status={'state':'downloading','completed':len(completed),'total':len(local),'bytes':sum(r['bytes'] for r in completed.values()),'seconds':time.time()-started}
                write(OUT/'inputs/progress.json',status); print(json.dumps(status),flush=True)
        adapter.result()
    assert len(completed)==1000
    write(OUT/'inputs/ready.json', {'state':'verified','records':1000,'audio_checksums_sha256':sha(completed_path),'sample_sha256':sha(manifest),'seconds':time.time()-started})
    print(json.dumps({'state':'inputs_verified','records':1000}),flush=True)


if __name__ == '__main__': main()
