"""Stage immutable, checksummed training assets into downloadable CPU tar shards."""
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import time

import modal

HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
BASE = Path('/runs/experiments/compact_ctc_20261016_v1')
EXPORT = Path('/runs/local_training_exports/ctc_20261018')
app = modal.App('sapc2-local-training-export')
runs = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)
prepared = modal.Volume.from_name('sapc2-prepared', create_if_missing=False)
source = modal.Volume.from_name('research-release', create_if_missing=False)
image = (modal.Image.debian_slim(python_version='3.12')
         .add_local_file(HERE/'scripts/data/modal_local_training_export.py', '/app/modal_local_training_export.py'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix+'.next')
    pending.write_text(json.dumps(value, indent=2)+'\n'); pending.replace(path)


def training_snapshot(name):
    """Keep coherent optimizer/RNG/data pointers independently of live training."""
    original = BASE/name; target = EXPORT/'snapshot'/'runs'/original.relative_to('/runs')
    marker = target/'local_snapshot.json'
    if marker.exists():
        return target
    pointer_name = 'recovery_latest.json' if name.startswith('indra') else 'latest.json'
    for attempt in range(5):
        pointer = read(original/'training'/pointer_name)
        relative = pointer.get('path') or pointer.get('checkpoint')
        if not relative:
            raise ValueError('Recovery pointer has no file: '+name)
        recovery = original/'training'/relative
        if sha(recovery) != pointer['sha256']:
            raise ValueError('Recovery SHA differs: '+name)
        # Copy metadata and the immutable full recovery; no intermediate generations.
        selected = original/'training'/('selected.pt' if name.startswith('indra') else 'selected.nemo')
        exported = read(original/'training/export.json')
        files = [p for p in original.rglob('*') if p.is_file() and (
            p.relative_to(original).parts[0] in ('data','source_snapshot','allocations') or
            (p.parent==original/'training' and p.suffix=='.json') or
            (p.parent==original/'training' and p.name in ('long_batch_plan.pt','initial.nemo','initial_weights.pt','initial.pt')) or
            (p.parent==original and p.name in ('preflight.json','gpu_benchmark.json')))]
        files += [recovery, selected]
        for path in set(files):
            dest=target/path.relative_to(original);dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,dest)
        # Save exactly the pointer read, even if the live next generation advances.
        write(target/'training'/pointer_name,pointer)
        if sha(target/'training'/relative)!=pointer['sha256']:
            raise ValueError('Copied recovery SHA differs')
        if sha(target/'training'/selected.name)!=exported['selected_sha256']:
            continue
        write(target/'training/export.json',exported)
        best=read(target/'training/best.json')
        if best.get('weights_sha256')!=exported['selected_sha256']:
            continue
        write(marker,{'source':str(original),'recovery_pointer':pointer,
                      'selected_sha256':exported['selected_sha256'],'snapshot_unix':time.time()})
        return target
    raise RuntimeError('Could not capture coherent selected generation for '+name)


def inventory():
    entries = {}
    def add(path, destination=None):
        path=Path(path)
        if not path.is_file():raise FileNotFoundError(str(path))
        destination=destination or str(path).lstrip('/')
        if destination in entries:return
        entries[destination]={'source':str(path),'path':destination,'bytes':path.stat().st_size}
    # Snapshot live recoveries first so local resume does not chase moving pointers.
    for name in ('indra_ctc_1m_fit_v3','pretrained_ctc_2m_v1','pretrained_ctc_5m_v1'):
        snap=training_snapshot(name)
        for path in snap.rglob('*'):
            if path.is_file():add(path,str(path.relative_to(EXPORT/'snapshot')))
    # Completed baselines and all shared labels/features are stable training inputs.
    for name in ('pretrained_medium','indra_ctc_1m','indra_ctc_1m_fit_v2'):
        root=BASE/name
        for path in root.rglob('*'):
            relative=path.relative_to(root)
            if not path.is_file():continue
            if (relative.parts[0] in ('data','features_batched','source_snapshot') or
                    path.name in ('base_ctc.nemo','gpu_benchmark.json','preflight.json','prepare.json') or
                    (relative.parts[0]=='training' and path.name in
                     ('selected.nemo','selected.pt','export.json','config.json','best.json','progress.json','long_batch_plan.pt'))):
                add(path)
    # Exact final training audio plus full official Dev audio, not repeated copies.
    for path in (BASE/'data_s2').rglob('*'):
        if path.is_file():add(path)
    for name in ('train.jsonl','validation.jsonl'):
        with (BASE/'pretrained_medium/data'/name).open() as stream:
            for line in stream:
                if line.strip():add(json.loads(line)['audio_filepath'])
    import csv
    official=Path('/source/SAPC2-train-dev/manifest')
    for path in official.rglob('*'):
        if path.is_file():add(path)
    with (official/'Dev.csv').open() as stream:
        for row in csv.DictReader(stream):add(Path('/prepared')/row['audio_filepath'])
    # Preserve the actual selected Cohere teacher and its processor/tokenizer.
    teacher=Path('/runs/experiments/cohere_lora_20261014_v1/merged/epoch_03')
    for path in teacher.rglob('*'):
        if path.is_file() and '.cache' not in path.parts:add(path)
    if not any(e['path'].startswith(str(teacher).lstrip('/')) and e['path'].endswith('.safetensors') for e in entries.values()):
        raise RuntimeError('Selected Cohere teacher weights are missing')
    return sorted(entries.values(),key=lambda x:(x['path'].startswith('prepared/'),x['path']))


@app.function(image=image,cpu=(2,2),memory=(4096,4096),timeout=28800,retries=0,
              volumes={'/runs':runs,'/prepared':prepared,'/source':source},max_containers=1)
def stage():
    runs.reload();prepared.reload();source.reload();EXPORT.mkdir(parents=True,exist_ok=True)
    plan_path=EXPORT/'plan.json'
    if plan_path.exists():
        plan=read(plan_path)
    else:
        files=inventory();groups=[];group=[];size=0
        for item in files:
            if group and size+item['bytes']>512*1024**2:
                groups.append(group);group=[];size=0
            group.append(item);size+=item['bytes']
        if group:groups.append(group)
        plan={'version':1,'created_unix':time.time(),'files':len(files),
              'unpacked_bytes':sum(x['bytes'] for x in files),'shards':groups,
              'scope':'Final Train + full official Dev audio/manifests, shared features/Cohere labels, selected teacher, baselines, and three full recovery snapshots'}
        write(plan_path,plan);runs.commit()
    state_path=EXPORT/'ready.json';state=read(state_path) if state_path.exists() else {'shards':[],'complete':False}
    known={item['index']:item for item in state['shards']}
    print(json.dumps({'export_inventory':{k:v for k,v in plan.items() if k!='shards'}}),flush=True)
    for index,items in enumerate(plan['shards']):
        if index in known:continue
        target=EXPORT/'shards'/f'{index:05d}.tar';target.parent.mkdir(exist_ok=True)
        pending=target.with_suffix('.tar.next')
        with tarfile.open(pending,'w',format=tarfile.PAX_FORMAT,dereference=True) as archive:
            for item in items:
                path=Path(item['source'])
                if path.stat().st_size!=item['bytes']:raise ValueError('Source size changed: '+str(path))
                archive.add(path,arcname=item['path'],recursive=False)
        pending.replace(target)
        entry={'index':index,'remote':str(target.relative_to('/runs')),
               'sha256':sha(target),'bytes':target.stat().st_size,'files':len(items)}
        state['shards'].append(entry);write(state_path,state);runs.commit()
        print(json.dumps({'export_shard_ready':entry,'total_shards':len(plan['shards'])}),flush=True)
    state['complete']=True;state['plan_sha256']=sha(plan_path);write(state_path,state);runs.commit()
    return {'complete':True,'files':plan['files'],'unpacked_bytes':plan['unpacked_bytes'],'shards':len(state['shards'])}


@app.local_entrypoint()
def main():
    print(json.dumps(stage.remote()),flush=True)
