"""Package and download best saved full-refinement Track 1 weights using CPU only."""
from pathlib import Path
import json
import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
app = modal.App('sapc2-parakeet-refinement-submission')
runs = modal.Volume.from_name('sapc2-training-runs',create_if_missing=False)
image = (modal.Image.debian_slim(python_version='3.12')
         .add_local_file(ROOT/'submissions/track1/ultra_full_refinement/model.py','/app/submission/model.py')
         .add_local_file(ROOT/'submissions/track1/ultra_full_refinement/setup.sh','/app/submission/setup.sh'))


@app.function(image=image,cpu=4,memory=4096,timeout=3600,volumes={'/runs':runs})
def package(tag='20261012', metric='wer'):
    """Freeze an evaluated checkpoint and verify all archive members without GPU allocation."""
    import hashlib
    import os
    import struct
    import zipfile
    if not tag or any(c not in '0123456789abcdefghijklmnopqrstuvwxyz_-' for c in tag):
        raise ValueError('Invalid snapshot tag')
    if metric not in ('wer', 'cer'):
        raise ValueError('Metric must be wer or cer')
    runs.reload()
    export = Path('/runs/exports')/('parakeet_refinement_'+tag)
    if (export/'report.json').is_file():
        existing = json.loads((export/'report.json').read_text())
        if existing.get('selection_metric', 'wer') != metric:
            raise RuntimeError('Snapshot tag belongs to a different selection metric')
        return existing
    training = Path('/runs/experiments/parakeet_ultra_refinement_v1/training/full_fit_fp32_v3/soap')
    available = []
    for path in training.glob('eval_*.json'):
        record = json.loads(path.read_text())
        checkpoint = training/f'dev_step_{record["step"]:06d}'
        if record['dev']['records'] == 500 and (checkpoint/'model.safetensors').is_file():
            available.append((record,checkpoint))
    if not available:
        raise RuntimeError('No evaluated saved refinement checkpoint')
    secondary = 'cer' if metric == 'wer' else 'wer'
    record, checkpoint = min(available,key=lambda pair:(pair[0]['dev'][metric],pair[0]['dev'][secondary]))
    files = {p.name:p for p in checkpoint.glob('*.json')}
    files['model.safetensors'] = checkpoint/'model.safetensors'
    if not {'config.json','generation_config.json','model.safetensors','tokenizer.json'} <= set(files):
        raise RuntimeError('Incomplete saved model')
    # Inspect tensor metadata without allocating or deserializing the model.
    with files['model.safetensors'].open('rb') as stream:
        size_bytes = stream.read(8)
        if len(size_bytes) != 8:
            raise RuntimeError('Truncated safetensors header')
        header_size = struct.unpack('<Q', size_bytes)[0]
        if not 0 < header_size <= 16*1024*1024:
            raise RuntimeError('Invalid safetensors header size')
        header = json.loads(stream.read(header_size))
    tensors = {name:value for name,value in header.items() if name != '__metadata__'}
    if not tensors or not any(name.startswith('encoder.') for name in tensors):
        raise RuntimeError('Full encoder weights are missing')
    data_size = files['model.safetensors'].stat().st_size-8-header_size
    for name, tensor in tensors.items():
        begin, end = tensor['data_offsets']
        if not 0 <= begin <= end <= data_size:
            raise RuntimeError('Invalid tensor data extent: '+name)
        if tensor['dtype'].startswith(('F', 'BF')) and tensor['dtype'] != 'F32':
            raise RuntimeError('Expected evaluated FP32 master weights: '+name)
    def digest(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream,'sha256').hexdigest()
    members = {'model.py':digest(Path('/app/submission/model.py')),
               'setup.sh':digest(Path('/app/submission/setup.sh')),
               **{'base_model/'+name:digest(path) for name,path in files.items()}}
    export.mkdir(parents=True,exist_ok=True)
    archive = export/f'parakeet_full_refinement_step{record["step"]:06d}_submission.zip'
    pending = archive.with_suffix('.pending.zip')
    with zipfile.ZipFile(pending,'w',compression=zipfile.ZIP_STORED,strict_timestamps=False) as bundle:
        bundle.write('/app/submission/model.py','model.py')
        bundle.write('/app/submission/setup.sh','setup.sh')
        for name,path in files.items():
            bundle.write(path,'base_model/'+name)
    with zipfile.ZipFile(pending) as bundle:
        if set(bundle.namelist()) != set(members) or bundle.testzip() is not None:
            raise RuntimeError('Refinement archive layout/CRC failure')
        for name,expected in members.items():
            with bundle.open(name) as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest() != expected:
                    raise RuntimeError('Refinement ZIP member mismatch: '+name)
    os.replace(pending, archive)
    result = {'step':record['step'],'source':str(checkpoint),'dev500':record['dev'],
              'inference_precision':'FP32 master weights with BF16 autocast, matching training Dev evaluation',
              'archive':str(archive),'archive_sha256':digest(archive),'bytes':archive.stat().st_size,
              'member_sha256':members,'packaging_device':'cpu',
              'tensor_header_verified':True,'tensor_count':len(tensors),
              'selection':f'minimum {metric.upper()}, then {secondary.upper()} among saved Dev500 checkpoints',
              'selection_metric':metric,
              'full_dev_evaluated':False}
    (export/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    runs.commit()
    return result


@app.local_entrypoint()
def main(tag: str = '20261012', metric: str = 'wer'):
    """Save provenance and download a complete tested current-checkpoint submission."""
    import sys
    import zipfile
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from download_verified_file import download
    result = package.remote(tag, metric)
    directory = ROOT/'artifacts/parakeet_refinement/submissions'/tag
    directory.mkdir(parents=True,exist_ok=True)
    (directory/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    target = directory/Path(result['archive']).name
    download('sapc2-training-runs',result['archive'].removeprefix('/runs/'),target,
             result['archive_sha256'],result['bytes'])
    with zipfile.ZipFile(target) as bundle:
        if bundle.testzip() is not None or set(bundle.namelist()) != set(result['member_sha256']):
            raise RuntimeError('Local refinement archive verification failed')
    print(json.dumps({'event':'current_parakeet_submission_ready','path':str(target),'step':result['step']}))
