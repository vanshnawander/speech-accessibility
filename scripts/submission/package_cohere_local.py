#!/usr/bin/env python3
"""Build a verified Cohere Track 1 ZIP from an already-local, scored merged model.

This command has no download or network operations. Supply the merged checkpoint
and its official full-Dev result only after explicitly downloading them.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import zipfile

ROOT=Path(__file__).resolve().parents[2]
REQUIRED={'config.json','generation_config.json','model.safetensors',
          'tokenizer.json','tokenizer_config.json'}
PROCESSOR_FILES={'processor_config.json','preprocessor_config.json'}


def digest(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()


def validate_model(model_dir,metrics_path):
    model_dir=Path(model_dir).resolve()
    if not model_dir.is_dir(): raise FileNotFoundError('Merged checkpoint directory is not present locally')
    files={p.name:p for p in model_dir.iterdir() if p.is_file() and p.suffix in ('.json','.model','.safetensors')
           and p.name not in ('export.json','backup_manifest.json','checkpoint_catalog.json')}
    missing=REQUIRED-set(files)
    if missing: raise RuntimeError('Incomplete merged model assets: '+', '.join(sorted(missing)))
    # Transformers 5 saves the feature extractor inside processor_config.json;
    # older exports use a separate preprocessor_config.json.
    if not PROCESSOR_FILES.intersection(files):
        raise RuntimeError('Missing processor configuration')
    config=json.loads(files['config.json'].read_text())
    if config.get('model_type')!='cohere_asr': raise RuntimeError('Expected a Cohere ASR checkpoint')
    metrics=json.loads(Path(metrics_path).read_text())
    metrics=metrics.get('official_dev',metrics)
    checksum=digest(files['model.safetensors'])
    if metrics.get('records')!=47929 or metrics.get('n_utts')!=47929:
        raise RuntimeError('Every official Dev prediction must be scored before submission packaging')
    if metrics.get('config',{}).get('merged_weights_sha256')!=checksum:
        raise RuntimeError('Metrics must belong to these actual merged weights; adapter-only scores are insufficient')
    with files['model.safetensors'].open('rb') as stream:
        prefix=stream.read(8)
        if len(prefix)!=8: raise RuntimeError('Truncated checkpoint')
        length=struct.unpack('<Q',prefix)[0]
        if not 0<length<=16*1024*1024: raise RuntimeError('Invalid tensor header')
        header=json.loads(stream.read(length))
    tensors={name:record for name,record in header.items() if name!='__metadata__'}
    if any('lora_' in name for name in tensors): raise RuntimeError('Model must be fully merged')
    floating=sum(math.prod(value['shape']) for value in tensors.values() if value['dtype'].startswith(('F','BF')))
    bf16=sum(math.prod(value['shape']) for value in tensors.values() if value['dtype']=='BF16')
    # Transformers can save original Cohere key names or converted names and
    # omit tied projection aliases. Validate precision without assuming a key spelling.
    if not tensors or not floating or bf16/floating<.95:
        raise RuntimeError('Expected the evaluated standalone BF16 Cohere model')
    data_size=files['model.safetensors'].stat().st_size-8-length
    for name,tensor in tensors.items():
        begin,end=tensor['data_offsets']
        if not 0<=begin<=end<=data_size: raise RuntimeError('Invalid tensor extent: '+name)
    return files,metrics,checksum


def package(model_dir,metrics_path,output):
    files,metrics,checksum=validate_model(model_dir,metrics_path)
    output=Path(output).resolve(); output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists(): raise FileExistsError('Choose a new output path to preserve the existing submission')
    templates=ROOT/'submissions/track1/cohere_lora'
    if not templates.is_dir(): templates=Path(__file__).resolve().parent/'templates'
    members={name:templates/name for name in ('model.py','setup.sh','cohere_decoding.py')}
    for name,path in members.items():
        if not path.is_file(): raise FileNotFoundError(path)
        if name.endswith('.py'): compile(path.read_text(),str(path),'exec')
    members.update({'base_model/'+name:path for name,path in files.items()})
    provenance={'model':'CohereLabs/cohere-transcribe-03-2026','weights_sha256':checksum,
                'official_dev':metrics,'precision':'BF16 merged weights + BF16 autocast',
                'packaging':'Offline local CPU; no download operations',
                'gpu_runtime_validation':'Use the retained Modal extracted-wrapper verification or run predict after downloading'}
    encoded=(json.dumps(provenance,indent=2)+'\n').encode()
    hashes={name:digest(path) for name,path in members.items()}
    hashes['provenance.json']=hashlib.sha256(encoded).hexdigest()
    pending=output.with_name(output.name+'.next')
    with zipfile.ZipFile(pending,'w',zipfile.ZIP_STORED,allowZip64=True,strict_timestamps=False) as archive:
        for name,path in members.items():
            if name=='setup.sh':
                entry=zipfile.ZipInfo(name); entry.create_system=3; entry.external_attr=0o100755<<16
                archive.writestr(entry,path.read_bytes())
            else: archive.write(path,name)
        archive.writestr('provenance.json',encoded)
    with zipfile.ZipFile(pending) as archive:
        if len(archive.namelist())!=len(hashes) or set(archive.namelist())!=set(hashes) or archive.testzip():
            raise RuntimeError('ZIP layout or CRC failure')
        if (archive.getinfo('setup.sh').external_attr>>16)&0o111!=0o111:
            raise RuntimeError('setup.sh must be executable')
        for name,expected in hashes.items():
            with archive.open(name) as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=expected:
                    raise RuntimeError('ZIP member hash differs: '+name)
    pending.replace(output)
    report={'state':'verified','archive':str(output),'archive_sha256':digest(output),'bytes':output.stat().st_size,
            'member_sha256':hashes,'official_dev':metrics,'weights_sha256':checksum,
            'local_download_performed':False,'local_gpu_inference_performed':False}
    output.with_suffix('.report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--metrics',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(package(args.model_dir,args.metrics,args.output),indent=2))
