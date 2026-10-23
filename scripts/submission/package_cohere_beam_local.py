"""Build standalone epoch-3/5 Track 1 wrappers from the completed local Dev1000 sweep.

This is an explicitly subset-scored research package. It does not weaken the
separate full-Dev gate in package_cohere_local.py or claim Docker qualification.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import zipfile

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/cohere_decoding_local_20261020'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,value):
    pending=path.with_suffix(path.suffix+'.next');pending.write_text(json.dumps(value,indent=2)+'\n');pending.replace(path)


def package_paths(epoch,condition='selected'):
    suffix='' if condition=='selected' else '_'+condition
    target=OUT/f'packages/epoch_{epoch:02d}{suffix}'
    archive=target.parent/f'cohere_epoch{epoch:02d}_{condition}_track1.zip'
    return target,archive


def package(epoch,condition='selected'):
    result=json.loads((OUT/f'epoch_{epoch:02d}/comparison.json').read_text())
    if condition=='selected':
        selected=result['selected'];selection_reason='Minimum WER on fixed Dev1000'
    else:
        matches=[r for r in result['conditions'] if r['name']==condition]
        if len(matches)!=1:raise ValueError(f'Expected one evaluated condition: {condition}')
        selected=matches[0];selection_reason='Explicit requested decoding condition; original WER selection retained in comparison'
        result['original_wer_selected']=result['selected'];result['selected']=selected
    assert selected['records']==1000 and selected['metrics']['n_utts']==1000
    source=OUT/f'models/epoch_{epoch:02d}';export=json.loads((source/'export.json').read_text())
    expected=export['weights_sha256'];assert sha(source/'model.safetensors')==expected
    target,archive=package_paths(epoch,condition);target.mkdir(parents=True,exist_ok=True)
    model=target/'base_model';model.mkdir(exist_ok=True)
    for p in source.iterdir():
        if p.is_file() and p.name!='export.json':
            destination=model/p.name
            if not destination.exists():os.link(p,destination)
            elif sha(destination)!=sha(p):raise ValueError('Existing package model differs')
    templates=ROOT/'submissions/track1/cohere_beam'
    for name in ('model.py','setup.sh','cohere_decoding.py','decoding_runtime.py'):
        path=templates/name
        if name.endswith('.py'):compile(path.read_text(),str(path),'exec')
        shutil.copy2(path,target/name)
    (target/'setup.sh').chmod(0o755)
    settings={'do_sample':False,'num_beams':selected['num_beams'],'length_penalty':selected['length_penalty'],
              'max_new_tokens':512,'retry_max_new_tokens':1000,'epoch':epoch,'selection_scope':'Fixed official-scored Dev1000',
              'condition':selected['name'],'selection_reason':selection_reason}
    write(target/'decoding_config.json',settings)
    write(target/'evaluation.json',result)
    write(target/'provenance.json',{'epoch':epoch,'weights_sha256':expected,'export':export,
        'selected':selected,'selection_reason':selection_reason,
        'sample_sha256':json.loads((OUT/'sample_report.json').read_text())['sample_sha256'],
        'evaluation_scope':'Local RTX 4050, fixed Dev1000, official normalized clipped dual-reference SCTK; selected on this same Dev subset',
        'full_dev_re_evaluated':False,'official_docker_requalified':False,'training_performed':False,
        'inference_precision':'BF16, no quantization','record_batch_size':1,'native_chunk_batch_size':1})
    (target/'README.md').write_text(f'''# Cohere Transcribe: epoch {epoch}, selected local decoding\n\nThis standalone BF16 checkpoint implements Track 1 `Model.predict(wav_path)`.\nRun `bash setup.sh` in a CUDA/BF16 environment, then load `Model` from `model.py`.\nAll model assets are included; no Hugging Face login or model download is needed at inference.\n\nSelected decoding: {selected['num_beams']} beam(s), length penalty {selected['length_penalty']}, deterministic (no sampling).\nLocal Dev1000: **WER {100*selected['metrics']['wer']:.4f}% / CER {100*selected['metrics']['cer']:.4f}%**.\nThese are subset scores selected on the same 1,000 development recordings, not full-Dev or Test results.\nSee evaluation.json for every greedy/beam/length-penalty condition and measured runtime.\nThe runtime is offline whole-recording GPU ASR.\n\nCheckpoint SHA256: `{expected}`.\nThe epoch and adapter/base provenance are in provenance.json. No training or Dev audio, references, or individual predictions are distributed in this package.\n''')
    members={str(p.relative_to(target)):p for p in target.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    hashes={n:sha(p) for n,p in members.items()}
    receipt=archive.with_suffix('.report.json')
    if archive.exists() and receipt.exists():
        previous=json.loads(receipt.read_text())
        if previous['member_sha256']==hashes and sha(archive)==previous['archive_sha256']:return previous
        raise ValueError('Existing archive has a different identity; preserve it before repackaging')
    reserve=archive.stat().st_size+8*1024**3 if archive.exists() else 13*1024**3
    if shutil.disk_usage(target).free<reserve:
        raise RuntimeError('Insufficient free-space reserve to build a 4GB standalone ZIP')
    pending=archive.with_suffix('.zip.next')
    with zipfile.ZipFile(pending,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for name,path in sorted(members.items()):z.write(path,name)
    with zipfile.ZipFile(pending) as z:
        assert set(z.namelist())==set(hashes)
        assert z.testzip() is None
        assert (z.getinfo('setup.sh').external_attr>>16)&0o111
        for name,expected_member in hashes.items():
            with z.open(name) as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==expected_member
    pending.replace(archive)
    report={'state':'archive_verified','epoch':epoch,'archive':str(archive),'archive_sha256':sha(archive),
            'bytes':archive.stat().st_size,'weights_sha256':expected,'member_sha256':hashes,'selected':selected,
            'local_wrapper_validation_pending':True}
    write(receipt,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('member_sha256','selected')}),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs',nargs='+',type=int,choices=[3,5],default=[3,5])
    parser.add_argument('--condition',choices=['selected','greedy','beam2_lp0.8','beam2_lp1','beam2_lp1.2','beam4_lp0.8','beam4_lp1','beam4_lp1.2'],default='selected',
        help='Package an evaluated condition explicitly without changing the original comparison or packages')
    args=parser.parse_args()
    for e in args.epochs:package(e,args.condition)
