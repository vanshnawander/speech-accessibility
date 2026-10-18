#!/usr/bin/env python3
"""Verify downloaded Cohere ZIPs, extract both models, and publish upload names.

Run after watch_cohere_lora_completion.py completes. This command is offline;
the downloaded reports must include actual extracted-ZIP L40S inference checks.
"""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import zipfile

from package_cohere_local import digest, validate_model

ROOT=Path(__file__).resolve().parents[2]


def safe_member(name,info):
    path=PurePosixPath(name)
    if (not name or path.is_absolute() or '..' in path.parts or '\\' in name
            or str(path)!=name or stat.S_ISLNK(info.external_attr>>16)):
        raise RuntimeError('Unsafe archive member: '+name)


def finalize():
    source=ROOT/'artifacts/cohere_lora'
    comparison=json.loads((source/'comparison.json').read_text())
    if set(comparison['epochs'])!=set(map(str,range(1,6))):
        raise RuntimeError('All five epoch results are required')
    candidates={'0':comparison['baseline'],**comparison['epochs']}
    if any(r['records']!=47929 or r['n_utts']!=47929 for r in candidates.values()):
        raise RuntimeError('Selection must use the complete official Dev set')
    ready=ROOT/'artifacts/submission_ready/track1'; ready.mkdir(parents=True,exist_ok=True)
    models=ROOT/'trained_models/cohere_transcribe/cohere_lora_20261014_v1'
    models.mkdir(parents=True,exist_ok=True)
    identical_files={}; evidence=[]
    for metric in ('wer','cer'):
        selection='best_'+metric
        epoch=int(comparison[selection+'_epoch'])
        if epoch!=int(min(candidates,key=lambda key:candidates[key][metric])):
            raise RuntimeError('Checkpoint selection differs from full-Dev ranking')
        directory=source/'submissions'/selection
        report_path=directory/'report.json'
        report=json.loads(report_path.read_text())
        scores=report['official_dev']
        checks=report.get('actual_extracted_zip_checks',[])
        if (report['state']!='verified' or scores['records']!=47929 or scores['n_utts']!=47929
                or 'L40' not in report.get('gpu','') or len(checks)<3
                or not all(c.get('native_single_chunk_parity') for c in checks)
                or not any(c['duration']>35 for c in checks)):
            raise RuntimeError('Require full Dev scores and short/long extracted-ZIP GPU checks')
        archive=directory/Path(report['archive']).name
        if archive.stat().st_size!=report['bytes'] or digest(archive)!=report['archive_sha256']:
            raise RuntimeError('Downloaded ZIP identity differs')
        target=models/selection
        pending=target.with_name(target.name+'.extracting')
        if pending.exists(): raise RuntimeError('Inspect previous incomplete extraction: '+str(pending))
        if not target.exists(): pending.mkdir()
        extraction=target if target.exists() else pending
        with zipfile.ZipFile(archive) as bundle:
            expected=report['member_sha256']
            if (len(bundle.namelist())!=len(expected) or set(bundle.namelist())!=set(expected)
                    or bundle.testzip() is not None):
                raise RuntimeError('Archive layout or CRC differs')
            if (bundle.getinfo('setup.sh').external_attr>>16)&0o111!=0o111:
                raise RuntimeError('Archive setup.sh is not executable')
            for name,checksum in expected.items():
                safe_member(name,bundle.getinfo(name))
                destination=extraction/name
                with bundle.open(name) as stream:
                    if hashlib.file_digest(stream,'sha256').hexdigest()!=checksum:
                        raise RuntimeError('Archive member hash differs: '+name)
                if destination.exists():
                    if destination.is_symlink() or digest(destination)!=checksum:
                        raise RuntimeError('Existing extracted member differs: '+name)
                else:
                    if extraction==target: raise RuntimeError('Existing checkpoint is incomplete')
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    previous=identical_files.get(checksum)
                    if previous is not None:
                        try: os.link(previous,destination)
                        except OSError: shutil.copyfile(previous,destination)
                    else:
                        with bundle.open(name) as reader,destination.open('xb') as writer:
                            shutil.copyfileobj(reader,writer,8*1024*1024)
                if digest(destination)!=checksum:
                    raise RuntimeError('Extracted file hash differs: '+name)
            provenance=json.loads((extraction/'provenance.json').read_text())
            if provenance['selection']!=selection or provenance['epoch']!=epoch:
                raise RuntimeError('ZIP provenance differs from selected epoch')
            _,validated_scores,weight_hash=validate_model(extraction/'base_model',report_path)
            if (weight_hash!=provenance['weights_sha256']
                    or validated_scores!=provenance['official_dev']
                    or scores!=comparison['merged_metrics'][str(epoch)]):
                raise RuntimeError('Merged weights, provenance, and full-Dev results differ')
            (extraction/'setup.sh').chmod(0o755)
            subprocess.run(['bash','-n',str(extraction/'setup.sh')],check=True)
            for name in ('model.py','cohere_decoding.py'):
                compile((extraction/name).read_text(),str(extraction/name),'exec')
        if extraction==pending: pending.rename(target)
        for name,checksum in report['member_sha256'].items():
            identical_files[checksum]=target/name
        upload=ready/f'cohere_best_{metric}_submission.zip'
        if upload.exists():
            if digest(upload)!=report['archive_sha256']:
                raise RuntimeError('Existing upload name points at different weights: '+str(upload))
        else: os.link(archive,upload)
        if digest(upload)!=report['archive_sha256']:
            raise RuntimeError('Published ZIP differs from runtime-tested ZIP')
        evidence.append({**report,'selection':selection,'epoch':epoch,
            'step':int(candidates[str(epoch)]['config']['snapshot'].split('step_')[-1].split('/')[0]),
            'local_archive':str(archive),'upload_archive':str(upload),
            'local_model':str(target/'base_model'),'weights_sha256':weight_hash,
            'local_archive_size_sha256_verified':True,'local_crc_verified':True,
            'local_all_member_hashes_verified':True,'local_extracted_files_verified':True,
            'executable_setup_and_python_syntax_verified':True,
            'full_dev_metrics_bound_to_actual_merged_weights':True,
            'published_zip_identical_to_modal_runtime_tested_zip':True})
        print(json.dumps({'state':'verified','selection':selection,'epoch':epoch,
                          'archive':str(upload),'wer':scores['wer'],'cer':scores['cer']}),flush=True)
    (ready/'cohere_verification.json').write_text(json.dumps(evidence,indent=2)+'\n')
    rows=['# Cohere Track 1 submissions','','Both packages passed SHA-256, CRC, member and extracted-model checks.',
          'The identical downloaded ZIPs passed actual extracted-Model L40S inference under setup.sh dependencies.',
          'Every metric below uses all 47,929 official Dev recordings and the actual merged BF16 weights.','',
          '| Selection | Epoch | WER (%) | CER (%) | Upload ZIP |',
          '| --- | ---: | ---: | ---: | --- |']
    for row in evidence:
        score=row['official_dev']; archive=Path(row['upload_archive'])
        rows.append(f"| {row['selection']} | {row['epoch']} | {100*score['wer']:.4f} | {100*score['cer']:.4f} | [{archive.name}]({archive.name}) |")
    if evidence[0]['weights_sha256']==evidence[1]['weights_sha256']:
        rows+=['','Best WER and best CER select the same checkpoint. The two ZIPs contain identical',
               'model weights and inference code; their selection provenance differs.']
    rows+=['','Complete verification evidence: [cohere_verification.json](cohere_verification.json).','']
    (ready/'COHERE_README.md').write_text('\n'.join(rows))
    return evidence


if __name__=='__main__':
    finalize()
