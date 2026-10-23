"""Test each packaged wrapper against its selected recorded local predictions."""
import argparse
import csv
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/cohere_decoding_local_20261020'


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main(epochs=(3,5),condition='selected'):
    import torch
    rows=list(csv.DictReader((OUT/'sample.csv').open()));byid={r['id']:r for r in rows}
    completed=[]
    for epoch in epochs:
        suffix='' if condition=='selected' else '_'+condition
        package=OUT/f'packages/epoch_{epoch:02d}{suffix}'
        archive=OUT/f'packages/cohere_epoch{epoch:02d}_{condition}_track1.zip'
        receipt_path=archive.with_suffix('.report.json');receipt=json.loads(receipt_path.read_text())
        assert sha(archive)==receipt['archive_sha256']
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            # Check every ZIP member and the exact files used for runtime tests.
            for name,expected in receipt['member_sha256'].items():
                with z.open(name) as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==expected
                assert sha(package/name)==expected
        settings=json.loads((package/'decoding_config.json').read_text());name=receipt['selected']['name']
        assert settings['do_sample'] is False
        assert settings['num_beams']==receipt['selected']['num_beams']
        assert settings['length_penalty']==receipt['selected']['length_penalty']
        if condition!='selected':assert name==condition==settings['condition']
        journal={r['id']:r for r in [json.loads(line) for line in (OUT/f'epoch_{epoch:02d}/predictions.jsonl').read_text().splitlines()]}
        chosen=[rows[0],rows[len(rows)//2],rows[-1]]
        changed=[r for r in rows if journal[r['id']]['conditions'][name]['raw_hypos']!=journal[r['id']]['conditions']['greedy']['raw_hypos']]
        chosen.extend(changed[:2])
        slow=max(rows,key=lambda r:journal[r['id']]['conditions'][name]['decoder_seconds'])
        chosen.append(slow)
        chosen=list({r['id']:r for r in chosen}.values())
        # Different model.py files share the same unchanged runtime/helper modules.
        sys.path.insert(0,str(package))
        for module in ('cohere_decoding','decoding_runtime'):sys.modules.pop(module,None)
        spec=importlib.util.spec_from_file_location(f'cohere_epoch{epoch}_package',package/'model.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        model=module.Model();checks=[]
        with torch.inference_mode():
            for row in chosen:
                torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
                actual=model.predict(row['audio_filepath']);elapsed=time.perf_counter()-started
                expected=journal[row['id']]['conditions'][name]['raw_hypos'].strip()
                check={'record_id':row['id'],'duration':float(row['duration']),'exact_transcript_match':actual==expected,
                    'predict_seconds':elapsed,'peak_allocated_gb':torch.cuda.max_memory_allocated()/1e9}
                checks.append(check)
                if actual!=expected:raise RuntimeError('Package transcription differs from evaluated output: '+row['id'])
                print(json.dumps({'event':'wrapper_check','epoch':epoch,**check}),flush=True)
        del model,module;gc.collect();torch.cuda.empty_cache();sys.path.remove(str(package))
        receipt.update(state='verified',local_wrapper_validation_pending=False,
            local_wrapper_checks=checks,local_wrapper_exact_parity=True,
            verification='All archive CRCs/SHA256 members checked; corresponding extracted/hardlinked files individually hash-matched, then used for actual predict calls',
            official_docker_requalified=False,full_dev_re_evaluated=False)
        receipt_path.write_text(json.dumps(receipt,indent=2)+'\n');completed.append(receipt)
        ready=ROOT/'artifacts/submission_ready/track1';ready.mkdir(parents=True,exist_ok=True)
        destination=ready/archive.name
        if not destination.exists():destination.hardlink_to(archive)
        assert sha(destination)==receipt['archive_sha256']
        (ready/(archive.stem+'.report.json')).write_text(json.dumps(receipt,indent=2)+'\n')
    verification_name='package_verification.json' if condition=='selected' else f'package_verification_{condition}.json'
    (OUT/verification_name).write_text(json.dumps(completed,indent=2)+'\n')
    print(json.dumps({'state':'packages_verified','condition':condition,'epochs':[r['epoch'] for r in completed]}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs',nargs='+',type=int,choices=[3,5],default=[3,5])
    parser.add_argument('--condition',default='selected')
    args=parser.parse_args();main(args.epochs,args.condition)
