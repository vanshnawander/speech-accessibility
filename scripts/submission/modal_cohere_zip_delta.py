"""Capture tiny ZIP provenance differences when both selected models are identical.

Downloading the shared 4 GB model once is sufficient: local reconstruction must
match the independent, runtime-tested best-CER archive's entire SHA-256 exactly.
"""
import hashlib
import json
from pathlib import Path
import modal

ROOT=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
REMOTE=Path('/runs/experiments/cohere_lora_20261014_v1/submissions')
app=modal.App('sapc2-cohere-selected-zip-metadata')
runs=modal.Volume.from_name('sapc2-training-runs',create_if_missing=False)


@app.function(image=modal.Image.debian_slim(python_version='3.12'),cpu=4,memory=2048,
              timeout=1800,volumes={'/runs':runs})
def capture():
    runs.reload()
    reports=[json.loads((REMOTE/selection/'report.json').read_text())
             for selection in ('best_wer','best_cer')]
    original,other=reports
    if any(r['state']!='verified' for r in reports) or original['bytes']!=other['bytes']:
        raise RuntimeError('Require verified equal-size selected archives')
    members=[{k:v for k,v in r['member_sha256'].items() if k!='provenance.json'} for r in reports]
    if members[0]!=members[1] or original['official_dev']!=other['official_dev']:
        raise RuntimeError('Selected weights or inference assets differ; download separately')
    paths=[Path(r['archive']) for r in reports]
    if any(not p.is_relative_to(REMOTE) for p in paths): raise RuntimeError('Unexpected source path')
    hashes=[hashlib.sha256(),hashlib.sha256()]; patches=[]; changed=0; offset=0
    with paths[0].open('rb') as a,paths[1].open('rb') as b:
        while True:
            left,right=a.read(8*1024*1024),b.read(8*1024*1024)
            if len(left)!=len(right): raise RuntimeError('Archive lengths differ')
            if not left: break
            hashes[0].update(left); hashes[1].update(right)
            if left!=right:
                start=None
                for i,(x,y) in enumerate(zip(left,right)):
                    if x!=y and start is None: start=i
                    if start is not None and (x==y or i==len(left)-1):
                        end=i if x==y else i+1
                        patches.append({'offset':offset+start,'before':left[start:end].hex(),'after':right[start:end].hex()})
                        changed+=end-start; start=None
                        if changed>65536 or len(patches)>4096:
                            raise RuntimeError('Difference exceeds metadata-only limit')
            offset+=len(left)
    if any(h.hexdigest()!=r['archive_sha256'] for h,r in zip(hashes,reports)):
        raise RuntimeError('Source ZIP hashes differ from runtime-verified reports')
    return {'state':'verified','source_archive_sha256':hashes[0].hexdigest(),
            'target_archive_sha256':hashes[1].hexdigest(),'bytes':offset,
            'shared_weights_sha256':original['member_sha256']['base_model/model.safetensors'],
            'changed_bytes':changed,'patches':patches,
            'scope':'All model and inference assets identical; reconstruct selection provenance and ZIP metadata only'}


@app.local_entrypoint()
def main():
    result=capture.remote()
    path=ROOT/'artifacts/cohere_lora/packaging_request_20261015/zip_delta.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({key:value for key,value in result.items() if key!='patches'},indent=2))
