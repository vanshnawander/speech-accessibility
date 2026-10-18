#!/usr/bin/env python3
"""Extract immutable downloaded full Parakeet snapshots, verifying every file."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[2]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def extract(tag):
    source=ROOT/'artifacts/parakeet_refinement/submissions'/tag
    report=json.loads((source/'report.json').read_text())
    archive=source/Path(report['archive']).name
    if archive.stat().st_size!=report['bytes'] or digest(archive)!=report['archive_sha256']:
        raise RuntimeError('Downloaded archive identity differs')
    target=ROOT/'trained_models/parakeet_ultra/full_fit_fp32_v3'/f"step_{report['step']:06d}"
    if target.exists():
        for name,expected in report['member_sha256'].items():
            if digest(target/name)!=expected: raise RuntimeError('Existing snapshot differs: '+name)
        return target
    pending=target.with_name(target.name+'.extracting')
    pending.mkdir(parents=True,exist_ok=False)
    with zipfile.ZipFile(archive) as bundle:
        if set(bundle.namelist())!=set(report['member_sha256']): raise RuntimeError('Archive members differ')
        for name,expected in report['member_sha256'].items():
            path=PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or '\\' in name: raise RuntimeError('Unsafe archive path')
            destination=pending/name; destination.parent.mkdir(parents=True,exist_ok=True)
            checksum=hashlib.sha256()
            with bundle.open(name) as reader,destination.open('xb') as writer:
                for block in iter(lambda:reader.read(8*1024*1024),b''):
                    writer.write(block); checksum.update(block)
            if checksum.hexdigest()!=expected: raise RuntimeError('Extracted checkpoint hash differs: '+name)
    (pending/'setup.sh').chmod(0o755)
    report['local_archive']=str(archive); report['local_checkpoint']=str(target/'base_model')
    report['local_member_hashes_verified']=True
    (pending/'provenance.json').write_text(json.dumps(report,indent=2)+'\n')
    pending.rename(target)
    return target


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('tag')
    args=parser.parse_args()
    print(json.dumps({'checkpoint':str(extract(args.tag))}))
