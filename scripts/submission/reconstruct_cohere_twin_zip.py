#!/usr/bin/env python3
"""Recreate a byte-identical second Cohere ZIP from authenticated remote differences."""
import argparse
import json
from pathlib import Path
import shutil
from download_verified_file import digest


def reconstruct(source,destination,delta):
    source,destination=Path(source),Path(destination)
    if delta['state']!='verified' or source.stat().st_size!=delta['bytes']:
        raise RuntimeError('Source ZIP size differs')
    if digest(source)!=delta['source_archive_sha256']:
        raise RuntimeError('Source ZIP SHA-256 differs')
    if destination.exists():
        if digest(destination)!=delta['target_archive_sha256']:
            raise RuntimeError('Existing target ZIP differs')
        return destination
    destination.parent.mkdir(parents=True,exist_ok=True)
    pending=destination.with_name(destination.name+'.reconstructing')
    if pending.exists(): raise RuntimeError('Previous incomplete reconstruction requires inspection')
    shutil.copyfile(source,pending)
    with pending.open('r+b') as stream:
        changed=0; end=0
        for patch in delta['patches']:
            before,after=bytes.fromhex(patch['before']),bytes.fromhex(patch['after'])
            start=patch['offset']
            if not before or len(before)!=len(after) or start<end or start+len(before)>delta['bytes']:
                raise RuntimeError('Invalid metadata patch bounds')
            changed+=len(before); end=start+len(before)
            if changed>65536: raise RuntimeError('Metadata-only change limit exceeded')
            stream.seek(start)
            if stream.read(len(before))!=before: raise RuntimeError('Source metadata bytes differ')
            stream.seek(start); stream.write(after)
    if digest(pending)!=delta['target_archive_sha256']:
        raise RuntimeError('Reconstructed ZIP differs from remote runtime-tested archive')
    pending.rename(destination)
    return destination


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--delta',type=Path,required=True)
    args=parser.parse_args()
    print(reconstruct(args.source,args.destination,json.loads(args.delta.read_text())))
