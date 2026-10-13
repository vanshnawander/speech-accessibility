"""Download one immutable Modal file in ordered blocks and publish only after SHA verification."""
from pathlib import Path
import argparse
import hashlib
import json
import multiprocessing
import os

import modal
import modal._utils.http_utils as http_utils
from modal_ipv4_cli import ipv4_session


def digest(path):
    """Hash an artifact using bounded memory."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def download(volume_name, remote, destination, expected_sha256, expected_bytes=None):
    """Avoid sparse concurrent writes; retain partials and require the known export hash.

    The public Volume.read_file iterator delivers blocks in order. No model
    weights are deserialized, and no remote files or installed SDK files change.
    """
    destination = Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.is_file() and digest(destination) == expected_sha256:
        print(json.dumps({'event':'existing_file_verified','path':str(destination)}),flush=True)
        return destination
    if destination.exists():
        if not destination.is_file():
            raise ValueError('Destination must be a single file')
        quarantine = destination.with_name(destination.name+'.unverified')
        if quarantine.exists():
            raise RuntimeError('Existing unverified backup requires inspection: '+str(quarantine))
        destination.rename(quarantine)
    partial = destination.with_name(destination.name+'.stream.part')
    http_utils._http_client_with_tls = ipv4_session
    # Each response block is 8 MiB; eight in-flight blocks use about 64 MiB
    # per file and hide network latency while preserving ordered writes.
    multiprocessing.cpu_count = lambda: 8
    volume = modal.Volume.from_name(volume_name,create_if_missing=False)
    checksum, count = hashlib.sha256(), 0
    with partial.open('wb') as stream:
        for block in volume.read_file(remote):
            view, written = memoryview(block), 0
            while written < len(view):
                size = stream.write(view[written:])
                if not size:
                    raise OSError('Artifact write made no progress')
                written += size
            checksum.update(block)
            count += len(block)
            print(json.dumps({'event':'download_progress','file':destination.name,'bytes':count}),flush=True)
        stream.flush()
        os.fsync(stream.fileno())
    if expected_bytes is not None and count != expected_bytes:
        raise RuntimeError(f'Incomplete file: {count} bytes; expected {expected_bytes}')
    if checksum.hexdigest() != expected_sha256:
        raise RuntimeError('Artifact SHA-256 mismatch: '+destination.name)
    partial.replace(destination)
    print(json.dumps({'event':'download_verified','path':str(destination),'bytes':count}),flush=True)
    return destination


def main():
    """Require explicit immutable file provenance for every download."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--volume',required=True)
    parser.add_argument('--remote',required=True)
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--bytes',type=int)
    args = parser.parse_args()
    download(args.volume,args.remote,args.destination,args.sha256,args.bytes)


if __name__ == '__main__':
    main()
