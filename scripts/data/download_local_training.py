"""Background, bounded-memory download/extraction onto the user's external drive."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import tarfile
import threading
import time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'scripts/submission'))
from modal_ipv4_cli import http_utils, ipv4_session
import modal

http_utils._http_client_with_tls = ipv4_session
multiprocessing.cpu_count = lambda: 4
REMOTE = 'local_training_exports/ctc_20261018/'
LOCK = threading.Lock()


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path=Path(path); pending=path.with_suffix(path.suffix+'.next')
    pending.write_text(json.dumps(value,indent=2)+'\n');pending.replace(path)


def check_drive(destination):
    drive=destination.parent
    if not drive.is_mount() or destination.stat().st_dev == Path('/').stat().st_dev:
        raise RuntimeError('External drive is not mounted; refusing to use system disk')
    if shutil.disk_usage(destination).free < 20*1024**3:
        raise RuntimeError('External drive reached the 20 GiB free-space reserve')


def extract(archive, destination):
    with tarfile.open(archive, 'r:') as source:
        members=source.getmembers()
        for item in members:
            path=Path(item.name)
            if path.is_absolute() or '..' in path.parts or not item.isfile():
                raise ValueError('Unexpected training archive member: '+item.name)
        source.extractall(destination, members=members, filter='data')


def copy_sources(destination):
    target=destination/'code';target.mkdir(exist_ok=True)
    roots=('scripts','tests','docs','submissions/track2/compact_ctc',
           'submissions/track2/pretrained_ctc','SAPC-template/utils',
           'SAPC-template/track2_starting_kit','artifacts/compact_ctc/frozen_sources',
           'artifacts/compact_ctc/track2_official')
    for relative in roots:
        original=REPO/relative
        if original.exists():
            shutil.copytree(original,target/relative,dirs_exist_ok=True,
                ignore=shutil.ignore_patterns('__pycache__','.git','.env','*.zip','*.pt','*.nemo','*.onnx','*.pyc'))
    for name in ('README.md','requirements.txt','pyproject.toml'):
        if (REPO/name).is_file():shutil.copy2(REPO/name,target/name)
    frozen=REPO/'artifacts/compact_ctc/frozen_sources/main/pretrained_ctc_worker.py'
    if frozen.is_file():
        shutil.copy2(frozen,target/'scripts/training/baseline_main_pretrained_ctc_worker.py')
    (destination/'LOCAL_TRAINING.md').write_text(
        '# Local ASR training assets\n\n'
        'The `assets/` tree preserves Modal paths: `runs/`, `prepared/`, and `source/`.\n'
        'Use container bind mounts from these three folders to `/runs`, `/prepared`, and `/source` '
        'to retain the original audited manifest paths and checksums. Set PYTHONPATH to include '
        'code/scripts/training, code/scripts/evaluation and code/SAPC-template/utils. The frozen '
        'baseline_main_pretrained_ctc_worker.py alias is included beside the current worker.\n\n'
        'The code/ tree contains trainers, pinned Modal image recipes, frozen source revisions, '
        'CPU runtimes, tests and docs. The image recipe pins Torch 2.9.1, NeMo 2.7.0, '
        'NumPy 2.2.6 and Transformers 4.57.6. GPU training has not been started locally.\n\n'
        'The three model roots contain local_snapshot.json and a full recovery referenced by '
        'training/recovery_latest.json (1M) or training/latest.json (2M/5M). These preserve '
        'weights, optimizer, random states, schedule and the exact data cursor. Selected best '
        'deployment checkpoints are included separately. Snapshots are taken at export start; '
        'Modal training can advance independently.\n\n'
        'Shared pretrained_medium/features_batched contains the original feature shards and identity '
        'manifest. pretrained_medium/data/teacher contains filtered Cohere supervision. '
        'cohere_lora_20261014_v1/merged/epoch_03 contains the teacher model and processor.\n\n'
        'Download progress: status.json; verified archive hashes: completed.json. Archives remain '
        'in archives/ and verified extracted files in assets/. Re-run the downloader with the '
        'same destination to skip completed shards. Do not train from incomplete downloads.\n\n'
        'Existing Modal training batches and the full RAM feature cache assume more memory than '
        'many local machines. Local batch sizes/cache loading must be adapted to the actual '
        'GPU/RAM before training; these original snapshots remain unchanged.\n')


def main(destination):
    destination=Path(destination).resolve();destination.mkdir(parents=True,exist_ok=True)
    check_drive(destination)
    # Refuse duplicate concurrent writers on this destination.
    import fcntl
    lock=(destination/'.download.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(destination/'process.json',{'pid':os.getpid(),'started_unix':time.time(),'source_volume':'sapc2-training-runs'})
    for folder in ('archives','assets'):(destination/folder).mkdir(exist_ok=True)
    copy_sources(destination)
    volume=modal.Volume.from_name('sapc2-training-runs',create_if_missing=False);volume.hydrate()
    completed_path=destination/'completed.json'
    completed=json.loads(completed_path.read_text()) if completed_path.exists() else {}
    status={'state':'waiting_for_remote_staging','completed_shards':len(completed),'active':{},'started_unix':time.time()}
    def status_write():
        write(destination/'status.json',status)
    def remote_json(name):
        return json.loads(b''.join(volume.read_file(REMOTE+name)))
    def transfer(entry):
        index=str(entry['index']);archive=destination/'archives'/f'{entry["index"]:05d}.tar'
        partial=archive.with_suffix('.tar.part')
        for attempt in range(1,9):
            try:
                check_drive(destination)
                if not archive.exists() or sha(archive)!=entry['sha256']:
                    checksum=hashlib.sha256();count=0;last_update=0
                    with partial.open('wb') as stream:
                        for block in volume.read_file(entry['remote']):
                            check_drive(destination);stream.write(block);checksum.update(block);count+=len(block)
                            if time.monotonic()-last_update>3:
                                with LOCK:
                                    status['active'][index]={'bytes':count,'total_bytes':entry['bytes'],'attempt':attempt};status_write()
                                last_update=time.monotonic()
                        stream.flush();os.fsync(stream.fileno())
                    if count!=entry['bytes'] or checksum.hexdigest()!=entry['sha256']:
                        raise ValueError('Downloaded shard size/SHA mismatch')
                    partial.replace(archive)
                extract(archive,destination/'assets')
                with LOCK:
                    completed[index]=entry;write(completed_path,completed)
                    status['active'].pop(index,None);status['completed_shards']=len(completed)
                    status['verified_download_bytes']=sum(x['bytes'] for x in completed.values())
                    status_write()
                print(json.dumps({'download_verified':entry,'completed_shards':len(completed)}),flush=True)
                return
            except Exception as error:
                print(json.dumps({'download_retry':index,'attempt':attempt,'error':str(error)}),flush=True)
                if attempt==8:raise
                time.sleep(min(60,attempt*5))
    pending={};plan=None
    with ThreadPoolExecutor(2) as pool:
        while True:
            check_drive(destination)
            for index,future in list(pending.items()):
                if future.done():future.result();del pending[index]
            try:
                if plan is None:
                    plan=remote_json('plan.json');write(destination/'remote_plan.json',plan)
                    remaining=sum(item['bytes'] for index,items in enumerate(plan['shards'])
                                  if str(index) not in completed for item in items)
                    needed=remaining*2+20*1024**3
                    if needed>shutil.disk_usage(destination).free:
                        raise RuntimeError('Insufficient disk space for verified archives plus extracted data')
                    with LOCK:
                        status.update({'files':plan['files'],'unpacked_bytes':plan['unpacked_bytes'],
                                       'total_shards':len(plan['shards']),'state':'downloading'});status_write()
                ready=remote_json('ready.json')
            except FileNotFoundError:
                with LOCK:status_write()
                time.sleep(15);continue
            for entry in ready['shards']:
                key=str(entry['index'])
                if key not in completed and key not in pending and len(pending)<2:
                    pending[key]=pool.submit(transfer,entry)
            if ready['complete'] and len(completed)==len(plan['shards']) and not pending:
                with LOCK:status['state']='complete';status['finished_unix']=time.time();status_write()
                print(json.dumps({'download_complete':status}),flush=True);return
            time.sleep(3 if pending else 15)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--destination',required=True)
    args=parser.parse_args()
    try:main(args.destination)
    except Exception as error:
        root=Path(args.destination)
        if root.parent.is_mount():write(root/'error.json',{'error':str(error),'unix':time.time()})
        raise
