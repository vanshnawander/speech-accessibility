"""Finish immutable submission downloads, CPU competition checks, and upload aliases."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import zipfile

from download_verified_file import download, digest

ROOT = Path(__file__).resolve().parents[2]
IMAGE = 'xiuwenz2/sapc2-runtime@sha256:bc58ba72721bb17c2f7b7c3f00df2b888e3300f3711d9dbf0977fef49c19c406'


def stop_old_transfers():
    """Stop only obsolete local download clients, leaving all training/log workers alive."""
    scripts = {'scripts/submission/modal_package_moonshine_candidates.py',
               'scripts/submission/modal_competition_wheelhouse.py'}
    stopped = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            args = entry.joinpath('cmdline').read_bytes().decode().split('\0')
        except (OSError,UnicodeError):
            continue
        transfer = ('volume' in args and 'get' in args and any(
            arg.startswith(('artifacts/moonshine_refinement/',
                            str(ROOT/'artifacts/moonshine_refinement/'),
                            'trained_models/parakeet_ultra/full_step_0300_bf16')) for arg in args))
        if transfer or any(arg in scripts for arg in args):
            try:
                os.kill(int(entry.name),signal.SIGTERM)
                stopped.append(int(entry.name))
            except ProcessLookupError:
                pass
    print(json.dumps({'event':'obsolete_local_transfers_stopped','pids':stopped}),flush=True)


def checked_command(args, log=None, timeout=None):
    """Run a concrete task command and retain diagnostic output if it fails."""
    if log is None:
        subprocess.run(args,check=True,timeout=timeout)
    else:
        with Path(log).open('w') as stream:
            subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=timeout)


def main():
    """Verify a frozen candidate snapshot without allocating a local GPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='20261011_evening')
    parser.add_argument('--moonshine-only', action='store_true')
    parser.add_argument('--downloads-pending', action='store_true',
                        help='Let the verifier await atomic ZIPs from an active separate downloader')
    parser.add_argument('--stop-old-transfers', action='store_true')
    args = parser.parse_args()
    if not args.tag or any(ch not in '0123456789abcdefghijklmnopqrstuvwxyz_-' for ch in args.tag):
        raise ValueError('Invalid snapshot tag')
    if args.stop_old_transfers:
        stop_old_transfers()
    directory = ROOT/'artifacts/moonshine_refinement/submissions'/args.tag
    report = json.loads((directory/'report.json').read_text())
    cache = ROOT/'artifacts/moonshine_refinement/runtime_wheels'
    wheel_report = json.loads((cache/'report.json').read_text())
    download('sapc2-training-runs',wheel_report['archive'].removeprefix('/runs/'),
             cache/'wheels.zip',wheel_report['archive_sha256'])
    with zipfile.ZipFile(cache/'wheels.zip') as archive:
        if set(archive.namelist()) != set(wheel_report['wheel_sha256']):
            raise RuntimeError('Dependency cache layout mismatch')
        for name, expected in wheel_report['wheel_sha256'].items():
            with archive.open(name) as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest() != expected:
                    raise RuntimeError('Dependency wheel hash mismatch: '+name)
        archive.extractall(cache/'wheels')
    print(json.dumps({'event':'runtime_wheels_verified'}),flush=True)

    wer = min(report['selected'],key=lambda r:r['wer'])
    cer = min(report['selected'],key=lambda r:r['cer'])
    order = sorted(report['selected'],key=lambda r:(r['step'] not in (wer['step'],cer['step']),r['step']))
    for record in order:
        path = directory/Path(record['archive']).name
        if args.downloads_pending and not path.is_file():
            continue
        if not path.is_file():
            for existing in directory.parent.glob('*/'+path.name):
                if existing != path and existing.stat().st_size == record['bytes'] and digest(existing) == record['archive_sha256']:
                    os.link(existing,path)
                    break
        download('sapc2-training-runs',record['archive'].removeprefix('/runs/'),path,
                 record['archive_sha256'],record['bytes'])
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None or set(archive.namelist()) != set(record['member_sha256']):
                raise RuntimeError('Submission archive layout/CRC mismatch: '+path.name)
        print(json.dumps({'event':'submission_zip_verified','step':record['step']}),flush=True)

    manifest = cache/'Dev.csv'
    download('research-release','SAPC2-train-dev/manifest/Dev.csv',manifest,
             'c61a993372b6195099c56fab7d9c5ffc4f72dd23caeb266740b51eb081fa4b96')
    with manifest.open(newline='') as stream:
        sample = next(row for row in csv.DictReader(stream) if row['id'] == report['smoke_audio_id'])
    candidates = [ROOT/sample['audio_filepath'],
                  ROOT/'dev'/sample['speaker']/(sample['id']+'_16kHz.wav')]
    audio = next((path for path in candidates if path.is_file()),None)
    if audio is None:
        raise FileNotFoundError('The verified smoke WAV is missing locally')
    stage = cache/'competition_stage'
    stage.mkdir(exist_ok=True)
    for filename in ('model.py','setup.sh'):
        shutil.copy2(ROOT/'submissions/track2/moonshine'/filename,stage/filename)
    name = 'sapc-submission-checks-20261012'
    checked_command(['docker','run','-d','--rm','--name',name,'--network','none','--cpus','8','--memory','8g',
                     '-e','PYTHONDONTWRITEBYTECODE=1',
                     '-v',str(ROOT)+':/workspace:ro','-v',str(stage)+':/app/ingested_program',
                     '-v',str(cache/'wheels')+':/wheels:ro','-w','/app/ingested_program',
                     '--entrypoint','bash',IMAGE,'-c','sleep infinity'])
    try:
        # Clean up caches created by a previous root-run setup without changing
        # ownership anywhere outside this disposable inference staging mount.
        checked_command(['docker','exec',name,'chown','-R',f'{os.getuid()}:{os.getgid()}',
                         '/app/ingested_program'],timeout=60)
        checked_command(['docker','exec','-e','PIP_NO_INDEX=1','-e','PIP_FIND_LINKS=/wheels',
                         name,'bash','/app/ingested_program/setup.sh'],directory/'container_setup_verified.log',timeout=600)
        checked_command([sys.executable,str(ROOT/'scripts/submission/verify_moonshine_candidate_archives.py'),
                         '--directory',str(directory),'--container',name,'--stage',str(stage),
                         '--manifest',str(manifest),'--audio',str(audio)],timeout=len(report['selected'])*720)
    finally:
        checked_command(['docker','stop',name],timeout=60)
    print(json.dumps({'event':'competition_cpu_packages_verified','count':len(report['selected'])}),flush=True)

    if args.moonshine_only:
        ready = ROOT/'artifacts/submission_ready/track2'
        ready.mkdir(parents=True, exist_ok=True)
        for name, record in (('best_wer_submission.zip', wer), ('best_cer_submission.zip', cer)):
            original = directory/Path(record['archive']).name
            destination = ready/name
            if destination.exists():
                if digest(destination) == digest(original):
                    continue
                raise RuntimeError('Existing submission alias has different weights: '+str(destination))
            os.link(original, destination)
        (ready/'README.md').write_text(
            '# Moonshine final submissions\n\n'
            '[Best WER](best_wer_submission.zip) · [Best CER](best_cer_submission.zip)\n\n'
            f'All selected checkpoint ZIPs: ../../moonshine_refinement/submissions/{args.tag}/\n\n'
            'Selection uses Dev500 metrics, not full-Dev CPU streaming scores. '
            'Every ZIP passed CPU inference and a one-record official scorer check locally. '
            'These checks do not reproduce the earlier hosted scoring issue.\n')
        print(json.dumps({'event':'moonshine_upload_files_ready','directory':str(ready)}),flush=True)
        return

    source = ROOT/'trained_models/parakeet_ultra/full_step_0300_bf16'
    if source.is_file():
        backup = source.with_name(source.name+'.unverified')
        if backup.exists():
            raise RuntimeError('Existing malformed export backup requires inspection')
        source.rename(backup)
    source.mkdir(exist_ok=True)
    export_report = json.loads((ROOT/'artifacts/parakeet_full_followup/bf16_export_report.json').read_text())
    for filename, checksum in export_report['files_sha256'].items():
        download('sapc2-training-runs',
                 'experiments/parakeet_ultra_full_from_merged_v2/main/last_model_bf16/'+filename,
                 source/filename,checksum)
    (source/'export_report.json').write_text(json.dumps(export_report,indent=2)+'\n')
    checked_command([sys.executable,str(ROOT/'scripts/submission/package_full_step0300_track1.py')],timeout=300)

    ready = ROOT/'artifacts/submission_ready'
    (ready/'track1').mkdir(parents=True,exist_ok=True)
    (ready/'track2').mkdir(exist_ok=True)
    selections = {ready/'track1/parakeet_full_submission.zip':ROOT/'artifacts/parakeet_ultra_full_step0300_track1.zip',
                  ready/'track2/best_wer_submission.zip':directory/Path(wer['archive']).name,
                  ready/'track2/best_cer_submission.zip':directory/Path(cer['archive']).name}
    for destination, original in selections.items():
        if destination.exists():
            if digest(destination) != digest(original):
                raise RuntimeError('Existing ready alias points to different weights: '+str(destination))
        else:
            os.link(original,destination)
    (ready/'README.md').write_text(
        '# Ready submission files\n\n'
        '- [Track 1: Parakeet full checkpoint](track1/parakeet_full_submission.zip)\n'
        '- [Track 2: best WER](track2/best_wer_submission.zip)\n'
        '- [Track 2: best CER](track2/best_cer_submission.zip)\n\n'
        'Track 2 selection uses the frozen October 11 Dev500 snapshot; it is not a full-Dev CPU ranking. '
        'All seven candidate ZIPs are in `../moonshine_refinement/submissions/20261011_evening/`. '
        'Hash and runtime verification reports are in that directory. '
        'Hosted scoring warnings remain unconfirmed without its scoring output files.\n')
    print(json.dumps({'event':'all_upload_files_ready','directory':str(ready)}),flush=True)


if __name__ == '__main__':
    main()
