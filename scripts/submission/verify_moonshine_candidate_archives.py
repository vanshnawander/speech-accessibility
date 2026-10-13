"""Verify downloaded candidate ZIPs in a prepared competition CPU container."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    """Extract one archive at a time, exercise CPU ingestion, and run official SCTK scoring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--container', default='sapc-moonshine-candidates-20261011')
    parser.add_argument('--stage', type=Path, default=Path('/tmp/sapc_moonshine_candidate_stage'))
    parser.add_argument('--manifest', type=Path, default=Path('/tmp/moonshine_dev_manifest.csv'))
    parser.add_argument('--audio', type=Path, required=True)
    parser.add_argument('--download-wait-seconds', type=float, default=1800,
                        help='Wait for each atomic ZIP download while other candidates are tested')
    args = parser.parse_args()
    report = json.loads((args.directory/'report.json').read_text())
    if not 5 <= len(report['selected']) <= 10:
        raise RuntimeError('Expected 5–10 packages')
    if not args.stage.is_dir():
        raise RuntimeError('Container staging directory must already exist')
    audio = args.audio.resolve()
    relative_audio = audio.relative_to(ROOT)
    identifier = audio.stem.removesuffix('_16kHz')
    with args.manifest.open(newline='') as stream:
        row = next(row for row in csv.DictReader(stream) if row['id'] == identifier)
    evidence = {'competition_image': 'xiuwenz2/sapc2-runtime@sha256:bc58ba72721bb17c2f7b7c3f00df2b888e3300f3711d9dbf0977fef49c19c406',
                'audio_id': identifier, 'hosted_scoring_reproduced': False, 'candidates': []}
    for record in report['selected']:
        archive = args.directory/Path(record['archive']).name
        deadline = time.monotonic() + args.download_wait_seconds
        if not archive.is_file():
            print(json.dumps({'event':'awaiting_archive','step':record['step']}),flush=True)
        while not archive.is_file() and time.monotonic() < deadline:
            time.sleep(5)
        if not archive.is_file():
            raise RuntimeError(f'ZIP download not complete: {archive}')
        with archive.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != record['archive_sha256']:
                raise RuntimeError(f'Archive checksum mismatch: {archive}')
        # Leave the mounted working directory itself intact. Only replace its children.
        for child in args.stage.iterdir():
            if child.is_symlink() or child.is_file():
                child.unlink()
            elif child.is_dir():
                shutil.rmtree(child)
        with zipfile.ZipFile(archive) as bundle:
            if set(bundle.namelist()) != set(record['member_sha256']):
                raise RuntimeError(f'Unexpected ZIP layout: {archive}')
            for name, expected in record['member_sha256'].items():
                h = hashlib.sha256()
                with bundle.open(name) as stream:
                    for block in iter(lambda: stream.read(4*1024*1024), b''):
                        h.update(block)
                if h.hexdigest() != expected:
                    raise RuntimeError(f'ZIP member hash mismatch: {name}')
            bundle.extractall(args.stage)
        output = args.directory/f'verification_step{record["step"]:06d}'
        output.mkdir(exist_ok=True)
        code = (
            "import sys,json; sys.path.insert(0,'/workspace/scripts/submission'); "
            "from smoke_moonshine_cpu import check_worker; "
            f"result=check_worker(('/app/ingested_program',{('/workspace/'+relative_audio.as_posix())!r})); "
            "print('CPU_CANDIDATE_SMOKE='+json.dumps(result),flush=True)"
        )
        run = subprocess.run(['docker','exec',args.container,'python3','-c',code],
                             capture_output=True, text=True, timeout=600)
        (output/'cpu_ingestion.log').write_text(run.stdout+'\n'+run.stderr)
        if run.returncode:
            raise RuntimeError(f'Competition CPU inference failed; see {output}/cpu_ingestion.log')
        lines = [line.removeprefix('CPU_CANDIDATE_SMOKE=') for line in run.stdout.splitlines()
                 if line.startswith('CPU_CANDIDATE_SMOKE=')]
        if len(lines) != 1:
            raise RuntimeError('Missing CPU inference result')
        smoke = json.loads(lines[0])
        (output/'manifest.csv').write_text('id\n'+identifier+'\n')
        with (output/'predictions.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['id','raw_hypos'])
            writer.writeheader()
            writer.writerow({'id': identifier, 'raw_hypos': smoke['final']})
        for index, column in enumerate(('norm_text_with_disfluency','norm_text_without_disfluency'), 1):
            # The official scorer assigns sequential IDs in manifest order.
            (output/f'ref{index}.Audit.norm.trn').write_text(f'{row[column]} (utt000001)\n')
        scorer_env = {**os.environ, 'PATH': str(ROOT/'external/SCTK/bin')+os.pathsep+os.environ['PATH']}
        score = subprocess.run([sys.executable,str(ROOT/'SAPC-template/utils/evaluate.py'),
                                '--split','Audit','--hyp-csv',str(output/'predictions.csv'),
                                '--manifest-csv',str(output/'manifest.csv'),'--ref-dir',str(output),
                                '--eval-dir',str(output/'eval'),'--out-json',str(output/'metrics.json')],
                               capture_output=True, text=True, timeout=120, env=scorer_env)
        (output/'scoring.log').write_text(score.stdout+'\n'+score.stderr)
        if score.returncode or not (output/'metrics.json').is_file():
            raise RuntimeError(f'Official local scoring failed; see {output}/scoring.log')
        item = {'step': record['step'], 'archive_sha256':record['archive_sha256'],
                'cpu_ingestion': smoke, 'scorer_exit_status': score.returncode,
                'scorer_metrics': json.loads((output/'metrics.json').read_text()),
                'quality_evaluation': 'one-record functional check; not a Dev accuracy benchmark'}
        evidence['candidates'].append(item)
        (args.directory/'competition_verification.json').write_text(json.dumps(evidence, indent=2)+'\n')
        print(json.dumps({'event': 'competition_candidate_verified', 'step': record['step']}), flush=True)
    print(json.dumps({'event':'all_candidates_verified','count':len(evidence['candidates'])}), flush=True)


if __name__ == '__main__':
    main()
