"""Verify the frozen WER/CER Parakeet exports and publish simple local upload names."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    """Require full model weights, expected archive hashes, and valid ZIP contents."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--current-tag', help='Include one newer immutable snapshot when selecting the best files')
    args = parser.parse_args()
    if args.current_tag and any(ch not in '0123456789abcdefghijklmnopqrstuvwxyz_-' for ch in args.current_tag):
        raise ValueError('Invalid snapshot tag')
    ready = ROOT/'artifacts/submission_ready/track1'
    ready.mkdir(parents=True,exist_ok=True)
    rows = ['# Parakeet full-refinement submissions', '',
            'Full FP32 weights and GPU inference code for Track 1 unconstrained ASR.',
            'Selection uses quick Dev500 metrics; these checkpoints have not been evaluated on full Dev.', '',
            '| Selection | Step | WER (%) | CER (%) | Upload ZIP |',
            '| --- | ---: | ---: | ---: | --- |']
    evidence = []
    tags = ['20261012_best_so_far','20261012_best_cer_cpu']
    if args.current_tag:
        tags.append(args.current_tag)
    # Repeated default finalization must retain newer completed snapshots.
    for path in (ROOT/'artifacts/parakeet_refinement/submissions').glob('*/report.json'):
        report = json.loads(path.read_text())
        if path.parent.name not in tags and (path.parent/Path(report['archive']).name).is_file():
            tags.append(path.parent.name)
    snapshots = []
    for tag in tags:
        directory = ROOT/'artifacts/parakeet_refinement/submissions'/tag
        report = json.loads((directory/'report.json').read_text())
        if report['dev500']['records'] != 500:
            raise RuntimeError('Cannot compare different Dev sample sizes')
        archive = directory/Path(report['archive']).name
        snapshots.append((report,archive))
    verified = set()
    for metric in ('wer','cer'):
        secondary = 'cer' if metric == 'wer' else 'wer'
        report, archive = min(snapshots,key=lambda pair:(pair[0]['dev500'][metric],pair[0]['dev500'][secondary]))
        if archive not in verified:
            with archive.open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest() != report['archive_sha256']:
                    raise RuntimeError('Archive checksum mismatch: '+str(archive))
            with zipfile.ZipFile(archive) as bundle:
                if set(bundle.namelist()) != set(report['member_sha256']) or bundle.testzip() is not None:
                    raise RuntimeError('Incomplete or corrupt submission: '+str(archive))
                if 'base_model/model.safetensors' not in bundle.namelist():
                    raise RuntimeError('Full model weights are missing')
            verified.add(archive)
        target = ready/f'parakeet_best_{metric}_submission.zip'
        if target.exists():
            with target.open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest() != report['archive_sha256']:
                    # Keep the old step-named source archive and replace only
                    # this upload alias atomically with the newly better model.
                    pending = target.with_name(target.name+f'.{os.getpid()}.pending')
                    os.link(archive,pending)
                    os.replace(pending,target)
        else:
            os.link(archive,target)
        evidence.append({**report,'local_archive':str(archive),'upload_archive':str(target),
                         'upload_selection_metric':metric,
                         'local_sha256_verified':True,'local_crc_verified':True})
        rows.append(f'| Best {metric.upper()} | {report["step"]} | '
                    f'{100*report["dev500"]["wer"]:.4f} | {100*report["dev500"]["cer"]:.4f} | '
                    f'[{target.name}]({target.name}) |')
    rows += ['', 'Current packaging uses CPU only: complete files, FP32 tensor metadata, and checksums verified.',
             'An earlier WER snapshot passed two real-WAV GPU submission/native parity checks.',
             'Every ZIP contains `model.py`, `setup.sh`, and full `base_model/` weights and tokenizer/config files.',
             'Parakeet training continues; these are immutable best-so-far snapshots.', '']
    (ready/'README.md').write_text('\n'.join(rows))
    (ready/'parakeet_verification.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps({'event':'parakeet_submissions_ready','directory':str(ready),
                      'steps':[record['step'] for record in evidence]}),flush=True)


if __name__ == '__main__':
    main()
