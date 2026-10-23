"""Read-only archive audit after an interrupted external-drive download."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def main(destination, output):
    destination, output = Path(destination), Path(output)
    if not destination.parent.is_mount():
        raise RuntimeError('Expected external drive is not mounted')
    entries = json.loads((destination / 'completed.json').read_text())
    report = {'state': 'verifying', 'started_unix': time.time(), 'total': len(entries),
              'verified': [], 'failures': [], 'extracted_files_verified': False}
    def save():
        output.parent.mkdir(parents=True, exist_ok=True)
        pending = output.with_suffix('.json.next')
        pending.write_text(json.dumps(report, indent=2) + '\n'); pending.replace(output)
    save()
    for key in sorted(entries, key=int):
        row = entries[key]; path = destination / 'archives' / f'{int(key):05d}.tar'
        try:
            if path.stat().st_size != row['bytes']:
                raise ValueError('Archive size differs')
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != row['sha256']:
                raise ValueError('Archive SHA-256 differs')
            report['verified'].append(row)
        except (OSError, ValueError) as error:
            report['failures'].append({'index': int(key), 'error': str(error)})
        report['verified_bytes'] = sum(r['bytes'] for r in report['verified'])
        save()
        print(json.dumps({'checked': len(report['verified']) + len(report['failures']),
                          'verified': len(report['verified']), 'failures': len(report['failures']),
                          'verified_bytes': report['verified_bytes']}), flush=True)
    report['state'] = 'verified' if not report['failures'] else 'requires_redownload'
    report['finished_unix'] = time.time(); save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--destination', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(); main(args.destination, args.output)
