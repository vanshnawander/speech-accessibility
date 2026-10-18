"""Download an immutable CPU candidate, preserving verified artifact identity."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from modal_ipv4_cli import http_utils, ipv4_session


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fetch(candidate, destination, official=False):
    import modal
    http_utils._http_client_with_tls = ipv4_session
    parts = Path(candidate).parts
    if (len(parts) != 5 or parts[:2] != ('experiments', 'compact_ctc_20261016_v1')
            or parts[3] != 'cpu_candidates' or len(parts[4]) != 64
            or any(c not in '0123456789abcdef' for c in parts[4])):
        raise ValueError('Expected a relative immutable compact CTC candidate path')
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    volume = modal.Volume.from_name('sapc2-training-runs'); volume.hydrate()
    def metadata(relative):
        return json.loads(b''.join(volume.read_file(candidate + '/' + relative)))
    identity = metadata('snapshot.json')
    selected = 'official_docker_latency' if official else 'cpu_optimized'
    report = metadata(selected + '/report.json')
    if identity['weights_sha256'] != parts[4] or report['weights_sha256'] != parts[4]:
        raise ValueError('Package weights differ from candidate identity')
    def download(relative, expected=None):
        target = destination / relative; target.parent.mkdir(parents=True, exist_ok=True)
        if expected and target.exists() and sha(target) == expected:
            return target
        pending = target.with_suffix(target.suffix + '.part')
        try:
            with pending.open('wb') as stream:
                for chunk in volume.read_file(candidate + '/' + relative):
                    stream.write(chunk)
        except Exception:
            pending.unlink(missing_ok=True)
            raise
        if expected and sha(pending) != expected:
            raise ValueError('Downloaded artifact checksum differs: ' + relative)
        pending.replace(target)
        print(json.dumps({'downloaded': str(target), 'bytes': target.stat().st_size,
                          'sha256': sha(target)}), flush=True)
        return target
    for name, checksum in identity['files'].items():
        download(name, checksum)
    download('snapshot.json')
    archive = download(selected + '/submission_track2.zip', report['submission_sha256'])
    with zipfile.ZipFile(archive) as zipped:
        if (len(zipped.namelist()) != len(set(zipped.namelist()))
                or set(zipped.namelist()) != set(report['artifact_hashes'])):
            raise ValueError('Downloaded ZIP members differ')
        for name, expected in report['artifact_hashes'].items():
            if Path(name).is_absolute() or '..' in Path(name).parts:
                raise ValueError('Unsafe ZIP path')
            if hashlib.sha256(zipped.read(name)).hexdigest() != expected:
                raise ValueError('ZIP member checksum differs: ' + name)
    for name in ('report.json', 'track2_contract.json', 'partials.json', 'track2_pass1.csv',
                 'latency_state.json'):
        try:
            download(selected + '/' + name)
        except FileNotFoundError:
            if name != 'report.json' and report.get('latency_status') != 'complete':
                continue
            raise
    verified = {'weights_sha256': parts[4], 'recovery': identity.get('recovery'),
                'submission_sha256': report['submission_sha256'],
                'zip_members_verified': True, 'candidate': candidate,
                'source_directory': selected,
                'ready_for_submission': report.get('track2_contract', {}).get('ready_for_submission', False)}
    (destination / selected / 'local_verification.json').write_text(json.dumps(verified, indent=2) + '\n')
    return verified


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--destination', required=True)
    parser.add_argument('--official', action='store_true')
    args = parser.parse_args()
    print(json.dumps(fetch(args.candidate, args.destination, args.official), indent=2))
