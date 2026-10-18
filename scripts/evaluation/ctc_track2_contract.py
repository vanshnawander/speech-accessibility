"""Test the exact ZIP on CPU against the current official Track 2 policy."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from ctc_track2_variants import digest, read, write


def extract_verified(archive, package, hashes):
    with zipfile.ZipFile(archive) as zipped:
        names = zipped.namelist()
        if len(names) != len(set(names)) or set(names) != set(hashes):
            raise ValueError('ZIP members differ from validated runtime')
        if any(Path(name).is_absolute() or '..' in Path(name).parts for name in names):
            raise ValueError('Unsafe ZIP member')
        zipped.extractall(package)
    for name, expected in hashes.items():
        if digest(Path(package) / name) != expected:
            raise ValueError('ZIP member checksum differs: ' + name)


def batch_probe(package, manifest, output):
    """Fresh base interpreter, packaged dependencies, no network or Torch."""
    package = Path(package); sys.path.insert(0, str(package))
    spec = importlib.util.spec_from_file_location('submitted_model', package / 'model.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    import socket
    def offline(*args, **kwargs):
        raise RuntimeError('Submission attempted network access during decoding')
    socket.socket.connect = offline; socket.create_connection = offline
    runtime = module.Model()  # Exactly the constructor used by ingestion.
    import numpy as np
    from track2_decode import run_batch_decode
    with Path(manifest).open() as stream:
        rows = list(csv.DictReader(stream))
    entries = [(row['id'], str(Path('/prepared') / row['audio_filepath'])) for row in rows]
    ids, predictions = run_batch_decode(runtime, entries, 1600)
    with Path(output).open('w', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(['id', 'raw_hypos'])
        writer.writerows(zip(ids, predictions))
    edge_cases = []
    for count in (0, 1, 159, 160, 161, 733, 1600, 1601):
        def decode():
            runtime.reset(); callbacks = []; runtime.set_partial_callback(callbacks.append)
            for start in range(0, count, 1600):
                if not isinstance(runtime.accept_chunk(np.zeros(min(1600, count-start), np.float32)), str):
                    raise ValueError('accept_chunk must return str')
            final = runtime.input_finished()
            if not isinstance(final, str) or final != runtime.input_finished():
                raise ValueError('EOF must return a stable string')
            if any(not isinstance(text, str) for text in callbacks):
                raise ValueError('Partial callback must receive str')
            return final
        if decode() != decode():
            raise ValueError('Reset leaks state between recordings')
        edge_cases.append(count)
    engines = getattr(runtime, 'engines', None) or [runtime.engine]
    if any(engine.get_providers() != ['CPUExecutionProvider'] for engine in engines):
        raise ValueError('Submission enabled a non-CPU execution provider')
    if any(name == 'torch' or name.startswith('nemo.') for name in sys.modules):
        raise ValueError('Standalone submission unexpectedly imports the training stack')
    write(Path(output).with_suffix('.probe.json'),
          {'records': len(ids), 'cpu_only': True, 'offline_decoding': True,
           'constructor': 'Model()', 'edge_sample_counts': edge_cases,
           'numpy_version': np.__version__, 'threads': runtime.config['threads']})


def qualify(out, commit=lambda: None, manifest=None):
    from track2_reject_check import check_submission
    out = Path(out); report = read(out / 'report.json')
    archive = out / 'submission_track2.zip'
    if digest(archive) != report['submission_sha256']:
        raise ValueError('Contract test ZIP differs from scored ZIP')
    official = read('/app/track2_official_source.json')
    identity = {'submission_sha256': report['submission_sha256'],
                'official_evaluator_commit': official['commit']}
    path = out / 'track2_contract.json'
    if path.exists():
        saved = read(path)
        if any(saved.get(k) != v for k, v in identity.items()):
            raise ValueError('Contract results belong to a different ZIP or evaluator')
        if saved.get('ready_for_submission') is True:
            return {**report, 'track2_contract': saved}
    manifest = Path(manifest) if manifest else Path('/source/SAPC2-train-dev/manifest/Dev_streaming.csv')
    rows = list(csv.DictReader(manifest.open()))
    partials = read(out / 'partials.json')
    if len(rows) != 123 or set(partials) != {row['id'] for row in rows}:
        raise ValueError('Contract check requires complete official Dev123 coverage')
    predictions = out / 'track2_pass1.csv'
    with tempfile.TemporaryDirectory(prefix='ctc_exact_zip_') as temporary:
        package = Path(temporary) / 'submission'; package.mkdir()
        extract_verified(archive, package, report['artifact_hashes'])
        subprocess.run(['bash', str(package / 'setup.sh')], check=True, timeout=600)
        # Base python loads isolated .venv dependencies through model.py bootstrap.
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--package', str(package),
                        '--manifest', str(manifest), '--output', str(predictions)],
                       check=True, timeout=900)
    rejection = check_submission(str(out / 'partials.json'), str(manifest), str(predictions))
    result = {**identity, 'probe': read(predictions.with_suffix('.probe.json')),
              'official_rejection_check': rejection,
              'ready_for_submission': not rejection['rejected'],
              'scope': 'Exact ZIP setup + Model() CPU batch pass; paced Dev123 from identical runtime bytes; official early-emission and normalized final-transcript checks'}
    write(path, result); report['track2_contract'] = result
    write(out / 'report.json', report); commit()
    if rejection['rejected']:
        raise ValueError('Official Track 2 rejection check failed: ' + '; '.join(rejection['reasons']))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('package', 'manifest', 'output'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    batch_probe(args.package, args.manifest, args.output)
