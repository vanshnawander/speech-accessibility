"""Evaluate an immutable compact CTC ZIP inside the pinned Track 2 image."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import modal

HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
BASE = Path('/runs/experiments/compact_ctc_20261016_v1')
DIGEST = 'sha256:bc58ba72721bb17c2f7b7c3f00df2b888e3300f3711d9dbf0977fef49c19c406'
app = modal.App('sapc2-ctc-official-docker-latency')
runs = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)
volumes = {'/runs': runs,
           '/prepared': modal.Volume.from_name('sapc2-prepared', create_if_missing=False),
           '/source': modal.Volume.from_name('research-release', create_if_missing=False)}
image = (modal.Image.from_registry('xiuwenz2/sapc2-runtime@' + DIGEST, add_python='3.11')
    .env({'PYTHONPATH': '/app:/app/official_utils:/app/SAPC-template/utils',
          'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
          'MKL_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'})
    .add_local_dir(HERE / 'SAPC-template/utils', '/app/SAPC-template/utils')
    .add_local_dir(HERE / 'artifacts/compact_ctc/track2_official/utils', '/app/official_utils')
    .add_local_file(HERE / 'artifacts/compact_ctc/track2_official/track2_starting_kit/local_decode.py', '/app/track2_decode.py')
    .add_local_file(HERE / 'artifacts/compact_ctc/track2_official/source.json', '/app/track2_official_source.json'))
for name in ('ctc_track2_variants.py', 'ctc_cpu_package_finalize.py', 'ctc_track2_contract.py'):
    image = image.add_local_file(HERE / 'scripts/evaluation' / name, '/app/' + name)


@app.function(image=image, cpu=(4, 4), memory=(16384, 16384), timeout=2700,
              volumes=volumes, retries=0, max_containers=1)
def audit(candidate_root):
    from ctc_track2_variants import read, write, digest
    from ctc_track2_contract import extract_verified, qualify
    from ctc_cpu_package_finalize import finalize
    root = Path(candidate_root)
    if (root.parent.name != 'cpu_candidates' or root.parent.parent.parent != BASE
            or len(root.name) != 64 or any(c not in '0123456789abcdef' for c in root.name)):
        raise ValueError('Expected an immutable compact CTC candidate')
    runs.reload()
    snapshot = read(root / 'snapshot.json')
    source = root / 'cpu_optimized'
    original = read(source / 'report.json')
    if original['weights_sha256'] != snapshot['weights_sha256']:
        raise ValueError('CPU ZIP belongs to different checkpoint weights')
    archive = source / 'submission_track2.zip'
    if digest(archive) != original['submission_sha256']:
        raise ValueError('CPU ZIP checksum differs')
    out = root / 'official_docker_latency'; out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='ctc_official_zip_') as temporary:
        package = Path(temporary) / 'submission'; package.mkdir()
        extract_verified(archive, package, original['artifact_hashes'])
        started = time.monotonic()
        subprocess.run(['bash', str(package / 'setup.sh')], check=True, timeout=600)
        setup_seconds = time.monotonic() - started
        if not (out / 'report.json').exists():
            initial = {k: v for k, v in original.items()
                       if k not in ('latency_dev123', 'latency_execution', 'track2_contract')}
            initial.update({'latency_status': 'pending', 'runtime_digest': DIGEST,
                            'checkpoint_snapshot': snapshot,
                            'submission_zip': str(out / archive.name), 'setup_seconds': setup_seconds,
                            'latency_cpu_cores': 4, 'gpu_used': False})
            shutil.copy2(archive, out / archive.name)
            write(out / 'report.json', initial); runs.commit()
        # The worker is a fresh base interpreter: package bootstrap supplies its
        # isolated CPU dependencies, and model load precedes audio-send timing.
        shutil.copytree(package, out / 'submission', dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('.venv', '__pycache__'))
        # Keep installed dependencies outside the byte-verified package tree.
        # Fresh paced interpreters inherit these exact setup-created CPU sites.
        sites = list((package / '.venv/lib').glob('python*/site-packages'))
        if len(sites) != 1:
            raise ValueError('Setup did not create one isolated dependency environment')
        old_pythonpath = os.environ.get('PYTHONPATH', '')
        os.environ['PYTHONPATH'] = str(sites[0]) + ':' + old_pythonpath
        try:
            finalize(out, runs.commit)
            report = qualify(out, runs.commit)
        finally:
            os.environ['PYTHONPATH'] = old_pythonpath
        metrics = report['latency_dev123']
        if metrics['n_utts_with_mfa_start'] != 123:
            raise ValueError('Official streaming coverage differs')
        report['pareto_latency_p50_ms'] = 500 * (
            metrics['ttft_stable_sec']['p50'] + metrics['ttlt_sec']['p50'])
        report['elapsed_seconds_this_attempt'] = time.monotonic() - started
        write(out / 'report.json', report); runs.commit()
        return report


@app.local_entrypoint()
def main(candidate_root: str):
    result = audit.remote(candidate_root)
    step = result['checkpoint_snapshot']['selected_step']
    out = HERE / 'artifacts/compact_ctc/latest_packages'; out.mkdir(parents=True, exist_ok=True)
    (out / ('5m_step' + str(step) + '_official_docker.json')).write_text(
        json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
