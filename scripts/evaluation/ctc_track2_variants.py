"""CPU-only, immutable packaging of the three actively trained CTC variants."""
import hashlib
import json
from pathlib import Path
import shutil

BASE = Path('/runs/experiments/compact_ctc_20261016_v1')
VARIANTS = {'1m': ('indra_ctc_1m_fit_v3', 'selected.pt'),
            '2m': ('pretrained_ctc_2m_v1', 'selected.nemo'),
            '5m': ('pretrained_ctc_5m_v1', 'selected.nemo')}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); pending = path.with_suffix(path.suffix + '.next')
    pending.write_text(json.dumps(value, indent=2) + '\n'); pending.replace(path)


def snapshot(variant, base=BASE, commit=lambda: None, checkpoint_sha=None):
    """Copy a verified selected generation; never export mutable live weights."""
    if variant not in VARIANTS:
        raise ValueError('Choose 1m, 2m or 5m')
    name, checkpoint_name = VARIANTS[variant]
    source = Path(base) / name
    exported = read(source / 'training/export.json') if checkpoint_sha is None else None
    expected = exported['selected_sha256'] if exported is not None else checkpoint_sha
    if len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError('Invalid checkpoint identity')
    root = source / 'cpu_candidates' / expected
    marker = root / 'snapshot.json'
    if marker.exists():
        identity = read(marker)
        if identity['variant'] != variant or identity['weights_sha256'] != expected:
            raise ValueError('Snapshot identity differs')
        for relative, checksum in identity['files'].items():
            if digest(root / relative) != checksum:
                raise ValueError('Immutable snapshot bytes changed: ' + relative)
        return root
    if checkpoint_sha is not None:
        raise ValueError('Requested immutable snapshot does not exist')
    root.mkdir(parents=True, exist_ok=True)
    required = ['training/' + checkpoint_name, 'training/export.json',
                'training/config.json', 'training/best.json']
    if variant == '1m':
        required += ['data/train.jsonl', 'data/audit.json']
    for relative in required:
        target = root / relative; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / relative, target)
    saved = read(root / 'training/export.json')
    best = read(root / 'training/best.json')
    if (digest(root / 'training' / checkpoint_name) != expected or
            saved != exported or best['weights_sha256'] != expected or
            read(source / 'training/export.json') != exported):
        raise ValueError('Selected generation changed during snapshot; retry after volume reload')
    identity = {'variant': variant, 'source_root': str(source),
                'weights_sha256': expected, 'selected_step': exported.get('step'),
                'files': {p: digest(root / p) for p in required},
                'scope': 'Immutable selected generation; live training remains independent'}
    write(marker, identity); commit()
    print(json.dumps({'cpu_snapshot': identity}), flush=True)
    return root


def validate_latest_reference(folder, reference):
    """Pin an immutable recovery, independently of the moving latest pointer."""
    folder = Path(folder)
    name = reference['path']
    if Path(name).name != name or not name.endswith('.pt'):
        raise ValueError('Unsafe recovery checkpoint path')
    if digest(folder / name) != reference['sha256']:
        raise ValueError('Recovery checkpoint checksum differs')
    if digest(folder / 'config.json') != reference['config_sha256']:
        raise ValueError('Recovery training configuration differs')
    return folder / name


def snapshot_latest_native(variant, reference, base=BASE, commit=lambda: None):
    """Export the requested recovery's weights without promoting it as best."""
    if variant not in ('2m', '5m'):
        raise ValueError('A native recovery requires 2m or 5m')
    source = Path(base) / VARIANTS[variant][0]
    folder = source / 'training'
    checkpoint = validate_latest_reference(folder, reference)
    index = source / 'cpu_latest' / reference['sha256'] / 'snapshot.json'
    if index.exists():
        pinned = read(index)
        if pinned['recovery'] != reference:
            raise ValueError('Recovery snapshot identity differs')
        return snapshot(variant, base, commit, pinned['weights_sha256'])
    import torch
    from nemo.collections.asr.models import EncDecCTCModelBPE
    config = read(folder / 'config.json')
    if digest(folder / 'initial.nemo') != config['initial_sha256']:
        raise ValueError('Initial native architecture checksum differs')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    for key in ('step', 'epoch', 'epoch_cursor', 'config_sha256', 'plan_sha256'):
        if saved[key] != reference[key]:
            raise ValueError('Recovery state differs from pinned reference: ' + key)
    model = EncDecCTCModelBPE.restore_from(str(folder / 'initial.nemo'),
                                          map_location=torch.device('cpu')).eval()
    model.load_state_dict(saved['model'], strict=True)
    if sum(p.numel() for p in model.parameters()) != config['parameters']:
        raise ValueError('Recovered model parameter count differs')
    model.preprocessor.featurizer.dither = 0.
    model.preprocessor.featurizer.pad_to = 0
    model.encoder.set_default_att_context_size([70, 0])
    staging = index.parent
    staging.mkdir(parents=True, exist_ok=True)
    model.save_to(str(staging / 'latest.nemo'))
    expected = digest(staging / 'latest.nemo')
    root = source / 'cpu_candidates' / expected
    target = root / 'training'; target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(staging / 'latest.nemo', target / 'selected.nemo')
    shutil.copy2(folder / 'config.json', target / 'config.json')
    write(target / 'recovery_reference.json', reference)
    write(target / 'export.json', {'selected_sha256': expected,
          'step': reference['step'], 'epoch': reference['epoch'],
          'parameters': config['parameters'], 'variant': variant, 'context': [70, 0],
          'selection': 'Latest committed recovery requested by user; not best-selected',
          'recovery_sha256': reference['sha256']})
    required = ['training/' + name for name in
                ('selected.nemo', 'config.json', 'export.json', 'recovery_reference.json')]
    identity = {'variant': variant, 'source_root': str(source), 'weights_sha256': expected,
                'selected_step': reference['step'], 'recovery': reference,
                'files': {p: digest(root / p) for p in required},
                'scope': 'Immutable latest recovery export; live training and best selection unchanged'}
    write(root / 'snapshot.json', identity)
    write(index, identity); commit()
    print(json.dumps({'latest_cpu_snapshot': identity}), flush=True)
    return snapshot(variant, base, commit, expected)


BOOTSTRAP = '''# Track 2 isolated dependency bootstrap (before third-party imports).
import sys as _sys
from pathlib import Path as _Path
_root = _Path(__file__).resolve().parent
for _site in sorted((_root / '.venv' / 'lib').glob('python*/site-packages')):
    _sys.path.insert(0, str(_site))
_sys.path.insert(0, str(_root))
'''


def prepare_bundle(out):
    """Isolate ORT dependencies from the evaluator's preinstalled CUDA stack."""
    out = Path(out); package = out / 'submission'
    report = read(out / 'report.json')
    if report.get('artifact_hashes'):
        return  # The finalizer checks every previously validated byte.
    model = package / 'model.py'
    source = model.read_text()
    if not source.startswith(BOOTSTRAP):
        model.write_text(BOOTSTRAP + source)
    (package / 'setup.sh').write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        'ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
        'python3 -m venv "$ROOT/.venv"\n'
        '"$ROOT/.venv/bin/python" -m pip install --disable-pip-version-check '
        'numpy==2.2.6 onnxruntime==1.23.2 sentencepiece==0.2.1 threadpoolctl==3.6.0\n')
    (package / 'setup.sh').chmod(0o755)
    (package / 'requirements.txt').unlink(missing_ok=True)
    for cache in package.rglob('__pycache__'):
        shutil.rmtree(cache)
    # Never place labels, audio, training state, or evaluation hypotheses in ZIPs.
    allowed = {'model.py', 'setup.sh', 'README.md', 'runtime.json', 'frontend.npz',
               'feature_frontend.py', 'tokenizer.model', 'first.onnx', 'next.onnx', 'model.onnx'}
    unexpected = {str(p.relative_to(package)) for p in package.rglob('*') if p.is_file()} - allowed
    if unexpected:
        raise ValueError('Unexpected CPU package contents: ' + ', '.join(sorted(unexpected)))


def evaluate(variant, commit=lambda: None, checkpoint_sha=None):
    import torch
    if torch.cuda.is_available():
        raise RuntimeError('CPU submission packaging must never allocate a GPU')
    root = snapshot(variant, commit=commit, checkpoint_sha=checkpoint_sha)
    import ctc_cpu_package_finalize as finalizer
    from ctc_track2_contract import qualify
    original = finalizer.finalize
    def checked_finalize(out, commit=lambda: None, manifest=None):
        prepare_bundle(out)
        result = original(out, commit, manifest)
        return qualify(out, commit)
    finalizer.finalize = checked_finalize
    try:
        if variant == '1m':
            import indra_ctc_cpu_worker as worker
            worker.ROOT = root
            return worker.evaluate(commit)
        from pretrained_ctc_cpu_optimize import optimize
        result = optimize(commit, root=root, context_override=0)
        return qualify(root / 'cpu_optimized', commit)
    finally:
        finalizer.finalize = original
