#!/usr/bin/env python3
"""Capture a consistent, immutable copy of an active Parakeet run's best LoRA."""
from __future__ import annotations

# Local workflows live in purpose-specific folders; Modal uploads helpers flat under /app.
import sys as _sys
from pathlib import Path as _Path

_source_root = _Path(__file__).resolve().parent.parent
if (_source_root / "_bootstrap.py").is_file() and _source_root.name == "scripts":
    _sys.path.insert(0, str(_source_root))
    from _bootstrap import configure_local_imports as _configure_local_imports
    _PROJECT_ROOT = _configure_local_imports()
else:
    _PROJECT_ROOT = _Path(__file__).resolve().parent


import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

ROOT = _PROJECT_ROOT
# Resolve Modal beside the active Python interpreter (fi-bench for local commands).
MODAL = Path(sys.executable).with_name("modal")
VOLUME = 'sapc2-training-runs'


def sha256(path):
    """Return a file SHA-256 digest using bounded reads."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def best_record(path):
    """Identify the best heldout validation-loss step in the saved Parakeet training log."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    checks = [row for row in rows if 'validation_loss' in row]
    if not checks or any(not math.isfinite(row['validation_loss']) for row in checks):
        raise RuntimeError('Missing or nonfinite heldout validation history')
    best = min(checks, key=lambda row: row['validation_loss'])
    if checks[-1]['best_validation_loss'] != best['validation_loss']:
        raise RuntimeError('Best adapter cannot be identified from the saved training log')
    return best


def verify_adapter(folder):
    # Explicit CPU reads: this helper never initializes CUDA or loads the base model.
    """Read LoRA tensors on CPU and verify their rank, target modules, parameter count, and finite values."""
    import torch
    from safetensors import safe_open
    config = json.loads((folder / 'adapter_config.json').read_text())
    if (config['peft_type'], config['r'], config['lora_alpha']) != ('LORA', 8, 16):
        raise RuntimeError('Unexpected Parakeet LoRA configuration')
    if set(config['target_modules']) != {'q_proj', 'v_proj'}:
        raise RuntimeError('Unexpected LoRA target modules')
    count = 0
    with safe_open(folder / 'adapter_model.safetensors', framework='pt', device='cpu') as weights:
        keys = list(weights.keys())
        for key in keys:
            tensor = weights.get_tensor(key)
            if not torch.isfinite(tensor).all().item():
                raise RuntimeError(f'Nonfinite adapter tensor: {key}')
            count += tensor.numel()
    if len(keys) != 96 or count != 786432:
        raise RuntimeError(f'Unexpected adapter size: {len(keys)} tensors, {count} parameters')
    return {'tensors':len(keys), 'parameters':count, 'all_finite':True}


def download(run_name):
    """Capture a consistent best-adapter snapshot, retrying if training changes the checkpoint during download."""
    if not run_name or not all(c.isalnum() or c in '-_' for c in run_name):
        raise ValueError('Invalid run name')
    root = ROOT / 'trained_models' / 'parakeet_ultra' / run_name
    root.mkdir(parents=True, exist_ok=True)
    remote = f'main/finetuning_runs/{run_name}'

    def fetch(name, target):
        """Download a nonempty remote snapshot member into the current consistency-check staging directory."""
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(MODAL), 'volume', 'get', '--force', VOLUME,
                        f'{remote}/{name}', str(target)], check=True)
        if not target.is_file() or not target.stat().st_size:
            raise RuntimeError(f'Empty download: {name}')

    for attempt in range(5):
        with tempfile.TemporaryDirectory(prefix='.snapshot-', dir=root) as temporary:
            staging = Path(temporary)
            fetch('train_log.jsonl', staging / 'before.jsonl')
            before = best_record(staging / 'before.jsonl')
            fetch('best_adapter/adapter_config.json', staging / 'adapter/adapter_config.json')
            fetch('best_adapter/adapter_model.safetensors', staging / 'adapter/adapter_model.safetensors')
            fetch('train_log.jsonl', staging / 'train_log.jsonl')
            after = best_record(staging / 'train_log.jsonl')
            fetch('best_adapter/adapter_model.safetensors', staging / 'after.safetensors')
            # The read-only downloads may cross a training save. Retry rather than
            # giving one step's name to another step's weights.
            if before['step'] != after['step'] or sha256(staging / 'after.safetensors') != sha256(staging / 'adapter/adapter_model.safetensors'):
                print(f'Best adapter changed during capture; retry {attempt+1}', flush=True)
                continue
            fetch('config.json', staging / 'run_config.json')
            verification = verify_adapter(staging / 'adapter')
            target = root / f"step_{after['step']:06d}"
            base = ROOT / 'parakeet-ultra'
            files = ['config.json', 'tokenizer.json', 'model.safetensors']
            snapshot = {'run_name':run_name, 'step':after['step'],
                        'selection':'lowest heldout Train validation loss, not lowest Dev WER',
                        'validation_loss':after['validation_loss'],
                        'captured_utc':datetime.now(timezone.utc).isoformat(),
                        'volume':VOLUME, 'remote_directory':remote,
                        'adapter_directory':str(target / 'adapter'),
                        'base_directory':str(base), 'verification':verification,
                        'base_sha256':{name:sha256(base / name) for name in files},
                        'adapter_sha256':{name:sha256(staging / 'adapter' / name)
                                          for name in ('adapter_config.json', 'adapter_model.safetensors')}}
            (staging / 'snapshot.json').write_text(json.dumps(snapshot, indent=2)+'\n')
            (staging / 'before.jsonl').unlink()
            (staging / 'after.safetensors').unlink()
            if target.exists():
                previous = json.loads((target / 'snapshot.json').read_text())
                if previous['adapter_sha256'] != snapshot['adapter_sha256']:
                    raise RuntimeError('An existing step snapshot has different weights')
            else:
                staging.rename(target)
            pointer = ROOT / 'local_parakeet_dev' / 'snapshot_path.json'
            pointer.parent.mkdir(exist_ok=True)
            pending = pointer.with_suffix('.next.json')
            pending.write_text(json.dumps({'snapshot':str(target / 'snapshot.json')}, indent=2)+'\n')
            os.replace(pending, pointer)
            print(json.dumps({'snapshot':str(target / 'snapshot.json'), **verification}, indent=2))
            return target
    raise RuntimeError('Could not capture a stable adapter after five attempts')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', default='lora_l40s_b32_parallel')
    download(parser.parse_args().run_name)
