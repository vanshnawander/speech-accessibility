"""Manifest-driven removal of obsolete Modal artifacts; never launches a GPU."""
import hashlib
import json
from pathlib import Path
import time

import modal

app = modal.App('sapc2-storage-curation-20261019')
runs = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)
image = modal.Image.debian_slim(python_version='3.12')
PILOTS = ('experiments/parakeet_ultra_refinement_v1/pilots/',
          'experiments/moonshine_refinement_v1/pilots/')


@app.function(image=image, cpu=1, memory=512, timeout=1800, retries=0,
              volumes={'/runs': runs}, max_containers=1)
def prune_pilots(plan):
    runs.reload()
    if plan['name'] != 'phase1_obsolete_pilot_binaries' or plan['volume'] != 'sapc2-training-runs':
        raise ValueError('Unexpected deletion plan')
    protected = set(plan['protected_export_sources'])
    root = Path('/runs')
    for path in (
        'experiments/parakeet_ultra_refinement_v1/training/full_fit_fp32_v3/soap/dev_step_022000/model.safetensors',
        'experiments/parakeet_ultra_refinement_v1/training/full_fit_fp32_v3/soap/trainer.pt',
        'experiments/moonshine_refinement_v1/training/full_fit_v2/adamw/dev_step_006000/model.safetensors',
        'experiments/moonshine_refinement_v1/training/full_fit_v2/adamw/trainer.pt',
    ):
        if not (root / path).is_file() or (root / path).stat().st_size < 1_000_000:
            raise RuntimeError('Main checkpoint protection failed: ' + path)
    files = []
    aliases = []
    for row in plan['files']:
        relative = row['path']
        path = root / relative
        if (not relative.startswith(PILOTS) or relative in protected
                or path.suffix not in ('.pt', '.safetensors', '.bin', '.nemo')
                or not path.is_relative_to(root) or '..' in Path(relative).parts):
            raise ValueError('Deletion guard rejected ' + relative)
        if path.is_symlink() or path.resolve() != root.resolve() / relative:
            aliases.append(relative)
            continue
        if path.exists() and (not path.is_file() or path.stat().st_size != row['size']):
            raise RuntimeError('Source changed since inventory: ' + relative)
        if path.exists() and row.get('expected_sha256'):
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != row['expected_sha256']:
                    raise RuntimeError('Verified duplicate hash differs: ' + relative)
        files.append((path, row))
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    audit = root / 'storage_cleanup_20261019'
    audit.mkdir(exist_ok=True)
    (audit / 'phase1_plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    report = {'plan_sha256': digest, 'started_unix': time.time(),
              'state': 'deleting', 'deleted': [], 'already_absent': [],
              'skipped_symbolic_aliases': aliases}
    def save():
        report['deleted_bytes'] = sum(r['size'] for r in report['deleted'])
        tmp = audit / 'phase1_receipt.json.next'
        tmp.write_text(json.dumps(report, indent=2) + '\n')
        tmp.replace(audit / 'phase1_receipt.json')
        runs.commit()
    save()
    for index, (path, row) in enumerate(files):
        if path.exists():
            path.unlink()
            report['deleted'].append(row)
        else:
            report['already_absent'].append(row)
        if (index + 1) % 10 == 0:
            save()
            print(json.dumps({'deleted_files': len(report['deleted']),
                              'deleted_gb': report['deleted_bytes'] / 1e9}), flush=True)
    report.update(state='complete', finished_unix=time.time())
    save()
    return report


@app.function(image=image, cpu=1, memory=1024, timeout=3600, retries=0,
              volumes={'/runs': runs}, max_containers=1)
def prune_curated(plan):
    """Delete explicit obsolete binaries after the named final backup receipts exist."""
    runs.reload()
    root = Path('/runs')
    allowed = ('hf_backups/', 'experiments/cohere_transcribe_20261012_v1/training/',
               'experiments/compact_ctc_20261016_v1/',
               'experiments/moonshine_tiny_20261016_v1/',
               'experiments/moonshine_refinement_v1/',
               'experiments/moonshine_streaming_medium_full_b96_prefetch_v3/',
               'experiments/parakeet_ultra_refinement_v1/',
               'experiments/parakeet_ultra_full_from_merged_v2/',
               'experiments/cohere_lora_20261014_v1/', 'exports/',
               'model_candidates/qwen3_asr_1_7b/')
    protected = set(plan['protected_sources'])
    for group, commit in plan['required_curation_commits'].items():
        report = json.loads((root / 'storage_cleanup_20261019/curation' / (group + '.json')).read_text())
        if (report['state'] != 'verified' or report['commit'] != commit
                or not report['private'] or not report['files']):
            raise RuntimeError('Missing final HF backup proof: ' + group)
    if not plan['cohere_backup']['state'] == 'verified' or not plan['cohere_backup']['private']:
        raise RuntimeError('Cohere backup verification required')
    files, aliases = [], []
    for row in plan['files']:
        relative = row['path']; path = root / relative
        if (not relative.startswith(allowed) or relative in protected
                or '..' in Path(relative).parts
                or any(p in ('data', 'features_batched', 'source_snapshot') for p in Path(relative).parts)
                or path.suffix not in ('.pt', '.pth', '.safetensors', '.bin', '.nemo', '.onnx', '.npz', '.zip', '.tar')):
            raise ValueError('Deletion guard rejected ' + relative)
        if path.is_symlink() or path.resolve() != root.resolve() / relative:
            aliases.append(relative); continue
        if path.exists() and (not path.is_file() or path.stat().st_size != row['size']):
            raise RuntimeError('Source changed since inventory: ' + relative)
        if path.exists() and row.get('expected_sha256'):
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != row['expected_sha256']:
                    raise RuntimeError('Verified duplicate hash differs: ' + relative)
        files.append((path, row))
    audit = root / 'storage_cleanup_20261019'; audit.mkdir(exist_ok=True)
    name = plan['name']
    if not name.startswith('phase') or '/' in name:
        raise ValueError('Unexpected audit name')
    (audit / (name + '_plan.json')).write_text(json.dumps(plan, indent=2) + '\n')
    report = {'state': 'deleting', 'name': name, 'started_unix': time.time(),
              'deleted': [], 'already_absent': [], 'skipped_symbolic_aliases': aliases,
              'plan_sha256': hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()}
    def save():
        report['deleted_bytes'] = sum(r['size'] for r in report['deleted'])
        tmp = audit / (name + '_receipt.json.next')
        tmp.write_text(json.dumps(report, indent=2) + '\n')
        tmp.replace(audit / (name + '_receipt.json')); runs.commit()
    save()
    for index, (path, row) in enumerate(files):
        if path.exists():
            path.unlink(); report['deleted'].append(row)
        else:
            report['already_absent'].append(row)
        if (index + 1) % 100 == 0:
            save()
            print(json.dumps({'deleted_files': len(report['deleted']),
                              'deleted_gb': report['deleted_bytes'] / 1e9}), flush=True)
    report.update(state='complete', finished_unix=time.time()); save()
    return report


@app.local_entrypoint()
def main(plan_path: str = 'artifacts/storage_cleanup_20261019/phase1_plan.json'):
    plan = json.loads(Path(plan_path).read_text())
    report = prune_pilots.remote(plan) if plan['name'] == 'phase1_obsolete_pilot_binaries' else prune_curated.remote(plan)
    output = Path(plan_path).with_name(plan['name'] + '_receipt.json' if plan['name'] != 'phase1_obsolete_pilot_binaries' else 'phase1_receipt.json')
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('deleted', 'already_absent', 'skipped_symbolic_aliases')}, indent=2))
