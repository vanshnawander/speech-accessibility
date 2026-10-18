"""CPU-only, opt-in repair of an interrupted 1M fit-v2 evaluation.

Default execution is a read-only dry run. No training worker or recipe is edited.
See docs/guides/INDRA_FIT_RESUME_HANDOFF.md for the required external Modal proof.
"""
from contextlib import contextmanager
import argparse
import copy
import ctypes
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import time
import uuid

import numpy as np
import torch


CLAIMS_DICT = 'sapc2-indra-ctc-1m-fit-v2-claims'
ACTIVE_KEY = '__active_allocation__'
DEFAULT_ROOT = Path('/runs/experiments/compact_ctc_20261016_v1/indra_ctc_1m_fit_v2')
RECOVERY = re.compile(r'recovery_step_(\d{7})(?:_handoff_[a-f0-9]{16}_(\d{7}))?\.pt')
CANDIDATE = re.compile(r'candidate_(\d{7})\.pt')
TERMINAL = {'stopped', 'finished'}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _digest(value):
    """Stable logical state hash, including tensor dtypes, shapes and exact bytes."""
    digest = hashlib.sha256()

    def add(item):
        if isinstance(item, torch.Tensor):
            if item.device.type != 'cpu' or item.layout != torch.strided:
                raise ValueError('Handoff state must contain ordinary CPU tensors')
            digest.update(b'tensor' + str(item.dtype).encode() + _canonical(list(item.shape)))
            digest.update(item.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            digest.update(b'ndarray' + item.dtype.str.encode() + _canonical(list(item.shape)))
            digest.update(np.ascontiguousarray(item).tobytes())
        elif isinstance(item, dict):
            digest.update(b'dict')
            for key in sorted(item, key=lambda key: (type(key).__name__, repr(key))):
                add(key)
                add(item[key])
            if hasattr(item, '_metadata'):
                add(item._metadata)
            digest.update(b'enddict')
        elif isinstance(item, (list, tuple)):
            digest.update(type(item).__name__.encode() + str(len(item)).encode())
            for child in item:
                add(child)
        elif isinstance(item, np.generic):
            add(item.item())
        elif isinstance(item, float):
            digest.update(b'float' + struct.pack('>d', item))
        elif item is None or isinstance(item, (str, int, bool)):
            digest.update(type(item).__name__.encode() + _canonical(item))
        elif isinstance(item, bytes):
            digest.update(b'bytes' + str(len(item)).encode() + b':' + item)
        else:
            raise ValueError(f'Unsupported checkpoint value: {type(item).__name__}')
    add(value)
    return digest.hexdigest()


def _safe_file(folder, name):
    if not isinstance(name, str) or Path(name).name != name:
        raise ValueError('Expected a single safe checkpoint filename')
    path = folder / name
    if path.is_symlink() or not path.is_file() or path.resolve().parent != folder.resolve():
        raise ValueError(f'Missing, linked or unsafe artifact: {path}')
    return path


def _probability(value, name):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'Invalid {name}')
    return float(value)


def _metrics(value):
    if not isinstance(value, dict):
        raise ValueError('Missing verified evaluation metrics')
    _probability(value.get('wer'), 'WER')
    _probability(value.get('cer'), 'CER')
    if value.get('records') != 500:
        raise ValueError('Selection must retain the pinned Dev500 metric scope')
    return value


def _assert_finite(value):
    if isinstance(value, torch.Tensor) and (value.is_floating_point() or value.is_complex()):
        if not torch.isfinite(value).all():
            raise ValueError('Nonfinite model or optimizer state')
    elif isinstance(value, dict):
        for child in value.values():
            _assert_finite(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            _assert_finite(child)


def _position(cursor, counts):
    for epoch, count in enumerate(counts):
        if cursor < count:
            return epoch, cursor
        cursor -= count
    if cursor == 0:
        return len(counts), 0
    raise ValueError('Recovery exceeds its immutable data plan')


def _lr(step, config):
    schedule = config['scheduler']
    if step <= schedule['warmup']:
        return config['student_lr'] * step / schedule['warmup']
    fraction = min(1., (step - schedule['warmup']) / (schedule['planned_joint_steps'] - schedule['warmup']))
    return config['student_lr'] * (schedule['floor_fraction'] + (1 - schedule['floor_fraction']) * (1 + math.cos(math.pi * fraction)) / 2)


def _validate_payload(saved, config, config_sha):
    required = {'student', 'optimizer', 'projection', 'cursor', 'step', 'epoch', 'batch_cursor',
                'best', 'config_sha256', 'batch_plan_sha256', 'scheduler', 'resumable',
                'torch_rng', 'cuda_rng', 'python_rng', 'numpy_rng'}
    if not isinstance(saved, dict) or not required.issubset(saved):
        raise ValueError('Recovery lacks complete model/optimizer/RNG/cursor state')
    step = saved['step']
    if type(step) is not int or not 0 <= step <= config['joint_max_steps'] or saved['cursor'] != step:
        raise ValueError('Invalid recovery step/cursor')
    if (saved['config_sha256'] != config_sha or saved['batch_plan_sha256'] != config['batch_plan']['batches_sha256']
            or saved['resumable'] is not True or saved['projection'] is not None):
        raise ValueError('Recovery configuration or objective identity differs')
    if (saved['epoch'], saved['batch_cursor']) != _position(step, config['batch_plan']['epoch_batches']):
        raise ValueError('Recovery epoch/batch cursor differs')
    expected_scheduler = {'identity': config['scheduler'], 'last_step': step, 'next_lr': _lr(step + 1, config)}
    if saved['scheduler'] != expected_scheduler:
        raise ValueError('Recovery scheduler identity/position differs')
    _probability(saved['best'], 'recovery best WER')
    random.Random().setstate(saved['python_rng'])
    np.random.RandomState().set_state(saved['numpy_rng'])
    torch.Generator(device='cpu').set_state(saved['torch_rng'])
    if not isinstance(saved['cuda_rng'], list) or not saved['cuda_rng']:
        raise ValueError('Recovery lacks CUDA RNG state')
    for state in saved['cuda_rng']:
        if not isinstance(state, torch.Tensor) or state.dtype != torch.uint8 or state.ndim != 1 or not state.numel():
            raise ValueError('Invalid CUDA RNG state')
    try:
        from .indra_ctc import Config, IndraCTC
    except ImportError:
        from indra_ctc import Config, IndraCTC
    with torch.random.fork_rng(devices=[]):
        model = IndraCTC(Config(**saved['student']['config']))
    if sum(p.numel() for p in model.parameters()) != 1_062_215 or model.config.classes != 39:
        raise ValueError('Recovery changed the audited 1M deployment architecture')
    model.load_state_dict(saved['student']['model'], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['student_lr'], betas=(.9, .98), weight_decay=.001)
    optimizer.load_state_dict(saved['optimizer'])
    if len(optimizer.param_groups) != 1 or (step > 0 and len(optimizer.state) != len(list(model.parameters()))):
        raise ValueError('Incomplete optimizer parameter state')
    group = optimizer.param_groups[0]
    expected_lr = _lr(step, config) if step else config['student_lr']
    if (tuple(group['betas']) != (.9, .98) or group['weight_decay'] != .001
            or not math.isclose(group['lr'], expected_lr, rel_tol=1e-12, abs_tol=1e-15)):
        raise ValueError('Optimizer recipe/LR differs from the fixed schedule')
    for parameter, state in optimizer.state.items():
        if (set(state) != {'step', 'exp_avg', 'exp_avg_sq'} or state['exp_avg'].shape != parameter.shape
                or state['exp_avg_sq'].shape != parameter.shape or float(state['step']) != step):
            raise ValueError('Optimizer moments/step differ from the complete recovery')
    _assert_finite(saved['student'])
    _assert_finite(saved['optimizer'])
    return step


def _selected(folder, config, config_sha, saved):
    exported = read_json(_safe_file(folder, 'export.json'))
    selected = _safe_file(folder, 'selected.pt')
    selected_sha = sha(selected)
    if exported.get('config_sha256') != config_sha or exported.get('selected_sha256') != selected_sha:
        raise ValueError('Selected checkpoint configuration/checksum differs')
    deployment = torch.load(selected, map_location='cpu', weights_only=True)
    if deployment.get('config') != saved['student']['config']:
        raise ValueError('Selected deployment architecture differs')
    if (set(deployment.get('model', {})) != set(saved['student']['model'])
            or any(deployment['model'][name].shape != value.shape for name, value in saved['student']['model'].items())):
        raise ValueError('Selected model state schema differs')
    _assert_finite(deployment)
    if exported.get('promoted') is True:
        best = read_json(_safe_file(folder, 'best.json'))
        metrics = _metrics(exported.get('selected_metrics'))
        step = exported.get('step')
        if (type(step) is not int or step <= 0 or step > config['joint_max_steps'] or step % config['candidate_interval']
                or best.get('step') != step or best.get('weights_sha256') != selected_sha
                or best.get('quick_dev') != metrics or exported.get('best_quick_wer') != metrics['wer']):
            raise ValueError('Selected best metrics/checkpoint identity differs')
        matching = []
        for path in folder.glob(f'candidate_{step:07d}*.pt'):
            if path.is_symlink():
                raise ValueError('Linked candidate is unsafe')
            if sha(path) == selected_sha:
                metadata = path.with_suffix('.json')
                if not metadata.exists() and '_interrupted_' in path.name:
                    # An earlier repair may have renamed weights and been
                    # interrupted before atomically renaming their sidecar.
                    metadata = folder / f'candidate_{step:07d}.json'
                if metadata.is_file():
                    record = read_json(metadata)
                    if (record.get('config_sha256') == config_sha and record.get('step') == step
                            and record.get('sha256') == selected_sha and record.get('quick_dev') == metrics):
                        matching.append(path)
        if not matching:
            raise ValueError('No immutable candidate and metrics prove the selected best')
        proof = {'step': step, 'sha256': selected_sha, 'metrics': metrics, 'candidate': matching[0].name}
    elif exported.get('promoted') is False:
        metrics = _metrics(exported.get('baseline_metrics'))
        baseline = _safe_file(folder, 'baseline_reference.pt')
        if (exported.get('step') != 0 or exported.get('baseline_sha256') != selected_sha
                or config['small_checkpoint_sha256'] != selected_sha or sha(baseline) != selected_sha
                or exported.get('best_quick_wer') != metrics['wer']):
            raise ValueError('Initial selected baseline identity differs')
        proof = {'step': 0, 'sha256': selected_sha, 'metrics': metrics, 'candidate': None}
    else:
        raise ValueError('Unknown selection state')
    return proof


def inspect_handoff(root=DEFAULT_ROOT):
    """Read-only validated plan. No file, checkpoint, pointer or Modal mutation."""
    if torch.cuda.is_initialized():
        raise RuntimeError('Handoff must run in a CPU-only process')
    root = Path(root).resolve()
    folder = root / 'training'
    config_path = _safe_file(folder, 'config.json')
    config, config_sha = read_json(config_path), sha(config_path)
    if (config.get('version') != 2 or config.get('kd_weight') != 0 or config.get('training_dropout') != 0
            or config.get('specaugment') is not False or config.get('deployment_parameters') != 1_062_215):
        raise ValueError('Only the frozen transcript-only 1M fit-v2 recipe is supported')
    identity = {'training/config.json': config_sha}
    for name, expected in config['source_sha256'].items():
        path = _safe_file(root / 'source_snapshot', name)
        if sha(path) != expected:
            raise ValueError('Frozen source snapshot identity differs')
        identity[str(path.relative_to(root))] = expected
    for name, expected in (('train.jsonl', config['train_sha256']), ('audit.json', config['audit_sha256'])):
        path = _safe_file(root / 'data', name)
        if sha(path) != expected:
            raise ValueError('Frozen data identity differs')
        identity[str(path.relative_to(root))] = expected
    pointer_path = _safe_file(folder, 'recovery_latest.json')
    pointer = read_json(pointer_path)
    pointed = _safe_file(folder, pointer.get('path'))
    if sha(pointed) != pointer.get('sha256'):
        raise ValueError('Recovery pointer checksum differs')
    generations = sorted(folder.glob('recovery_step_*.pt'))
    for path in generations:
        match = RECOVERY.fullmatch(path.name)
        if path.is_symlink() or not match or (match[2] is not None and match[1] != match[2]):
            raise ValueError('Recovery generation is incompatible with the frozen loader')
    if not generations or pointed not in generations:
        raise ValueError('Recovery pointer does not name a native generation')
    latest = generations[-1]
    saved = torch.load(latest, map_location='cpu', weights_only=False)
    step = _validate_payload(saved, config, config_sha)
    if int(latest.stem.rsplit('_', 1)[1]) != step:
        raise ValueError('Latest recovery filename/step differs')
    if pointed == latest and (pointer.get('step'), pointer.get('epoch'), pointer.get('batch_cursor')) != (
            step, saved['epoch'], saved['batch_cursor']):
        raise ValueError('Recovery pointer cursor differs')
    selection = _selected(folder, config, config_sha, saved)
    old_best, new_best = saved['best'], selection['metrics']['wer']
    if new_best > old_best + 1e-12 or (new_best < old_best - 1e-12 and selection['step'] <= step):
        raise ValueError('Best tracker difference is not a proven interrupted future evaluation')
    for name in ('recovery_latest.json', latest.name, pointed.name, 'selected.pt', 'export.json', 'best.json', 'baseline_reference.pt'):
        path = folder / name
        if path.is_file():
            identity['training/' + name] = sha(path)
    archives = []
    for source in sorted(folder.glob('candidate_*.pt')):
        match = CANDIDATE.fullmatch(source.name)
        if not match or int(match[1]) <= step:
            continue
        if source.is_symlink():
            raise ValueError('Linked candidate is unsafe')
        checksum = sha(source)
        metadata = source.with_suffix('.json')
        if metadata.exists():
            record = read_json(_safe_file(folder, metadata.name))
            if (record.get('step') != int(match[1]) or record.get('sha256') != checksum
                    or record.get('config_sha256') != config_sha):
                raise ValueError('Interrupted candidate metadata/checksum differs')
            _metrics(record.get('quick_dev'))
        target = folder / f'candidate_{match[1]}_interrupted_{checksum[:16]}.pt'
        if target.exists() or target.with_suffix('.json').exists():
            raise ValueError('Archive target already exists; inspect partial repair before proceeding')
        archives.append({'source': source.name, 'target': target.name, 'sha256': checksum,
                         'metadata_sha256': sha(metadata) if metadata.exists() else None})
        identity['training/' + source.name] = checksum
        if metadata.exists():
            identity['training/' + metadata.name] = sha(metadata)
    # A prior apply may have renamed weights before their metadata. Complete the
    # same safe rename instead of stranding a selected candidate's proof.
    for metadata in sorted(folder.glob('candidate_*.json')):
        match = re.fullmatch(r'candidate_(\d{7})\.json', metadata.name)
        if not match or int(match[1]) <= step or metadata.with_suffix('.pt').exists():
            continue
        record = read_json(_safe_file(folder, metadata.name))
        checksum = record.get('sha256', '')
        target = folder / f'candidate_{match[1]}_interrupted_{checksum[:16]}.pt'
        if (re.fullmatch('[a-f0-9]{64}', checksum) is None or not target.is_file() or sha(target) != checksum
                or target.with_suffix('.json').exists() or record.get('config_sha256') != config_sha
                or record.get('step') != int(match[1])):
            raise ValueError('Unexplained orphan candidate metadata; repair refused')
        _metrics(record.get('quick_dev'))
        archives.append({'source': None, 'target': target.name, 'sha256': checksum,
                         'metadata_source': metadata.name, 'metadata_sha256': sha(metadata)})
        identity['training/' + metadata.name] = sha(metadata)
        identity['training/' + target.name] = checksum
    allocations = []
    for path in sorted((folder / 'allocations').glob('*.json')):
        record = read_json(path)
        if 'allocation' in record and 'deadline_unix' in record and not path.name.endswith('_result.json'):
            allocations.append(record['allocation'])
            identity[str(path.relative_to(root))] = sha(path)
    invariant = _digest({key: value for key, value in saved.items() if key != 'best'})
    plan = {'version': 1, 'root': str(root), 'config_sha256': config_sha, 'recovery': latest.name,
            'recovery_sha256': sha(latest), 'step': step, 'epoch': saved['epoch'], 'batch_cursor': saved['batch_cursor'],
            'old_best': old_best, 'verified_best': new_best, 'selection': selection,
            'repair_best_tracker': new_best < old_best - 1e-12, 'archive_candidates': archives,
            'state_except_best_sha256': invariant, 'identity_sha256': identity, 'allocation_ids': allocations,
            'pointer_needs_update': pointed != latest}
    plan_sha = hashlib.sha256(_canonical(plan)).hexdigest()
    plan['plan_sha256'] = plan_sha
    plan['handoff_checkpoint'] = (f'recovery_step_{step:07d}_handoff_{plan_sha[:16]}_{step:07d}.pt'
                                  if plan['repair_best_tracker'] else None)
    plan['changes_required'] = bool(plan['repair_best_tracker'] or archives or plan['pointer_needs_update'])
    return plan


def validate_allocation_proof(proof, plan, now=None):
    now = time.time() if now is None else now
    observed = proof.get('observed_at_unix')
    if (proof.get('version') != 1 or not isinstance(observed, (float, int))
            or not math.isfinite(observed) or not -5 <= now - observed <= 60):
        raise ValueError('External allocation proof is missing, stale or future-dated')
    if (proof.get('root') != plan['root'] or proof.get('config_sha256') != plan['config_sha256']
            or proof.get('claims_dict') != CLAIMS_DICT or proof.get('active_key') != ACTIVE_KEY
            or sorted(proof.get('allocation_ids', [])) != sorted(plan['allocation_ids'])
            or proof.get('source') != 'Modal read-only app and Dict state'):
        raise ValueError('External proof does not cover this exact branch/config/allocation history')
    controllers = proof.get('controllers')
    if (not isinstance(controllers, list) or not controllers
            or any(not item.get('app_id') or item.get('state') not in TERMINAL for item in controllers)
            or proof.get('active_gpu_tasks') != 0):
        raise ValueError('All controllers must be explicitly stopped with zero GPU tasks')
    active = proof.get('active_allocation', 'missing')
    if active is not None:
        if (not isinstance(active, dict) or active.get('allocation') not in plan['allocation_ids']
                or not isinstance(active.get('deadline_unix'), (int, float))
                or not math.isfinite(active['deadline_unix']) or now <= active['deadline_unix'] + 60):
            raise ValueError('An active allocation has not safely expired')
    return True


@contextmanager
def modal_guard(proof, plan):
    """CPU-only claim excludes a new launcher; never steal another allocation."""
    import modal
    claims = modal.Dict.from_name(CLAIMS_DICT, create_if_missing=False)
    if claims.get(ACTIVE_KEY) is not None:
        raise RuntimeError('Release the expired branch lock with the existing release-expired action, then collect fresh proof')
    token = 'resume_handoff_' + uuid.uuid4().hex
    claim = {'allocation': token, 'config_sha256': plan['config_sha256'], 'reserved_unix': time.time(),
             'deadline_unix': time.time() + 600, 'automatic_retry': False, 'purpose': 'CPU interrupted-evaluation repair'}
    if not claims.put(ACTIVE_KEY, claim, skip_if_exists=True):
        raise RuntimeError('Another allocation acquired the branch before the repair')
    def check():
        if claims.get(ACTIVE_KEY) != claim:
            raise RuntimeError('Repair no longer owns the branch exclusion claim')
    try:
        check()
        yield check
    finally:
        if claims.get(ACTIVE_KEY) == claim:
            claims.pop(ACTIVE_KEY)


def _rename_no_replace(source, target):
    """Atomic Linux no-clobber rename; unsupported filesystems fail closed."""
    function = getattr(ctypes.CDLL(None, use_errno=True), 'renameat2', None)
    if function is None:
        raise RuntimeError('Atomic no-clobber rename is unavailable on this platform')
    function.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    function.restype = ctypes.c_int
    if function(-100, os.fsencode(source), -100, os.fsencode(target), 1) != 0:
        number = ctypes.get_errno()
        if number in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
            raise RuntimeError('Filesystem lacks atomic no-clobber rename; no unsafe fallback is used')
        raise OSError(number, os.strerror(number), str(target))


def _immutable_json(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def apply_handoff(root, expected_plan_sha256, allocation_proof, *, controllers_stopped=False,
                  guard_factory=modal_guard, commit=lambda: None):
    """Explicit repair only; the default guard checks/claims live Modal state."""
    if not controllers_stopped:
        raise ValueError('Explicit stopped-controller confirmation is required')
    plan = inspect_handoff(root)
    if plan['plan_sha256'] != expected_plan_sha256:
        raise ValueError('The reviewed dry-run plan is stale')
    validate_allocation_proof(allocation_proof, plan)
    with guard_factory(allocation_proof, plan) as check_guard:
        check_guard()
        current = inspect_handoff(root)
        if current != plan:
            raise ValueError('Branch artifacts changed while obtaining the exclusion claim')
        validate_allocation_proof(allocation_proof, plan)
        if not plan['changes_required']:
            return {'applied': False, 'reason': 'No repair is necessary', 'plan': plan}
        folder = Path(plan['root']) / 'training'
        record_path = folder / 'allocations' / f'resume_handoff_{plan["plan_sha256"][:16]}_{uuid.uuid4().hex[:8]}.json'
        record_path.parent.mkdir(exist_ok=True)
        record = {'version': 1, 'state': 'prepared', 'plan': plan, 'allocation_proof': allocation_proof,
                  'helper_sha256': sha(__file__), 'unix': time.time(), 'cpu_only': True,
                  'preserved': ['model', 'optimizer', 'RNG', 'epoch', 'batch_cursor', 'scheduler', 'configuration', 'source identity']}
        _immutable_json(record_path, record)
        commit()
        for archive in plan['archive_candidates']:
            check_guard()
            target = folder / archive['target']
            if archive['source'] is not None:
                source = folder / archive['source']
                if sha(source) != archive['sha256']:
                    raise ValueError('Candidate changed after review')
                _rename_no_replace(source, target)
            if sha(target) != archive['sha256']:
                raise ValueError('Archived checkpoint bytes differ')
            if archive['metadata_sha256'] is not None:
                metadata_name = archive.get('metadata_source') or Path(archive['source']).with_suffix('.json').name
                metadata = folder / metadata_name
                if sha(metadata) != archive['metadata_sha256']:
                    raise ValueError('Candidate metrics changed after review')
                _rename_no_replace(metadata, target.with_suffix('.json'))
        recovery_path = folder / plan['recovery']
        new_path = recovery_path
        if plan['repair_best_tracker']:
            check_guard()
            saved = torch.load(recovery_path, map_location='cpu', weights_only=False)
            updated = copy.deepcopy(saved)
            updated['best'] = plan['verified_best']
            if _digest({key: value for key, value in updated.items() if key != 'best'}) != plan['state_except_best_sha256']:
                raise ValueError('State changed beyond the verified best tracker')
            new_path = folder / plan['handoff_checkpoint']
            pending = new_path.with_suffix('.pt.next')
            with pending.open('xb') as stream:
                torch.save(updated, stream)
            restored = torch.load(pending, map_location='cpu', weights_only=False)
            if (_digest({key: value for key, value in restored.items() if key != 'best'}) != plan['state_except_best_sha256']
                    or restored['best'] != plan['verified_best']):
                raise ValueError('Serialized handoff changed training state')
            _rename_no_replace(pending, new_path)
        check_guard()
        if sha(recovery_path) != plan['recovery_sha256']:
            raise ValueError('Original immutable recovery changed')
        pointer = {'path': new_path.name, 'sha256': sha(new_path), 'step': plan['step'],
                   'epoch': plan['epoch'], 'batch_cursor': plan['batch_cursor'], 'resumable': True}
        pointer_path = folder / 'recovery_latest.json'
        pending_pointer = pointer_path.with_suffix('.json.next')
        with pending_pointer.open('x') as stream:
            json.dump(pointer, stream, indent=2)
            stream.write('\n')
        pending_pointer.replace(pointer_path)
        final = inspect_handoff(root)
        if final['changes_required'] or final['state_except_best_sha256'] != plan['state_except_best_sha256']:
            raise ValueError('Final handoff verification failed')
        result = {'applied': True, 'plan_sha256': plan['plan_sha256'], 'old_recovery': plan['recovery'],
                  'old_recovery_sha256': plan['recovery_sha256'], 'new_recovery': new_path.name,
                  'new_recovery_sha256': sha(new_path), 'state_except_best_sha256': plan['state_except_best_sha256'],
                  'old_best': plan['old_best'], 'verified_best': plan['verified_best'],
                  'archived_candidates': plan['archive_candidates'], 'cpu_only': True}
        _immutable_json(record_path.with_name(record_path.stem + '_result.json'), result)
        commit()
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--apply', action='store_true', help='Explicitly apply the reviewed plan; default is read-only')
    parser.add_argument('--plan-sha256')
    parser.add_argument('--allocation-proof', type=Path)
    parser.add_argument('--controllers-stopped', action='store_true')
    args = parser.parse_args()
    if args.apply:
        if not args.plan_sha256 or not args.allocation_proof:
            parser.error('--apply requires --plan-sha256 and --allocation-proof')
        result = apply_handoff(args.root, args.plan_sha256, read_json(args.allocation_proof),
                               controllers_stopped=args.controllers_stopped)
    else:
        result = {'dry_run': True, 'plan': inspect_handoff(args.root)}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
