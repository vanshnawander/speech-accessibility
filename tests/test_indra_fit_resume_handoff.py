"""Interrupted evaluation repair is opt-in and preserves exact training state."""
from contextlib import contextmanager
from dataclasses import asdict
import copy
import json
from pathlib import Path
import random
import time

import numpy as np
import pytest
import torch

from scripts.training import indra_fit_resume_handoff as repair
from scripts.training.indra_ctc import IndraCTC
from scripts.training.indra_ctc_feature_kd import load_recovery


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def metrics(wer):
    return {'wer': wer, 'cer': wer / 2, 'records': 500, 'empty': 0}


@pytest.fixture
def branch(tmp_path):
    root = tmp_path / 'indra_ctc_1m_fit_v2'
    folder = root / 'training'
    folder.mkdir(parents=True)
    (root / 'source_snapshot').mkdir()
    (root / 'source_snapshot/worker.py').write_text('# frozen training identity\n')
    (root / 'data').mkdir()
    (root / 'data/train.jsonl').write_text('{"id":"training-record"}\n')
    (root / 'data/audit.json').write_text('{"records":1}\n')
    config = {'version': 2, 'kd_weight': 0., 'training_dropout': 0., 'specaugment': False,
              'deployment_parameters': 1_062_215, 'joint_max_steps': 60000,
              'source_sha256': {'worker.py': repair.sha(root / 'source_snapshot/worker.py')},
              'train_sha256': repair.sha(root / 'data/train.jsonl'),
              'audit_sha256': repair.sha(root / 'data/audit.json'),
              'batch_plan': {'batches_sha256': 'full-corpus-plan', 'epoch_batches': [2000] * 30},
              'student_lr': .0003, 'candidate_interval': 1000,
              'scheduler': {'name': 'linear warmup then cosine', 'warmup': 100,
                            'floor_fraction': .1, 'planned_joint_steps': 60000}}
    torch.manual_seed(32)
    model = IndraCTC()
    deployment = {'model': model.state_dict(), 'config': asdict(model.config)}
    torch.save(deployment, folder / 'selected.pt')
    torch.save(deployment, folder / 'baseline_reference.pt')
    selected_sha = repair.sha(folder / 'selected.pt')
    # Use exact selected bytes as an immutable selected candidate.
    (folder / 'candidate_0001000.pt').write_bytes((folder / 'selected.pt').read_bytes())
    config['small_checkpoint_sha256'] = repair.sha(folder / 'baseline_reference.pt')
    write(folder / 'config.json', config)
    config_sha = repair.sha(folder / 'config.json')
    write(folder / 'candidate_0001000.json', {'step': 1000, 'quick_dev': metrics(.6),
          'sha256': selected_sha, 'config_sha256': config_sha})
    write(folder / 'best.json', {'step': 1000, 'quick_dev': metrics(.6), 'weights_sha256': selected_sha})
    write(folder / 'export.json', {'promoted': True, 'config_sha256': config_sha, 'selected_sha256': selected_sha,
          'step': 1000, 'best_quick_wer': .6, 'selected_metrics': metrics(.6)})
    optimizer = torch.optim.AdamW(model.parameters(), lr=repair._lr(750, config), betas=(.9, .98), weight_decay=.001)
    for parameter in model.parameters():
        optimizer.state[parameter] = {'step': torch.tensor(750.), 'exp_avg': torch.zeros_like(parameter),
                                      'exp_avg_sq': torch.ones_like(parameter) * .002}
    saved = {'student': deployment, 'optimizer': optimizer.state_dict(), 'projection': None,
             'cursor': 750, 'step': 750, 'epoch': 0, 'batch_cursor': 750, 'best': .7,
             'config_sha256': config_sha, 'batch_plan_sha256': config['batch_plan']['batches_sha256'],
             'scheduler': {'identity': config['scheduler'], 'last_step': 750, 'next_lr': repair._lr(751, config)},
             'resumable': True, 'python_rng': random.Random(41).getstate(),
             'numpy_rng': np.random.RandomState(42).get_state(), 'torch_rng': torch.get_rng_state(),
             'cuda_rng': [torch.get_rng_state().clone()]}
    recovery = folder / 'recovery_step_0000750.pt'
    torch.save(saved, recovery)
    write(folder / 'recovery_latest.json', {'path': recovery.name, 'sha256': repair.sha(recovery),
          'step': 750, 'epoch': 0, 'batch_cursor': 750, 'resumable': True})
    write(folder / 'allocations/first.json', {'allocation': 'first', 'deadline_unix': time.time() - 100})
    return root


def proof(plan):
    return {'version': 1, 'observed_at_unix': time.time(), 'root': plan['root'],
            'config_sha256': plan['config_sha256'], 'claims_dict': repair.CLAIMS_DICT,
            'active_key': repair.ACTIVE_KEY, 'allocation_ids': plan['allocation_ids'],
            'source': 'Modal read-only app and Dict state', 'active_allocation': None,
            'controllers': [{'app_id': 'ap-example', 'state': 'stopped'}], 'active_gpu_tasks': 0}


@contextmanager
def guard(_proof, _plan):
    yield lambda: None


def apply(root, plan=None, **kwargs):
    plan = repair.inspect_handoff(root) if plan is None else plan
    return repair.apply_handoff(root, plan['plan_sha256'], proof(plan),
                                controllers_stopped=True, guard_factory=guard, **kwargs)


def files(root):
    return {str(path.relative_to(root)): repair.sha(path) for path in root.rglob('*') if path.is_file()}


def test_dry_run_is_read_only_and_identifies_both_crash_windows(branch):
    before = files(branch)
    plan = repair.inspect_handoff(branch)
    assert plan['repair_best_tracker'] and plan['old_best'] == .7 and plan['verified_best'] == .6
    assert plan['archive_candidates'][0]['source'] == 'candidate_0001000.pt'
    assert plan['handoff_checkpoint'].startswith('recovery_step_0000750_handoff_')
    assert plan['handoff_checkpoint'].endswith('_0000750.pt')
    assert files(branch) == before


def test_apply_preserves_old_bytes_and_all_state_except_best_and_loads_in_frozen_worker(branch):
    folder = branch / 'training'
    before = files(branch)
    plan = repair.inspect_handoff(branch)
    old = torch.load(folder / plan['recovery'], weights_only=False)
    result = apply(branch, plan)
    assert result['applied']
    assert repair.sha(folder / plan['recovery']) == before['training/' + plan['recovery']]
    for name in ('training/config.json', 'training/selected.pt', 'training/best.json', 'training/export.json',
                 'source_snapshot/worker.py', 'data/train.jsonl'):
        assert repair.sha(branch / name) == before[name]
    archive = plan['archive_candidates'][0]
    assert not (folder / archive['source']).exists()
    assert repair.sha(folder / archive['target']) == archive['sha256']
    assert repair.sha((folder / archive['target']).with_suffix('.json')) == archive['metadata_sha256']
    new = torch.load(folder / result['new_recovery'], weights_only=False)
    assert set(new) == set(old) and new['best'] == .6
    assert repair._digest({k: v for k, v in old.items() if k != 'best'}) == repair._digest({k: v for k, v in new.items() if k != 'best'})
    model = IndraCTC()
    optimizer = torch.optim.AdamW(model.parameters())
    config = repair.read_json(folder / 'config.json')
    cursor, best, recovered = load_recovery(folder, model, optimizer, plan['config_sha256'], config, np)
    assert cursor == 750 and best == .6
    assert repair._digest(recovered) == repair._digest(new)
    assert not repair.inspect_handoff(branch)['changes_required']
    assert apply(branch)['applied'] is False


def test_recovery_only_repairs_candidate_collision_without_changing_training_checkpoint(branch):
    folder = branch / 'training'
    source = folder / 'recovery_step_0000750.pt'
    saved = torch.load(source, weights_only=False)
    saved['best'] = .6
    torch.save(saved, source)
    pointer = repair.read_json(folder / 'recovery_latest.json')
    pointer['sha256'] = repair.sha(source)
    write(folder / 'recovery_latest.json', pointer)
    checksum = repair.sha(source)
    result = apply(branch)
    assert result['old_recovery'] == result['new_recovery'] == source.name
    assert repair.sha(source) == checksum
    assert not repair.inspect_handoff(branch)['changes_required']


@pytest.mark.parametrize('change', ['checksum', 'source', 'data', 'selection_metrics', 'optimizer', 'rng', 'scheduler'])
def test_corrupt_or_unproven_identity_fails_closed(branch, change):
    folder = branch / 'training'
    if change == 'checksum':
        pointer = repair.read_json(folder / 'recovery_latest.json')
        pointer['sha256'] = '0' * 64
        write(folder / 'recovery_latest.json', pointer)
    elif change == 'source':
        (branch / 'source_snapshot/worker.py').write_text('# changed\n')
    elif change == 'data':
        (branch / 'data/train.jsonl').write_text('changed\n')
    elif change == 'selection_metrics':
        selected = repair.read_json(folder / 'best.json')
        selected['quick_dev']['wer'] = .5
        write(folder / 'best.json', selected)
    else:
        path = folder / 'recovery_step_0000750.pt'
        saved = torch.load(path, weights_only=False)
        if change == 'optimizer':
            saved['optimizer']['state'].pop(next(iter(saved['optimizer']['state'])))
        elif change == 'rng':
            saved['python_rng'] = None
        else:
            saved['scheduler']['last_step'] = 749
        torch.save(saved, path)
        pointer = repair.read_json(folder / 'recovery_latest.json')
        pointer['sha256'] = repair.sha(path)
        write(folder / 'recovery_latest.json', pointer)
    before = files(branch)
    with pytest.raises((ValueError, TypeError)):
        repair.inspect_handoff(branch)
    assert files(branch) == before


@pytest.mark.parametrize('change', ['stale', 'running_controller', 'gpu_task', 'active', 'wrong_branch', 'wrong_history'])
def test_apply_requires_fresh_stopped_controller_and_inactive_allocation_proof(branch, change):
    plan = repair.inspect_handoff(branch)
    evidence = proof(plan)
    if change == 'stale':
        evidence['observed_at_unix'] -= 61
    elif change == 'running_controller':
        evidence['controllers'][0]['state'] = 'detached'
    elif change == 'gpu_task':
        evidence['active_gpu_tasks'] = 1
    elif change == 'active':
        evidence['active_allocation'] = {'allocation': 'first', 'deadline_unix': time.time() + 300}
    elif change == 'wrong_branch':
        evidence['root'] += '_other'
    else:
        evidence['allocation_ids'] = []
    before = files(branch)
    with pytest.raises(ValueError):
        repair.apply_handoff(branch, plan['plan_sha256'], evidence,
                             controllers_stopped=True, guard_factory=guard)
    assert files(branch) == before


def test_stale_plan_and_missing_explicit_confirmation_never_mutate(branch):
    plan = repair.inspect_handoff(branch)
    before = files(branch)
    with pytest.raises(ValueError, match='confirmation'):
        repair.apply_handoff(branch, plan['plan_sha256'], proof(plan), guard_factory=guard)
    with pytest.raises(ValueError, match='stale'):
        repair.apply_handoff(branch, '0' * 64, proof(plan), controllers_stopped=True, guard_factory=guard)
    assert files(branch) == before


def test_atomic_archive_never_clobbers_existing_weight_bytes(tmp_path):
    source, target = tmp_path / 'source.pt', tmp_path / 'target.pt'
    source.write_bytes(b'original')
    target.write_bytes(b'existing')
    with pytest.raises(FileExistsError):
        repair._rename_no_replace(source, target)
    assert source.read_bytes() == b'original' and target.read_bytes() == b'existing'


def test_interrupted_archive_weight_rename_is_resumable(branch):
    folder = branch / 'training'
    plan = repair.inspect_handoff(branch)
    archive = plan['archive_candidates'][0]
    (folder / archive['source']).rename(folder / archive['target'])
    retry_plan = repair.inspect_handoff(branch)
    assert retry_plan['archive_candidates'][0]['source'] is None
    assert apply(branch, retry_plan)['applied']
    assert (folder / archive['target']).with_suffix('.json').is_file()
    assert not repair.inspect_handoff(branch)['changes_required']


def test_complete_handoff_with_unpublished_pointer_is_repaired_without_second_weight_generation(branch):
    folder = branch / 'training'
    old_pointer = repair.read_json(folder / 'recovery_latest.json')
    result = apply(branch)
    write(folder / 'recovery_latest.json', old_pointer)
    plan = repair.inspect_handoff(branch)
    assert plan['pointer_needs_update'] and not plan['repair_best_tracker']
    result2 = apply(branch, plan)
    assert result2['new_recovery'] == result['new_recovery']
    assert len(list(folder.glob('recovery_step_*.pt'))) == 2


def test_modal_guard_claims_exclusion_and_releases_only_its_token(branch, monkeypatch):
    import sys
    import types
    class Claims(dict):
        def put(self, key, value, skip_if_exists=False):
            if skip_if_exists and key in self:
                return False
            self[key] = value
            return True
    claims = Claims()
    fake = types.SimpleNamespace(Dict=types.SimpleNamespace(from_name=lambda *a, **kw: claims))
    monkeypatch.setitem(sys.modules, 'modal', fake)
    plan = repair.inspect_handoff(branch)
    with repair.modal_guard(proof(plan), plan) as check:
        check()
        assert claims[repair.ACTIVE_KEY]['purpose'].startswith('CPU')
        claims[repair.ACTIVE_KEY] = {'allocation': 'different-owner'}
        with pytest.raises(RuntimeError, match='no longer owns'):
            check()
    assert claims[repair.ACTIVE_KEY]['allocation'] == 'different-owner'
    with pytest.raises(RuntimeError, match='Release the expired'):
        with repair.modal_guard(proof(plan), plan):
            pass
