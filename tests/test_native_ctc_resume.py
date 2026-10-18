"""Recovery preserves the next optimizer, random, scheduler and data step."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import random

import numpy as np
import pytest
import torch
from torch import nn


PATH = Path(__file__).resolve().parents[1] / 'scripts/training/pretrained_ctc_5m_worker.py'
SPEC = importlib.util.spec_from_file_location('native_resume_worker', PATH)
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


def model_and_optimizer():
    model = nn.Sequential(nn.Linear(4, 8), nn.Dropout(.25), nn.Linear(8, 3))
    return model, torch.optim.AdamW(model.parameters(), lr=.001)


def random_update(model, optimizer, step):
    # All three host RNGs affect the actual next loss and optimizer update.
    inputs = torch.randn(5, 4) * (random.random() + float(np.random.random()))
    target = torch.randn(5, 3)
    for group in optimizer.param_groups:
        group['lr'] = .001 * (1. - step / 20)
    optimizer.zero_grad(set_to_none=True)
    loss = (model(inputs) - target).square().mean()
    loss.backward()
    optimizer.step()
    return loss.detach().clone()


def plan():
    return {'start_step': 0, 'max_updates': 20, 'peak_lr': .001, 'warmup': 2,
            'floor': .00005, 'start_epoch': 0, 'start_epoch_cursor': 0,
            'batches_sha256': 'unused-in-optimizer-test'}


def test_cpu_recovery_matches_the_exact_next_training_update(tmp_path):
    random.seed(77)
    np.random.seed(77)
    torch.manual_seed(77)
    model, optimizer = model_and_optimizer()
    for step in range(3):
        random_update(model, optimizer, step)
    checkpoint = worker.save_recovery(tmp_path, model, optimizer, 3, 1, 1, 'a' * 64,
                                      plan(), 'allocation_one')
    before = checkpoint.read_bytes()
    expected_loss = random_update(model, optimizer, 3)
    expected_model = copy.deepcopy(model.state_dict())
    expected_optimizer = copy.deepcopy(optimizer.state_dict())
    recovered = worker.validate_resume(tmp_path, 'a' * 64)
    restored, restored_optimizer = model_and_optimizer()
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    worker.load_resume_state(restored, restored_optimizer, recovered)
    actual_loss = random_update(restored, restored_optimizer, 3)
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    for name, value in restored.state_dict().items():
        torch.testing.assert_close(value, expected_model[name], rtol=0, atol=0)
    for index, state in restored_optimizer.state_dict()['state'].items():
        for name, value in state.items():
            torch.testing.assert_close(value, expected_optimizer['state'][index][name], rtol=0, atol=0)
    assert recovered['scheduler']['completed_updates'] == 3
    assert recovered['epoch'] == 1 and recovered['epoch_cursor'] == 1
    assert checkpoint.read_bytes() == before
    with pytest.raises(ValueError, match='Immutable'):
        worker.save_recovery(tmp_path, restored, restored_optimizer, 3, 1, 1,
                             'a' * 64, plan(), 'allocation_one')


def test_recovery_rejects_changed_source_and_scheduler_identity(tmp_path):
    model, optimizer = model_and_optimizer()
    random_update(model, optimizer, 0)
    target = worker.save_recovery(tmp_path, model, optimizer, 1, 0, 1, 'a' * 64,
                                  plan(), 'original')
    with pytest.raises(ValueError, match='source/config'):
        worker.validate_resume(tmp_path, 'b' * 64)
    saved = torch.load(target, weights_only=False)
    saved['scheduler']['warmup'] += 1
    torch.save(saved, target)
    reference = worker.read_json(tmp_path / 'latest.json')
    reference['sha256'] = worker.sha(target)
    worker.write_json(tmp_path / 'latest.json', reference)
    with pytest.raises(ValueError, match='scheduler'):
        worker.validate_resume(tmp_path, 'a' * 64)


def test_deterministic_next_epoch_cursor_is_verified_against_the_original_plan():
    class Planner:
        @staticmethod
        def update_plan(rows, seed, **policy):
            return [[[0]], [[1]], [[2]]]

    batches = worker._batches([{}, {}, {}], Planner(), {}, 2, 1)
    fixed = {'start_step': 10, 'max_updates': 5, 'start_epoch': 2,
             'start_epoch_cursor': 1,
             'batches_sha256': hashlib.sha256(json.dumps(batches[:5]).encode()).hexdigest()}
    saved = {'plan': fixed, 'step': 13, 'epoch': 3, 'epoch_cursor': 1}
    worker.validate_data_cursor(saved, [{}, {}, {}], Planner(), {})
    saved['epoch_cursor'] = 2
    with pytest.raises(ValueError, match='epoch cursor'):
        worker.validate_data_cursor(saved, [{}, {}, {}], Planner(), {})
