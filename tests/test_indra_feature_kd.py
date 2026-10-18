"""Local checks for causal feature distillation and its deployment boundary."""

from dataclasses import asdict

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from scripts.training.indra_ctc import Config, IndraCTC
from scripts.training.indra_ctc_feature_kd import (
    _bounded_teacher_encode,
    aligned_features,
    assert_causal_timegrid,
    deployment_checkpoint,
    feature_loss,
    student_forward,
    teacher_encode,
    continuation_lr,
    plan_position,
    load_recovery,
    save_recovery,
    restore_rng,
)


class FakeEncoder(nn.Module):
    """An encoder with real trainable parameters and an explicit sample clock."""

    def __init__(self, width=12, stride=8, future_sensitive=False):
        super().__init__()
        self.projection = nn.Linear(80, width)
        self.stride = stride
        self.future_sensitive = future_sensitive
        self.att_context_size = None

    def set_default_att_context_size(self, context):
        self.att_context_size = list(context)

    def forward(self, audio_signal, length):
        features = audio_signal.transpose(1, 2)
        selected = features[:, :: self.stride]
        if self.future_sensitive:
            selected = selected + features.mean(dim=1, keepdim=True)
        encoded = self.projection(selected).transpose(1, 2)
        return encoded, (length + self.stride - 1) // self.stride


class FakeTeacher(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.encoder = FakeEncoder(**kwargs)


@pytest.fixture(autouse=True)
def deterministic_cpu():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(27)
    yield
    torch.set_num_threads(previous_threads)


def small_student():
    return IndraCTC(
        Config(width=16, expansion=24, squeeze=8, kernel=3,
               dilations=(1, 2), dropout=0.0)
    )


def assert_nonzero_finite_gradient(parameter):
    assert parameter.grad is not None
    assert torch.isfinite(parameter.grad).all()
    assert parameter.grad.abs().sum() > 0


def test_student_features_are_the_actual_prehead_features():
    student = small_student().eval()
    features = torch.randn(2, 33, 80)
    lengths = torch.tensor([33, 25])

    with torch.no_grad():
        expected_logits, expected_lengths = student(features, lengths)
        logits, output_lengths, hidden = student_forward(student, features, lengths)

    torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)
    torch.testing.assert_close(output_lengths, expected_lengths, rtol=0, atol=0)
    torch.testing.assert_close(student.head(hidden), logits, rtol=0, atol=0)
    assert hidden.shape == (2, 17, student.config.width)
    assert output_lengths.tolist() == [17, 13]
    assert len(student.output_norm._forward_hooks) == 0


def test_teacher_encoding_freezes_parameters_and_cuts_the_autograd_graph():
    teacher = FakeTeacher().train()
    features = torch.randn(2, 33, 80, requires_grad=True)
    lengths = torch.tensor([33, 25])

    encoded, output_lengths = teacher_encode(teacher, features, lengths)

    assert encoded.shape == (2, 5, 12)
    assert output_lengths.tolist() == [5, 4]
    assert not teacher.training
    assert not teacher.encoder.training
    assert all(not p.requires_grad for p in teacher.parameters())
    assert all(p.grad is None for p in teacher.parameters())
    assert not encoded.requires_grad
    assert encoded.grad_fn is None
    assert features.grad is None


def test_alignment_preserves_timestamps_for_short_and_odd_inputs():
    lengths = torch.tensor([1, 2, 7, 8, 9, 15, 16, 17, 33])
    student_lengths = (lengths + 1) // 2
    teacher_lengths = (lengths + 7) // 8
    student_h = torch.arange(17, dtype=torch.float32)[None, :, None].expand(9, -1, 3)
    teacher_h = torch.randn(9, 5, 7)

    selected, target, mask = aligned_features(
        student_h, student_lengths, teacher_h, teacher_lengths, lengths
    )

    assert selected.shape == (9, 5, 3)
    assert target.shape == teacher_h.shape
    assert mask.shape == (9, 5)
    assert mask.dtype == torch.bool
    torch.testing.assert_close(selected[0, :, 0], torch.tensor([0., 4., 8., 12., 16.]))
    torch.testing.assert_close(target, teacher_h)
    assert mask.sum(dim=1).tolist() == teacher_lengths.tolist()
    for batch, valid in enumerate(teacher_lengths.tolist()):
        assert mask[batch, :valid].all()
        assert not mask[batch, valid:].any()


@pytest.mark.parametrize("bad_grid", ["student", "teacher"])
def test_alignment_rejects_returned_lengths_that_change_the_sample_clock(bad_grid):
    lengths = torch.tensor([33, 25])
    student_lengths = (lengths + 1) // 2
    teacher_lengths = (lengths + 7) // 8
    if bad_grid == "student":
        student_lengths[1] -= 1
    else:
        teacher_lengths[1] -= 1

    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        aligned_features(torch.randn(2, 17, 4), student_lengths,
                         torch.randn(2, 5, 6), teacher_lengths, lengths)


def test_padding_cannot_change_feature_loss_or_student_gradients():
    lengths = torch.tensor([33, 9])
    student_lengths = (lengths + 1) // 2
    teacher_lengths = (lengths + 7) // 8
    student_h = torch.randn(2, 17, 4, requires_grad=True)
    teacher_h = torch.randn(2, 5, 6, requires_grad=True)
    projection = nn.Linear(4, 6)

    first_loss = feature_loss(projection, student_h, student_lengths,
                              teacher_h, teacher_lengths, lengths)
    first_loss.backward()
    first_student_gradient = student_h.grad.clone()
    first_projection_gradient = projection.weight.grad.clone()
    assert torch.isfinite(first_loss) and first_loss > 0
    assert teacher_h.grad is None

    student_h.grad = None
    projection.zero_grad(set_to_none=True)
    changed_teacher = teacher_h.detach().clone()
    changed_teacher[1, 2:] = float('nan')
    changed_teacher.requires_grad_()
    second_loss = feature_loss(projection, student_h, student_lengths,
                               changed_teacher, teacher_lengths, lengths)
    second_loss.backward()

    torch.testing.assert_close(second_loss, first_loss, rtol=0, atol=0)
    torch.testing.assert_close(student_h.grad, first_student_gradient, rtol=0, atol=0)
    torch.testing.assert_close(projection.weight.grad, first_projection_gradient, rtol=0, atol=0)
    assert changed_teacher.grad is None
    assert student_h.grad[1, student_lengths[1]:].count_nonzero() == 0


def test_teacher_microbatches_restore_record_order_and_valid_lengths():
    class ShuffledPlanner:
        @staticmethod
        def update_plan(rows, seed, **policy):
            assert len(rows) == 4
            return [[[2, 0]], [[3]], [[1]]]

    teacher = FakeTeacher()
    lengths = torch.tensor([33, 9, 25, 17])
    clean = torch.randn(4, 33, 80)
    expected, expected_lengths = teacher_encode(teacher, clean, lengths)
    actual, actual_lengths = _bounded_teacher_encode(
        teacher, clean, lengths, [{'id': str(i)} for i in range(4)], ShuffledPlanner(), {})

    torch.testing.assert_close(actual_lengths, expected_lengths)
    for index, count in enumerate(lengths.add(7).div(8, rounding_mode='floor').tolist()):
        torch.testing.assert_close(actual[index, :count], expected[index, :count])
        assert actual[index, count:].count_nonzero() == 0
    assert not actual.requires_grad


def test_matching_features_have_zero_loss():
    lengths = torch.tensor([33, 17])
    student_h = torch.randn(2, 17, 6)
    teacher_h = student_h[:, ::4].clone()
    loss = feature_loss(nn.Identity(), student_h, (lengths + 1) // 2,
                        teacher_h, (lengths + 7) // 8, lengths)
    torch.testing.assert_close(loss, torch.zeros_like(loss), rtol=0, atol=0)


def test_ctc_and_distillation_each_reach_the_student_without_teacher_gradients():
    student = small_student().train()
    teacher = FakeTeacher()
    projection = nn.Linear(student.config.width, 12)
    features = torch.randn(2, 33, 80)
    lengths = torch.tensor([33, 25])

    logits, output_lengths, _ = student_forward(student, features, lengths)
    ctc_loss = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1),
                          torch.tensor([1, 2, 3, 4, 5, 6]), output_lengths,
                          torch.tensor([3, 3]), blank=0)
    ctc_loss.backward()
    assert torch.isfinite(ctc_loss)
    assert_nonzero_finite_gradient(student.stem.weight)
    assert_nonzero_finite_gradient(student.head.weight)

    student.zero_grad(set_to_none=True)
    _, student_lengths, hidden = student_forward(student, features, lengths)
    targets, teacher_lengths = teacher_encode(teacher, features, lengths)
    kd_loss = feature_loss(projection, hidden, student_lengths,
                           targets, teacher_lengths, lengths)
    kd_loss.backward()

    assert torch.isfinite(kd_loss)
    assert_nonzero_finite_gradient(student.stem.weight)
    assert_nonzero_finite_gradient(student.output_norm.weight)
    assert_nonzero_finite_gradient(projection.weight)
    assert student.head.weight.grad is None
    assert all(p.grad is None for p in teacher.parameters())
    assert all(not p.requires_grad for p in teacher.parameters())


def test_timegrid_check_accepts_a_causal_teacher_and_rejects_future_information():
    report = assert_causal_timegrid(FakeTeacher(), small_student())
    assert isinstance(report, dict)
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        assert_causal_timegrid(FakeTeacher(future_sensitive=True), small_student())


def test_timegrid_check_rejects_an_encoder_with_a_different_stride():
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        assert_causal_timegrid(FakeTeacher(stride=4), small_student())


def test_deployment_checkpoint_preserves_the_original_character_model():
    student = IndraCTC()
    checkpoint = deployment_checkpoint(student)

    assert sum(p.numel() for p in student.parameters()) == 1_062_215
    assert set(checkpoint) == {"model", "config"}
    assert checkpoint["config"] == asdict(student.config)
    assert checkpoint["model"]["head.weight"].shape == (39, 128)
    assert set(checkpoint["model"]) == set(student.state_dict())
    restored = IndraCTC(Config(**checkpoint["config"]))
    restored.load_state_dict(checkpoint["model"], strict=True)
    assert sum(p.numel() for p in restored.parameters()) == 1_062_215
    assert [value.shape for value in restored.initial_state()] == [
        value.shape for value in student.initial_state()
    ]


def test_continuation_scheduler_and_plan_cursor_are_stable_across_allocations():
    config = {'student_lr': .0003,
              'scheduler': {'warmup': 100, 'planned_joint_steps': 60000, 'floor_fraction': .1}}
    assert continuation_lr(1, config) == pytest.approx(.000003)
    assert continuation_lr(100, config) == pytest.approx(.0003)
    assert continuation_lr(60000, config) == pytest.approx(.00003)
    assert plan_position(0, [3, 2]) == (0, 0)
    assert plan_position(3, [3, 2]) == (1, 0)
    assert plan_position(5, [3, 2]) == (2, 0)
    with pytest.raises(ValueError):
        plan_position(6, [3, 2])


def test_full_recovery_matches_the_uninterrupted_next_update_and_preserves_generations(tmp_path):
    import numpy as np
    import random
    from scripts.training.indra_ctc_feature_kd import sha
    config = {'student_lr': .0003,
              'scheduler': {'warmup': 100, 'planned_joint_steps': 60000, 'floor_fraction': .1},
              'batch_plan': {'batches_sha256': 'plan', 'epoch_batches': [3, 2]}}
    student = IndraCTC().eval()
    optimizer = torch.optim.AdamW(student.parameters(), lr=.0003)

    def update(model, opt):
        opt.zero_grad(set_to_none=True)
        features = torch.randn(2, 17, 80) * (1 + random.random() + float(np.random.uniform()))
        logits, _ = model(features, torch.tensor([17, 15]), augment=False)
        loss = logits.square().mean()
        loss.backward()
        opt.step()
        return loss.detach()

    update(student, optimizer)
    pointer = save_recovery(tmp_path, student, optimizer, 1, .7, 'config', config, np, lambda: None)
    checkpoint_hash = pointer['sha256']
    expected_loss = update(student, optimizer)
    expected_weights = {key: value.clone() for key, value in student.state_dict().items()}
    resumed = IndraCTC().eval()
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=.1)
    cursor, best, recovery = load_recovery(tmp_path, resumed, resumed_optimizer, 'config', config, np)
    assert cursor == 1 and best == .7
    restore_rng(recovery, np)
    actual_loss = update(resumed, resumed_optimizer)
    torch.testing.assert_close(actual_loss, expected_loss, atol=0, rtol=0)
    for key, value in resumed.state_dict().items():
        torch.testing.assert_close(value, expected_weights[key], atol=0, rtol=0)
    save_recovery(tmp_path, resumed, resumed_optimizer, 2, .69, 'config', config, np, lambda: None)
    assert sha(tmp_path / pointer['path']) == checkpoint_hash
    assert len(list(tmp_path.glob('recovery_step_*.pt'))) == 2
    with pytest.raises(ValueError, match='identity changed'):
        load_recovery(tmp_path, resumed, resumed_optimizer, 'different_config', config, np)


def test_launcher_branch_lock_blocks_other_tokens_and_releases_only_the_owner(monkeypatch):
    """Exercise the actual launcher bodies without allocating Modal resources."""
    import ast
    from pathlib import Path
    import re
    import sys
    import threading
    import time
    import types
    source = ast.parse(Path('scripts/training/modal_indra_ctc_feature_kd.py').read_text())
    functions = []
    for node in source.body:
        if isinstance(node, ast.FunctionDef) and node.name in ('preflight', 'pilot', 'release_expired'):
            node.decorator_list = []
            functions.append(node)
    class FakeClaims(dict):
        def put(self, key, value, skip_if_exists=False):
            if skip_if_exists and key in self:
                return False
            self[key] = value
            return True
    claims = FakeClaims()
    runs = types.SimpleNamespace(reload=lambda: None, commit=lambda: None)
    calls = []
    def fake_preflight(commit):
        calls.append('cpu_preflight')
        return {'passed': True, 'config_sha256': 'a' * 64}
    def fake_fit(*args, **kwargs):
        calls.append(kwargs['allocation'])
        raise RuntimeError('simulated training failure')
    worker = types.ModuleType('indra_ctc_feature_kd')
    worker.preflight, worker.fit = fake_preflight, fake_fit
    monkeypatch.setitem(sys.modules, worker.__name__, worker)
    namespace = {'claims': claims, 'runs': runs, 'ACTIVE_KEY': 'active',
                 're': re, 'time': time, 'threading': threading, 'os': types.SimpleNamespace(_exit=lambda _: None)}
    exec(compile(ast.Module(body=functions, type_ignores=[]), '<launcher_test>', 'exec'), namespace)
    namespace['preflight'](allocation='first')
    with pytest.raises(RuntimeError, match='active'):
        namespace['preflight'](allocation='second')
    assert calls == ['cpu_preflight']
    with pytest.raises(RuntimeError, match='reservation'):
        namespace['pilot'](allocation='second')
    assert claims['active']['allocation'] == 'first'
    with pytest.raises(RuntimeError, match='simulated training failure'):
        namespace['pilot'](allocation='first')
    assert 'active' not in claims
    assert 'first' in claims  # Purchased tokens cannot be reused after failure.
    namespace['preflight'](allocation='second')
    with pytest.raises(RuntimeError, match='exact active allocation owner'):
        namespace['release_expired'](allocation='first')
    with pytest.raises(RuntimeError, match='has not elapsed'):
        namespace['release_expired'](allocation='second')
    claims['active']['deadline_unix'] = time.time() - 61
    assert namespace['release_expired'](allocation='second')['released']
    assert 'active' not in claims
