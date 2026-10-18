"""Compression copies native blocks and distills only valid frozen targets."""
import ast
import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn


TRAINING = Path(__file__).resolve().parents[1] / 'scripts/training'
SPEC = importlib.util.spec_from_file_location('pretrained_ctc_5m_test_worker', TRAINING / 'pretrained_ctc_5m_worker.py')
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)


def test_remap_copies_selected_blocks_and_preserves_shared_state_without_mutation():
    state = {'encoder.pre_encode.weight': torch.tensor([100.]),
             'decoder.decoder_layers.0.weight': torch.tensor([200.])}
    for index in range(16):
        state[f'encoder.layers.{index}.weight'] = torch.tensor([float(index)])
        state[f'encoder.layers.{index}.norm.bias'] = torch.tensor([float(index + 20)])
    original_names = tuple(state)
    remapped = worker.remap_encoder_state(state)
    assert tuple(state) == original_names
    assert len(remapped) == 8
    for key in ('encoder.pre_encode.weight', 'decoder.decoder_layers.0.weight'):
        assert remapped[key] is state[key]
    for target, source in enumerate((0, 7, 15)):
        for suffix in ('weight', 'norm.bias'):
            assert remapped[f'encoder.layers.{target}.{suffix}'] is state[f'encoder.layers.{source}.{suffix}']
    assert not any(name.startswith('encoder.layers.3.') for name in remapped)
    assert state['encoder.layers.7.weight'].item() == 7.


@pytest.mark.parametrize('kept', [(), (0, 0), (-1,), (1.5,), (16,)])
def test_remap_rejects_invalid_or_missing_source_blocks(kept):
    with pytest.raises(ValueError):
        worker.remap_encoder_state({'encoder.layers.0.weight': torch.ones(1)}, kept)


def test_model_parameters_counts_all_deployment_weights_including_frozen_weights():
    model = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 2, bias=False))
    model[0].requires_grad_(False)
    assert worker.model_parameters(model) == 3 * 4 + 4 + 4 * 2


def test_kd_ignores_nan_padding_and_detaches_teacher_with_finite_student_gradients():
    generator = torch.Generator().manual_seed(19)
    clean_student = torch.randn(2, 5, 4, generator=generator).log_softmax(-1).detach().requires_grad_()
    clean_teacher = torch.randn(2, 5, 4, generator=generator).log_softmax(-1).detach().requires_grad_()
    lengths = torch.tensor([5, 2])
    valid = torch.arange(5)[None] < lengths[:, None]
    clean_loss = worker.soft_targets_loss(clean_student, clean_teacher, lengths, blank=3)
    clean_loss.backward()
    student = clean_student.detach().clone()
    teacher = clean_teacher.detach().clone()
    student[~valid] = float('nan')
    teacher[~valid] = float('nan')
    student.requires_grad_()
    teacher.requires_grad_()
    loss = worker.soft_targets_loss(student, teacher, lengths, blank=3)
    torch.testing.assert_close(loss, clean_loss)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(student.grad).all()
    assert torch.count_nonzero(student.grad[valid]) > 0
    assert torch.count_nonzero(student.grad[~valid]) == 0
    torch.testing.assert_close(student.grad, clean_student.grad)
    assert teacher.grad is None
    assert clean_teacher.grad is None


@pytest.mark.parametrize('temperature', [1., 2.])
def test_kd_matches_weighted_temperature_scaled_kl(temperature):
    student = torch.tensor([[[1., -2., .5], [-1., 2., .1]]], requires_grad=True)
    teacher = torch.tensor([[[-1., .2, 2.], [1., -.4, 20.]]], requires_grad=True)
    teacher_log = (teacher.detach() / temperature).log_softmax(-1)
    teacher_prob = teacher_log.exp()
    weights = (1 - teacher.detach().softmax(-1)[..., 2]).clamp_min(.05)
    expected = (weights * (teacher_prob * (teacher_log - (student / temperature).log_softmax(-1))).sum(-1)).sum()
    expected = expected / weights.sum() * temperature ** 2
    actual = worker.soft_targets_loss(student, teacher, torch.tensor([2]), blank=2, temperature=temperature)
    torch.testing.assert_close(actual, expected)


def test_kd_self_match_is_zero():
    logits = torch.tensor([[[2., -1., .5], [1., 4., -2.]]], requires_grad=True)
    loss = worker.soft_targets_loss(logits, logits, torch.tensor([2]), blank=2)
    torch.testing.assert_close(loss, torch.zeros(()), atol=1e-7, rtol=0)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize('lengths', [torch.tensor([0]), torch.tensor([4])])
def test_kd_rejects_lengths_outside_the_output_grid(lengths):
    with pytest.raises(ValueError, match='lengths'):
        worker.soft_targets_loss(torch.zeros(1, 3, 4), torch.zeros(1, 3, 4), lengths, blank=3)


def test_kd_rejects_teacher_student_time_grid_mismatch():
    with pytest.raises(ValueError, match='shapes'):
        worker.soft_targets_loss(torch.zeros(1, 3, 4), torch.zeros(1, 2, 4), torch.tensor([2]), blank=3)


def test_launcher_bounds_each_native_variant_with_an_immutable_two_hour_deadline():
    tree = ast.parse((TRAINING / 'modal_pretrained_ctc_5m.py').read_text())
    assignments = {node.targets[0].id: node.value for node in tree.body
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    assert ast.literal_eval(assignments['VARIANT_SECONDS']) == {'5m': 7200, '2m': 7200}
    gpu_functions = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call):
                continue
            options = {value.arg: value.value for value in decorator.keywords}
            if 'gpu' in options:
                gpu_functions.append(node.name)
                assert ast.literal_eval(options['timeout']) == 7200
                assert ast.literal_eval(options['retries']) == 0
                assert ast.literal_eval(options['max_containers']) == 1
                assert ast.unparse(node.body[0]) == 'started = time.monotonic()'
    assert gpu_functions == ['train_5m', 'train_2m']
    for variant in ('2m', '5m'):
        assert worker.variant_spec(variant)['hard_seconds'] == 7200
    assert worker.variant_spec('2m')['kept'] == (15,)
    assert worker.variant_spec('5m')['kept'] == (0, 7, 15)
