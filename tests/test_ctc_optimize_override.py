"""Native CTC CPU export supports isolated roots and fixed causal context."""
import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / 'scripts/evaluation/pretrained_ctc_cpu_optimize.py'


@pytest.fixture
def optimizer():
    spec = importlib.util.spec_from_file_location('ctc_optimize_override_test', MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('context', [-1, 2, '0', 0.0, False])
def test_invalid_context_fails_before_dependencies_or_files(optimizer, tmp_path, monkeypatch, context):
    monkeypatch.setitem(sys.modules, 'compact_ctc_worker', None)
    root = tmp_path / 'must-not-be-created'
    with pytest.raises(ValueError, match='context_override'):
        optimizer.optimize(root=root, context_override=context)
    assert not root.exists()


class ReachedExport(Exception):
    """Stop before any real ONNX export or model loading."""


def install_export_stubs(monkeypatch, checkpoint, expected_context, expected_out):
    def sha(path):
        assert Path(path) == checkpoint
        return 'selected-sha'

    def lite_smoke(path, out, *, context):
        assert Path(path) == checkpoint
        assert out == expected_out / 'fp32'
        assert context == expected_context
        raise ReachedExport

    stubs = {
        'compact_ctc_worker': {'sha': sha, 'write_json': lambda *args: None},
        'pretrained_ctc_onnx': {'lite_smoke': lite_smoke},
        'glm_asr_nano_dev_worker': {},
        'track2_decode': {'read_wave': object(), 'run_streaming_decode': object()},
        'compute_latency': {'compute_latency_from_partial_json': object()},
        'onnxruntime': {'__path__': []},
        'onnxruntime.quantization': {'QuantType': object(), 'quantize_dynamic': object()},
        'pretrained_onnx_model': {'Model': object()},
    }
    for name, values in stubs.items():
        module = types.ModuleType(name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, module)


def prepare_root(root, quick_dev=None):
    training = root / 'training'
    training.mkdir(parents=True)
    checkpoint = training / 'selected.nemo'
    checkpoint.write_bytes(b'local-checkpoint-placeholder')
    (training / 'export.json').write_text(json.dumps({'selected_sha256': 'selected-sha'}))
    if quick_dev is not None:
        (training / 'best.json').write_text(json.dumps({'quick_dev': quick_dev}))
    return checkpoint


@pytest.mark.parametrize('context', [0, 1])
def test_context_override_exports_branch_without_best_json(optimizer, tmp_path, monkeypatch, context):
    branch = tmp_path / 'compressed-branch'
    checkpoint = prepare_root(branch)
    default_root = tmp_path / 'unrelated-default'
    monkeypatch.setattr(optimizer, 'ROOT', default_root)
    install_export_stubs(monkeypatch, checkpoint, context, branch / 'cpu_optimized')
    with pytest.raises(ReachedExport):
        optimizer.optimize(root=str(branch), context_override=context)
    assert optimizer.ROOT == default_root
    assert not default_root.exists()
    assert not (branch / 'training/best.json').exists()


@pytest.mark.parametrize('quick_dev, expected_context', [
    ({'0': {'wer': .21}, '1': {'wer': .20}}, 0),
    ({'0': {'wer': .22}, '1': {'wer': .20}}, 1),
])
def test_default_call_retains_existing_root_and_context_selection(
        optimizer, tmp_path, monkeypatch, quick_dev, expected_context):
    baseline = tmp_path / 'baseline'
    checkpoint = prepare_root(baseline, quick_dev)
    monkeypatch.setattr(optimizer, 'ROOT', baseline)
    install_export_stubs(monkeypatch, checkpoint, expected_context, baseline / 'cpu_optimized')
    with pytest.raises(ReachedExport):
        optimizer.optimize()


def test_cached_export_rejects_a_different_explicit_context(optimizer, tmp_path, monkeypatch):
    checkpoint = prepare_root(tmp_path)
    out = tmp_path / 'cpu_optimized'
    out.mkdir()
    (out / 'report.json').write_text(json.dumps({
        'weights_sha256': 'selected-sha', 'submission_sha256': 'zip-sha', 'context': [70, 1]}))
    install_export_stubs(monkeypatch, checkpoint, 0, out)
    with pytest.raises(ValueError, match='different attention context'):
        optimizer.optimize(root=tmp_path, context_override=0)
