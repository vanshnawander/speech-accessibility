"""Prevent live-checkpoint races and false Track 2 qualification."""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import types
import zipfile

import pytest

REPO = Path(__file__).parents[1]
sys.path.insert(0, str(REPO / 'scripts/evaluation'))
import ctc_track2_variants as variants
from ctc_track2_contract import extract_verified


def make_training(tmp_path, variant):
    name, filename = variants.VARIANTS[variant]
    root = tmp_path / name; (root / 'training').mkdir(parents=True)
    (root / 'training' / filename).write_bytes(b'learned checkpoint')
    checksum = variants.digest(root / 'training' / filename)
    variants.write(root / 'training/export.json', {'selected_sha256': checksum, 'step': 9000})
    variants.write(root / 'training/config.json', {'frontend': 'training identity'})
    variants.write(root / 'training/best.json', {'weights_sha256': checksum})
    if variant == '1m':
        (root / 'data').mkdir(); (root / 'data/train.jsonl').write_text('private labels')
        variants.write(root / 'data/audit.json', {'identity': 'training provenance'})
    return root, filename


@pytest.mark.parametrize('variant', ['1m', '2m', '5m'])
def test_snapshot_survives_live_checkpoint_replacement_and_rejects_tampering(tmp_path, variant):
    source, filename = make_training(tmp_path, variant)
    snapshot = variants.snapshot(variant, base=tmp_path)
    assert (snapshot / 'training' / filename).read_bytes() == b'learned checkpoint'
    (source / 'training' / filename).write_bytes(b'new live weights')
    # Existing immutable generation is safe even as training replaces selected.
    assert variants.snapshot(variant, base=tmp_path) == snapshot
    (snapshot / 'training' / filename).write_bytes(b'corrupt snapshot')
    with pytest.raises(ValueError, match='Immutable snapshot bytes changed'):
        variants.snapshot(variant, base=tmp_path)


def test_mid_promotion_checkpoint_cannot_be_qualified(tmp_path):
    source, filename = make_training(tmp_path, '5m')
    (source / 'training' / filename).write_bytes(b'weights updated before pointer')
    with pytest.raises(ValueError, match='changed during snapshot'):
        variants.snapshot('5m', base=tmp_path)
    assert not list(source.glob('cpu_candidates/*/snapshot.json'))


def test_latest_reference_remains_pinned_when_training_advances(tmp_path):
    (tmp_path / 'checkpoint.pt').write_bytes(b'committed recovery')
    (tmp_path / 'config.json').write_text('{}')
    reference = {'path': 'checkpoint.pt', 'sha256': variants.digest(tmp_path / 'checkpoint.pt'),
                 'config_sha256': variants.digest(tmp_path / 'config.json')}
    variants.write(tmp_path / 'latest.json', {'path': 'newer.pt'})
    assert variants.validate_latest_reference(tmp_path, reference) == tmp_path / 'checkpoint.pt'
    (tmp_path / 'checkpoint.pt').write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='checksum differs'):
        variants.validate_latest_reference(tmp_path, reference)


def test_latest_reference_rejects_path_traversal(tmp_path):
    with pytest.raises(ValueError, match='Unsafe recovery'):
        variants.validate_latest_reference(tmp_path, {'path': '../recovery.pt'})


def test_latest_native_exports_recovery_weights_without_changing_best(tmp_path, monkeypatch):
    source, _ = make_training(tmp_path, '5m')
    folder = source / 'training'
    previous_best = (folder / 'selected.nemo').read_bytes()
    (folder / 'initial.nemo').write_bytes(b'three-layer architecture')
    variants.write(folder / 'config.json', {
        'initial_sha256': variants.digest(folder / 'initial.nemo'), 'parameters': 5})
    (folder / 'checkpoint.pt').write_bytes(b'latest complete recovery')
    reference = {'path': 'checkpoint.pt', 'sha256': variants.digest(folder / 'checkpoint.pt'),
                 'config_sha256': variants.digest(folder / 'config.json'),
                 'step': 97500, 'epoch': 54, 'epoch_cursor': 1272, 'plan_sha256': 'plan'}
    learned = {'learned': 'latest weights'}
    saved = {**reference, 'model': learned}
    calls = []
    class Model:
        preprocessor = types.SimpleNamespace(featurizer=types.SimpleNamespace())
        encoder = types.SimpleNamespace(set_default_att_context_size=lambda context: calls.append(context))
        def eval(self): return self
        def load_state_dict(self, state, strict):
            assert state is learned and strict is True
        def parameters(self): return [types.SimpleNamespace(numel=lambda: 5)]
        def save_to(self, path): Path(path).write_bytes(b'exported latest weights')
    fake_torch = types.ModuleType('torch')
    fake_torch.device = lambda name: name
    fake_torch.load = lambda *args, **kwargs: saved
    fake_nemo = types.ModuleType('nemo.collections.asr.models')
    fake_nemo.EncDecCTCModelBPE = types.SimpleNamespace(restore_from=lambda *args, **kwargs: Model())
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)
    monkeypatch.setitem(sys.modules, 'nemo.collections.asr.models', fake_nemo)
    # Live training advances before export; the requested immutable recovery wins.
    variants.write(folder / 'latest.json', {'path': 'newer_checkpoint.pt'})
    root = variants.snapshot_latest_native('5m', reference, tmp_path)
    assert variants.read(root / 'snapshot.json')['selected_step'] == 97500
    assert (root / 'training/selected.nemo').read_bytes() == b'exported latest weights'
    assert (folder / 'selected.nemo').read_bytes() == previous_best
    assert calls == [[70, 0]]
    assert variants.snapshot_latest_native('5m', reference, tmp_path) == root


def test_bundle_bootstrap_is_idempotent_and_does_not_package_training_data(tmp_path):
    package = tmp_path / 'submission'; package.mkdir()
    (package / 'model.py').write_text('import numpy as np\nclass Model: pass\n')
    variants.write(tmp_path / 'report.json', {'accuracy': {'wer': .5}})
    variants.prepare_bundle(tmp_path); first = (package / 'model.py').read_text()
    variants.prepare_bundle(tmp_path)
    assert (package / 'model.py').read_text() == first
    assert first.index('site-packages') < first.index('import numpy')
    assert '-m venv' in (package / 'setup.sh').read_text()
    (package / 'training.pt').write_bytes(b'optimizer and private metadata')
    with pytest.raises(ValueError, match='Unexpected CPU package contents'):
        variants.prepare_bundle(tmp_path)


def test_exact_zip_verification_rejects_changed_bytes_and_extra_members(tmp_path):
    archive = tmp_path / 'submission.zip'; original = tmp_path / 'model.py'
    original.write_bytes(b'original')
    with zipfile.ZipFile(archive, 'w') as zipped:
        zipped.writestr('model.py', b'changed')
    with pytest.raises(ValueError, match='checksum differs'):
        extract_verified(archive, tmp_path / 'extracted', {'model.py': variants.digest(original)})
    with zipfile.ZipFile(archive, 'w') as zipped:
        zipped.writestr('../model.py', b'original')
    with pytest.raises(ValueError, match='Unsafe ZIP'):
        extract_verified(archive, tmp_path / 'unsafe', {'../model.py': variants.digest(original)})


def test_official_policy_rejects_early_guesses_and_batch_streaming_mismatch(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / 'SAPC-template/utils'))
    monkeypatch.syspath_prepend(str(REPO / 'artifacts/compact_ctc/track2_official/utils'))
    # Import current files afresh; avoid another test's cached older normalizer/scorer.
    for name in ('compute_latency', 'track2_reject_check', 'normalize_hyp'):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import track2_reject_check as official
    manifest = tmp_path / 'manifest.csv'
    manifest.write_text('id,mfa_speech_start\nu,1.0\n')
    prediction = tmp_path / 'prediction.csv'; prediction.write_text('id,raw_hypos\nu,hello world\n')
    partials = tmp_path / 'partials.json'
    def save(first_time, final='hello world'):
        variants.write(partials, {'u': {'timing': {'audio_send_start_time': 100.},
             'events': [{'event': 'partial_callback', 'time': first_time, 'text': final},
                        {'event': 'final_visible', 'time': 103., 'text': final}]}})
    save(101.1)
    assert official.check_submission(str(partials), str(manifest), str(prediction))['rejected'] is False
    save(100.1)
    assert official.check_submission(str(partials), str(manifest), str(prediction))['early_emission']['early_emission_rate'] == 1.
    save(101.1, 'different final words')
    result = official.check_submission(str(partials), str(manifest), str(prediction))
    assert result['rejected'] and result['pass_consistency']['n_utts_mismatch'] == 1
