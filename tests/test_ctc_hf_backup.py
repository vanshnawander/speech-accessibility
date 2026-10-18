"""Checkpoint identity, privacy and fixed-budget guards without network/GPU."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def worker(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / 'scripts/training/ctc_hf_backup_worker.py'
    spec = importlib.util.spec_from_file_location('ctc_hf_backup_under_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'EXPERIMENT', tmp_path / 'experiment')
    monkeypatch.setattr(module, 'BACKUP', tmp_path / 'backup')
    monkeypatch.setattr(module, 'STAGE', tmp_path / 'backup/preserved')
    return module


def test_nested_decoder_examples_are_removed(worker):
    result = worker.aggregate_json({'wer': .2, 'parity': {'predictions': ['private'],
        'nested': [{'references': ['private'], 'loss': 1.5, 'raw_text': 'private'}]},
        'training_probe128': {'accuracy': {'cer': .1}}})
    assert 'private' not in json.dumps(result)
    assert result['wer'] == .2
    assert result['parity']['nested'] == [{'loss': 1.5}]
    assert result['training_probe128']['accuracy']['cer'] == .1


def test_allocation_deadlines_cannot_silently_reset(worker, monkeypatch):
    monkeypatch.setattr(worker.time, 'time', lambda: 1000.)
    with pytest.raises(ValueError, match='explicit absolute'):
        worker.reserve_deadline('training_variants_20261018_v2')
    deadline = '1970-01-01T00:33:20+00:00'
    assert worker.reserve_deadline('training_variants_20261018_v2', deadline) == 2000
    with pytest.raises(RuntimeError, match='cannot be extended'):
        worker.reserve_deadline('training_variants_20261018_v2', '1970-01-01T00:35:00+00:00')
    monkeypatch.setattr(worker.time, 'time', lambda: 2001.)
    with pytest.raises(RuntimeError, match='elapsed'):
        worker.reserve_deadline('training_variants_20261018_v2', deadline)
    with pytest.raises(ValueError, match='Unknown explicitly'):
        worker.reserve_deadline('unapproved_new_budget')


def test_duplicate_source_history_does_not_create_phantom_pending(worker):
    records = [{'path': 'sources/backup.py', 'source_signature': 'old'},
               {'path': 'sources/backup.py', 'source_signature': 'new'},
               {'path': 'small/training/step_500.pt', 'source_signature': 'checkpoint'}]
    unique, old = worker.unique_records(records)
    assert len(unique) == 2 and old == records[:1]
    with pytest.raises(RuntimeError, match='checkpoint path collision'):
        worker.unique_records([{'path': 'model.pt', 'source_signature': 'old'},
                               {'path': 'model.pt', 'source_signature': 'new'}])


def test_fit_revisions_are_discovered_but_untrained_kd_does_not_block_finalization(worker):
    for name in ('indra_ctc_1m_fit_v2', 'indra_ctc_1m_fit_v3',
                 'indra_ctc_1m_feature_kd_v1', 'unrelated_private_data'):
        (worker.EXPERIMENT / name).mkdir(parents=True)
    names = worker.experiment_names()
    assert 'indra_ctc_1m_fit_v3' in names
    assert 'unrelated_private_data' not in names
    assert ('indra_ctc_1m_fit_v2', 'evaluation/report.json') in worker.optional_cpu_reports()
    assert ('indra_ctc_1m_feature_kd_v1', 'evaluation/report.json') not in worker.optional_cpu_reports()
    worker.write_json(worker.EXPERIMENT / 'indra_ctc_1m_feature_kd_v1/training/progress.json', {'step': 250})
    assert ('indra_ctc_1m_feature_kd_v1', 'evaluation/report.json') in worker.optional_cpu_reports()


def test_final_upload_preserves_weights_and_sanitizes_every_report(worker, monkeypatch):
    import hashlib
    import huggingface_hub

    remote = {}
    class FakeApi:
        revision = 'empty'
        def whoami(self):
            return {'name': 'owner'}
        def repo_info(self, *args, **kwargs):
            return SimpleNamespace(private=True, sha=self.revision)
        def list_repo_tree(self, *args, **kwargs):
            return [SimpleNamespace(path=path, size=len(data),
                    lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()))
                    for path, data in remote.items()]
        def create_commit(self, **kwargs):
            for operation in kwargs['operations']:
                remote[operation.path_in_repo] = Path(operation.path_or_fileobj).read_bytes()
            self.revision = 'commit_' + str(len(remote))
            return SimpleNamespace(oid=self.revision)
    api = FakeApi()
    monkeypatch.setattr(huggingface_hub, 'HfApi', lambda **kwargs: api)
    monkeypatch.setenv('HF_TOKEN', 'not-a-real-token')
    # Incomplete evaluation must not spend the one-shot finalization deadline.
    with pytest.raises(FileNotFoundError):
        worker.finalize(lambda: None, lambda: None, 'owner/private')
    assert not (worker.BACKUP / 'finalization_deadline.json').exists()
    for name, folder in (('pretrained_medium', 'cpu_optimized'), ('indra_ctc_1m', 'evaluation'),
                         ('pretrained_ctc_2m_v1', 'cpu_optimized'), ('pretrained_ctc_5m_v1', 'cpu_optimized')):
        root = worker.EXPERIMENT / name
        worker.write_json(root / 'training/export.json', {'selected_sha256': 'example'})
        (root / 'training/selected.pt').write_bytes(b'EXACT CHECKPOINT\x00\x01' + name.encode())
        worker.write_json(root / folder / 'report.json', {'submission_sha256': 'example',
            'accuracy': {'wer': .2}, 'parity': {'predictions': ['DO_NOT_UPLOAD']}})
    worker.BACKUP.mkdir(parents=True, exist_ok=True)
    result = worker.finalize(lambda: None, lambda: None, 'owner/private')
    assert result['pending_files'] == 0 and result['private_verified']
    checkpoints = {path: data for path, data in remote.items() if path.endswith('/selected.pt')}
    assert len(checkpoints) == 4
    assert all(data.startswith(b'EXACT CHECKPOINT\x00\x01') for data in checkpoints.values())
    assert all(b'DO_NOT_UPLOAD' not in data for path, data in remote.items() if path.endswith('.json'))
    with pytest.raises(RuntimeError, match='already been attempted'):
        worker.finalize(lambda: None, lambda: None, 'owner/private')
