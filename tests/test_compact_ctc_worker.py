"""Distillation gates, split audit, and exact interrupted training replay."""
import json

import numpy as np
import pytest
import soundfile as sf
import torch

from scripts.training.compact_ctc import Config
from scripts.training.compact_ctc_worker import cache_features, fit, prepare, read_rows, sha, teacher_target, write_json


def test_teacher_gate_retains_gold_on_bad_predictions():
    assert teacher_target('hello', 'hello', False, 20)
    assert teacher_target('hello', 'hello', True, 20) is None
    assert teacher_target('hello', '', False, 20) is None
    assert teacher_target('hello', 'a different sentence', False, 40) is None
    assert teacher_target('hello', 'hello', False, 5) is None  # repeated l needs a blank


def make_data(tmp_path):
    torch.set_num_threads(1)
    folder = tmp_path / 'data'
    folder.mkdir()
    rows = []
    for i, text in enumerate(('hi', 'hello')):
        path = folder / f'{i}.wav'
        sf.write(path, np.random.default_rng(i).normal(0, .1, 8000).astype('float32'), 16000)
        rows.append({'id': str(i), 'speaker': str(i), 'audio_filepath': str(path),
                     'duration': .5, 'text': text,
                     'tokens': [10, 11] if i == 0 else [10, 7, 14, 14, 17]})
    for split in ('train', 'validation'):
        (folder / (split + '.jsonl')).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    write_json(folder / 'audit.json', {'stack': 4, 'splits': {
        split: {'sha256': sha(folder / (split + '.jsonl'))} for split in ('train', 'validation')}})
    return folder


def test_resume_replays_optimizer_and_rng_exactly(tmp_path):
    data = make_data(tmp_path)
    config = Config(width=16, layers=1, heads=2, kernel=3, left_context=4, dropout=.1)
    options = dict(config=config, epochs=3, max_updates=2, teacher_weight=0,
                   device='cpu', checkpoint_every=1, eval_every=2)
    uninterrupted = fit(data, tmp_path / 'full', **options)
    first = fit(data, tmp_path / 'resumed', seconds=0, **options)
    assert first['step'] == 1 and not first['complete']
    restored = fit(data, tmp_path / 'resumed', **options)
    assert restored['step'] == uninterrupted['step'] == 2
    a = torch.load(tmp_path / 'full/recovery.pt', weights_only=False)
    b = torch.load(tmp_path / 'resumed/recovery.pt', weights_only=False)
    for key in a['model']:
        torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
    for index, state in a['optimizer']['state'].items():
        for key, value in state.items():
            torch.testing.assert_close(value, b['optimizer']['state'][index][key], rtol=0, atol=0)
    assert a['cursor'] == b['cursor']


def test_prepare_detects_train_dev_speaker_leakage(tmp_path):
    data = make_data(tmp_path)
    train = data / 'train.jsonl'
    heldout = data / 'heldout.jsonl'
    row = json.loads(train.read_text().splitlines()[0])
    row.update(id='heldout', speaker='heldout')
    heldout.write_text(json.dumps(row) + '\n')
    with pytest.raises(ValueError, match='Train/Dev leakage'):
        prepare(train, train, heldout, tmp_path / 'out')


def test_changed_data_cannot_resume_audited_training(tmp_path):
    data = make_data(tmp_path)
    with (data / 'train.jsonl').open('a') as stream:
        stream.write('\n')
    with pytest.raises((ValueError, json.JSONDecodeError)):
        fit(data, tmp_path / 'run', Config(width=16, layers=1, heads=2),
            teacher_weight=0, max_updates=1, device='cpu')


def test_cached_frontend_supports_student_gradients(tmp_path):
    data = make_data(tmp_path)
    config = Config(width=16, layers=1, heads=2, kernel=3, left_context=4)
    cache = cache_features(read_rows(data / 'train.jsonl'), config)
    result = fit(data, tmp_path / 'cached', config, epochs=1, max_updates=1,
                 teacher_weight=0, device='cpu', feature_cache=cache)
    assert result['complete']
    assert result['gradient_norm'] > 0
