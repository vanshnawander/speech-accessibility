"""Protect speech-prompt target alignment and broad-duration epoch coverage."""
import importlib
from pathlib import Path
import sys
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/training'))
sys.path.insert(0, str(ROOT / 'scripts/evaluation'))
sys.path.insert(0, str(ROOT / 'submissions/track1/cohere_full'))
worker = importlib.import_module('cohere_transcribe_worker')


def test_prompt_targets_match_next_token_and_mask_control_tokens():
    decoder, labels = worker.target_sequences([11, 12, 13], [21, 22, 3])
    assert decoder == [11, 12, 13, 21, 22]
    assert labels == [-100, -100, 21, 22, 3]
    assert len(decoder) == len(labels)
    assert sum(x != -100 for x in labels) == 3


def test_one_whole_clip_can_have_native_chunk_zero_metadata():
    worker.validate_training_chunks([(0, None), (1, 0)], 2)


def test_generation_cap_flags_cover_original_recordings_after_native_chunking():
    chunks = [(0, None), (1, 0), (1, 1), (2, 0), (2, 1)]
    assert worker.capped_record_flags(chunks, [2, 3], 3) == [False, True, True]


def test_native_reassembly_preserves_input_and_chunk_order_and_empty_records():
    chunks = [(0, 1), (0, 0), (1, 0), (1, 1), (2, None)]
    assert worker.reassemble_english([' second ', 'first ', '', '  ', 'last'], chunks) == ['first second', '', 'last']


@pytest.mark.parametrize('chunks', [[(0, 0), (0, 1)], [(1, None), (0, None)],
                                    [(0, None)], [(0, 1), (1, None)]])
def test_chunked_or_reordered_audio_cannot_be_paired_with_whole_transcripts(chunks):
    with pytest.raises(RuntimeError):
        worker.validate_training_chunks(chunks, 2)


def test_every_duration_is_visited_once_and_batches_respect_memory_bounds():
    rows = [{'duration': seconds} for seconds in [1., 2., 4., 7., 12., 19., 30., 60.] * 100]
    planned = worker.plan(rows, 0)
    visited = [i for groups in planned for group in groups for i in group]
    assert sorted(visited) == list(range(len(rows)))
    assert planned == worker.plan(rows, 0)
    assert planned != worker.plan(rows, 1)
    for groups in planned:
        assert 1 <= len(groups) <= 4
        for group in groups:
            longest = max(rows[i]['duration'] for i in group)
            assert len(group) <= 8
            assert len(group) * longest <= 120
            assert len(group) * longest ** 2 <= 7200
    # Mixed durations must occur throughout updates, not only at epoch start.
    mixed = [len({0 if rows[i]['duration'] <= 3 else 1 if rows[i]['duration'] <= 8
                  else 2 if rows[i]['duration'] <= 20 else 3
                  for group in groups for i in group}) > 1 for groups in planned]
    assert sum(mixed) > len(planned) // 2


@pytest.mark.parametrize('name', ['', '..', '../outside', '/tmp/escape', 'x/y', 'x\\y'])
def test_run_paths_cannot_escape_the_experiment(name):
    with pytest.raises(ValueError):
        worker.name_check(name)


def test_modal_remote_import_preserves_root_and_secret_dependency_shape():
    """Remote /root entrypoints must register work with one hydrated credential."""
    code = '''
import importlib.util
from pathlib import Path
import modal
modal.is_local = lambda: False
spec = importlib.util.spec_from_file_location('remote_cohere', __import__('sys').argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert module.ROOT == Path('/app')
assert len(module.auth) == 1
assert hasattr(module, 'pipeline') and hasattr(module, 'fit')
'''
    result = subprocess.run([sys.executable, '-c', code,
                             str(ROOT / 'scripts/training/modal_cohere_transcribe.py')],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
