"""Local Cohere sampling and memory-bound batching invariants."""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/evaluation'))
import local_cohere_dev as local
import local_cohere_dev_batched as batched


def test_sample_is_deterministic_unique_and_balanced_within_each_stratum():
    rows = [{'id': f'{speaker}-{duration}-{index}', 'speaker': str(speaker),
             'duration': str(duration)}
            for duration in (2, 5, 12, 25, 40)
            for speaker in range(10) for index in range(20)]
    original = local.select(rows)
    random.Random(84).shuffle(rows)
    assert local.select(rows) == original
    assert len(original) == len({r['id'] for r in original}) == 500
    assert sum(float(r['duration']) <= 8 for r in original) == 250
    for name, _, _, expected in local.BINS:
        selected = [r for r in original if r['duration_group'] == name]
        assert len(selected) == expected
        counts = [sum(r['speaker'] == str(speaker) for r in selected) for speaker in range(10)]
        assert max(counts) - min(counts) <= 1


def test_batches_cover_all_rows_once_and_obey_memory_bounds():
    rows = [{'id': str(i), 'duration': duration} for i, duration in enumerate(
        [2] * 65 + [7] * 35 + [15] * 20 + [30] * 12 + [60, 90, 180])]
    random.Random(1).shuffle(rows)
    groups = list(batched.batches(rows))
    flattened = [r for group in groups for r in group]
    assert len(flattened) == len(rows)
    assert {r['id'] for r in flattened} == {r['id'] for r in rows}
    assert [r['duration'] for r in flattened] == sorted(r['duration'] for r in rows)
    for group in groups:
        assert len(group) <= 16
        assert len(group) == 1 or max(r['duration'] for r in group) * len(group) <= 120
