"""Training coverage and resource bounds for length-aware CTC batching."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/training'))
from pretrained_ctc_worker import update_plan


def test_complete_coverage_and_limits():
    rows = [{'id': str(i), 'duration': length} for i, length in enumerate([.5, 1., 1.5, 2., 2.7, 4., 4.1, 8., 12., 20., 60., 180.] * 31)]
    plan = update_plan(rows, 42, max_items=16, padded_seconds=512, attention_cost=80000)
    indices = [i for update in plan for batch in update for i in batch]
    assert sorted(indices) == list(range(len(rows)))
    for (batch,) in plan:
        lengths = [rows[i]['duration'] for i in batch]
        assert len(batch) <= 16
        assert len(batch)*max(lengths) <= 512
        assert len(batch)*max(lengths)**2 <= 80000
        assert max(lengths) <= 1.3*max(2., min(lengths))


def test_seeded_order_is_reproducible_and_changes_between_epochs():
    rows = [{'duration': 1.+i/100} for i in range(500)]
    first = update_plan(rows, 42)
    assert first == update_plan(rows, 42)
    assert first != update_plan(rows, 43)
    assert [rows[b[0][0]]['duration'] for b in first] != sorted(rows[b[0][0]]['duration'] for b in first)


@pytest.mark.parametrize('length', [0., float('nan'), 300.])
def test_invalid_or_unfittable_recording_fails_without_truncating(length):
    with pytest.raises(ValueError):
        update_plan([{'duration': length}], 42)
