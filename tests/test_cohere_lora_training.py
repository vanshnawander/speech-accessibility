"""Coverage, context and memory bounds of the entire-Train Cohere sampler."""
import math
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
for folder in ('scripts/training','scripts/evaluation','submissions/track1/cohere_full'):
    sys.path.insert(0,str(ROOT/folder))
from cohere_lora_worker import target_windows,plan_epoch

POLICY={'max_items':64,'padded_seconds':256,'attention_cost':40000,'accumulation':4,
        'padded_decoder_tokens':8192}


def test_long_targets_score_each_token_once_without_context_overflow():
    tokens=list(range(2400))
    windows=target_windows(tokens,8)
    assert [token for context,scored in windows for token in scored]==tokens
    offset=0
    for context,scored in windows:
        assert context==tokens[max(0,offset-256):offset]
        assert len(context)+len(scored)+8-1<=1024
        offset+=len(scored)
    assert target_windows(tokens[:625],8)==[([],tokens[:625])]


def test_epoch_mixes_lengths_and_covers_every_unit_exactly_once_with_bounded_padding():
    rows=[{'duration':duration,'tokens':list(range(100 if i%7 else 625)),
           'decoder_context':[]} for i,duration in enumerate([1.2]*220+[5.1]*100+
           [10.1]*100+[20.2]*60+[47]*30+[95]*10+[180.21]*3)]
    plan=plan_epoch(rows,0,POLICY)
    assert plan==plan_epoch(rows,0,POLICY)
    assert plan!=plan_epoch(rows,1,POLICY)
    flattened=[i for update in plan for group in update for i in group]
    assert sorted(flattened)==list(range(len(rows)))
    assert any(len({int(math.log2(rows[i]['duration'])) for group in update for i in group})>1 for update in plan)
    for update in plan:
        assert 1<=len(update)<=4
        for group in update:
            n=len(group); longest=max(rows[i]['duration'] for i in group)
            assert n<=64 and n*longest<=256 and n*longest**2<=40000
            assert n*max(len(rows[i]['tokens'])+8 for i in group)<=8192


@pytest.mark.parametrize('duration',[0,-1,float('nan'),300])
def test_invalid_or_oversize_recordings_fail_instead_of_silently_disappearing(duration):
    with pytest.raises(ValueError):
        plan_epoch([{'duration':duration,'tokens':[1],'decoder_context':[]}],0,POLICY)
