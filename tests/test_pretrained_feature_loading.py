"""Bulk feature loading keeps checksums and record completeness under prefetch."""
import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/training'))
import pretrained_ctc_worker as worker


def test_prefetched_shards_are_verified_before_use(tmp_path,monkeypatch):
    data=tmp_path/'data';data.mkdir();(data/'train.jsonl').write_text('audited source\n')
    folder=tmp_path/'features_batched';folder.mkdir();shards=[]
    for n in range(7):
        path=folder/f'shard_{n:04}.pt';torch.save({str(n):torch.full((80,23),float(n),dtype=torch.float16)},path)
        shards.append({'path':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    (folder/'complete.json').write_text(json.dumps({'identity':{'train_sha256':worker.sha(data/'train.jsonl')},'shards':shards,'records':7}))
    monkeypatch.setattr(worker,'ROOT',tmp_path);monkeypatch.setattr(worker,'FEATURE_CACHE',None)
    worker.load_feature_cache()
    assert sorted(worker.FEATURE_CACHE)==[str(i) for i in range(7)]
    assert torch.equal(worker.FEATURE_CACHE['6'],torch.full((80,23),6.,dtype=torch.float16))
    (folder/shards[5]['path']).write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='checksum'):
        worker.load_feature_cache()
