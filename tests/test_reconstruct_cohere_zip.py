"""A reused-weight ZIP is accepted only if its whole remote archive hash matches."""
import hashlib
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/submission'))
from reconstruct_cohere_twin_zip import reconstruct


def fixture(tmp_path):
    source=tmp_path/'wer.zip'; source.write_bytes(b'shared weights;best_wer;shared metadata')
    target=b'shared weights;best_cer;shared metadata'
    delta={'state':'verified','bytes':source.stat().st_size,
           'source_archive_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
           'target_archive_sha256':hashlib.sha256(target).hexdigest(),
           'patches':[{'offset':20,'before':b'w'.hex(),'after':b'c'.hex()}]}
    return source,target,delta


def test_reconstruction_matches_independently_known_target_hash(tmp_path):
    source,expected,delta=fixture(tmp_path)
    destination=tmp_path/'cer.zip'
    assert reconstruct(source,destination,delta).read_bytes()==expected
    assert source.read_bytes()==b'shared weights;best_wer;shared metadata'


def test_wrong_target_hash_never_publishes_zip(tmp_path):
    source,_,delta=fixture(tmp_path); delta['target_archive_sha256']='0'*64
    destination=tmp_path/'cer.zip'
    with pytest.raises(RuntimeError,match='remote runtime-tested'):
        reconstruct(source,destination,delta)
    assert not destination.exists()
