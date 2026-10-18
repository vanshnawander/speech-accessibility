"""Keep local training archives confined to the external drive."""
import io
from pathlib import Path
import sys
import tarfile

import pytest

sys.path.insert(0,str(Path(__file__).parents[1]/'scripts/data'))
from download_local_training import extract,check_drive


def test_verified_archive_preserves_modal_path_layout(tmp_path):
    archive=tmp_path/'shard.tar'
    with tarfile.open(archive,'w') as output:
        info=tarfile.TarInfo('runs/experiments/model/training/recovery.pt');info.size=8
        output.addfile(info,io.BytesIO(b'recovery'))
    destination=tmp_path/'assets';destination.mkdir()
    extract(archive,destination)
    assert (destination/'runs/experiments/model/training/recovery.pt').read_bytes()==b'recovery'


@pytest.mark.parametrize('name,kind',[('../escape',tarfile.REGTYPE),('/absolute',tarfile.REGTYPE),
                                    ('link',tarfile.SYMTYPE)])
def test_archive_rejects_traversal_and_links(tmp_path,name,kind):
    archive=tmp_path/'bad.tar'
    with tarfile.open(archive,'w') as output:
        info=tarfile.TarInfo(name);info.type=kind;info.linkname='/etc/passwd'
        output.addfile(info)
    with pytest.raises(ValueError,match='Unexpected training archive member'):
        extract(archive,tmp_path/'assets')


def test_download_cannot_fall_back_to_system_disk(tmp_path):
    with pytest.raises(RuntimeError,match='not mounted'):
        check_drive(tmp_path)
