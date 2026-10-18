"""Official CSV duration strings must be parsed before packed GPU evaluation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/training'))
from indra_ctc_worker import dev_groups


def test_dev_csv_strings_pack_without_type_errors_or_lexical_sort():
    rows=[{'id':str(i),'duration':d} for i,d in enumerate(['9.0','100.0','10.0','2.0','1.0']*40)]
    groups=dev_groups(rows)
    flattened=[r for group in groups for r in group]
    assert [float(r['duration']) for r in flattened]==sorted(float(r['duration']) for r in rows)
    assert len(flattened)==len(rows)
    for group in groups:
        assert len(group)<=64 and len(group)*max(float(r['duration']) for r in group)<=512
