"""Train diagnostics must use stable real training IDs and human references."""
import ast
import hashlib
import heapq
import json
from pathlib import Path
import sys
from types import ModuleType


def test_training_probe_is_order_independent_and_uses_human_labels(tmp_path, monkeypatch):
    normalizer=ModuleType('normalize_hyp')
    normalizer.normalize_text=lambda text:text.lower().strip()
    monkeypatch.setitem(sys.modules,'normalize_hyp',normalizer)
    source=Path(__file__).parents[1]/'scripts/evaluation/indra_ctc_cpu_worker.py'
    function=next(node for node in ast.parse(source.read_text()).body
                  if isinstance(node,ast.FunctionDef) and node.name=='training_probe_rows')
    scope={'Path':Path,'json':json,'heapq':heapq,'hashlib':hashlib}
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),scope)
    rows=[{'id':str(i),'audio_filepath':f'/train/{i}.wav','duration':1.,
           'text':f' HUMAN {i} ', 'teacher_text':'incorrect teacher'} for i in range(20)]
    manifest=tmp_path/'train.jsonl'
    manifest.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    selected=scope['training_probe_rows'](manifest,5)
    manifest.write_text(''.join(json.dumps(row)+'\n' for row in reversed(rows)))
    assert selected==scope['training_probe_rows'](manifest,5)
    assert len(selected)==len({row['id'] for row in selected})==5
    assert all(row['norm_text_with_disfluency']==f"human {row['id']}" and
               row['norm_text_without_disfluency']==f"human {row['id']}" for row in selected)
