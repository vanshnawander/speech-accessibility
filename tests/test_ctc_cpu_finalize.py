"""Prevent stale metrics or frontend provenance from qualifying another model."""
import ast
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType,SimpleNamespace

import pytest

from scripts.evaluation import ctc_full_dev_cpu_worker as full_dev
from scripts.evaluation import pretrained_ctc_cpu_optimize as optimize


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value))


@pytest.fixture
def hash_helpers(monkeypatch):
    helper=ModuleType('compact_ctc_worker');helper.sha=sha;helper.write_json=write_json
    monkeypatch.setitem(sys.modules,'compact_ctc_worker',helper)


@pytest.fixture
def optimization(tmp_path,monkeypatch,hash_helpers):
    training=tmp_path/'training';training.mkdir()
    checkpoint=training/'selected.nemo';checkpoint.write_bytes(b'trained checkpoint')
    write_json(training/'export.json',{'selected_sha256':sha(checkpoint)})
    out=tmp_path/'cpu_optimized';out.mkdir()
    archive=out/'submission_track2.zip';archive.write_bytes(b'immutable CPU package')
    report={'weights_sha256':sha(checkpoint),'submission_sha256':sha(archive)}
    write_json(out/'report.json',report)
    monkeypatch.setattr(optimize,'ROOT',tmp_path)
    return checkpoint,archive,out,report


def test_completed_optimization_checks_both_weights_and_package(optimization):
    checkpoint,archive,out,report=optimization
    assert optimize.optimize()==report
    checkpoint.write_bytes(b'a new selected checkpoint')
    write_json(checkpoint.parent/'export.json',{'selected_sha256':sha(checkpoint)})
    with pytest.raises(ValueError,match='different selected checkpoint'):
        optimize.optimize()
    report['weights_sha256']=sha(checkpoint);write_json(out/'report.json',report)
    archive.write_bytes(b'a modified CPU package')
    with pytest.raises(ValueError,match='ZIP checksum differs'):
        optimize.optimize()


def test_full_dev_cached_report_must_match_current_package(tmp_path,hash_helpers):
    archive=tmp_path/'submission_track2.zip';archive.write_bytes(b'new qualified package')
    write_json(tmp_path/'report.json',{'submission_sha256':sha(archive)})
    out=tmp_path/'full_dev_4cpu';out.mkdir()
    old={'submission_sha256':'previous package'};write_json(out/'report.json',old)
    with pytest.raises(ValueError,match='different CPU ZIP'):
        full_dev.qualify(tmp_path)
    current={'submission_sha256':sha(archive),'records':47929};write_json(out/'report.json',current)
    assert full_dev.qualify(tmp_path)==current


def frontend_validator(shared_root,tiny_root):
    # Load the actual validation function without importing remote NeMo workers.
    source=Path(__file__).parents[1]/'scripts/evaluation/indra_ctc_cpu_worker.py'
    tree=ast.parse(source.read_text())
    function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='export_frontend')
    scope={'shared':SimpleNamespace(ROOT=shared_root),'ROOT':tiny_root,'sha':sha,'json':json}
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),scope)
    return scope['export_frontend']


def test_tiny_frontend_refuses_a_different_base_or_training_cache(tmp_path):
    shared=tmp_path/'shared';tiny=tmp_path/'tiny'
    (shared/'features_batched').mkdir(parents=True);(shared/'data').mkdir()
    (tiny/'training').mkdir(parents=True);(tiny/'data').mkdir()
    base=shared/'base_ctc.nemo';base.write_bytes(b'frontend training base')
    (shared/'data/train.jsonl').write_text('shared audio')
    (tiny/'data/train.jsonl').write_text('tiny labels for shared audio')
    audit={'source_train_sha256':sha(shared/'data/train.jsonl'),
           'train_sha256':sha(tiny/'data/train.jsonl')}
    write_json(tiny/'data/audit.json',audit)
    feature=shared/'features_batched/complete.json'
    identity={'base_sha256':'another base','train_sha256':audit['source_train_sha256']}
    write_json(feature,{'identity':identity})
    validate=frontend_validator(shared,tiny)
    with pytest.raises(ValueError,match='base differs'):
        validate(tmp_path)
    identity['base_sha256']=sha(base);write_json(feature,{'identity':identity})
    write_json(tiny/'training/config.json',{'feature_manifest_sha256':'another cache',
                                         'audit_sha256':sha(tiny/'data/audit.json')})
    with pytest.raises(ValueError,match='different feature cache'):
        validate(tmp_path)


def test_finalization_launcher_declares_only_cpu_actions():
    source=Path(__file__).parents[1]/'scripts/training/modal_ctc_cpu_finalize.py'
    tree=ast.parse(source.read_text())
    functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.decorator_list]
    remote=[node for node in functions if any(isinstance(d,ast.Call) and isinstance(d.func,ast.Attribute)
                                            and d.func.attr=='function' for d in node.decorator_list)]
    assert {node.name for node in remote}=={'main_evaluate','main_optimize','main_package_latency','small_evaluate','main_qualify','small_qualify'}
    for node in remote:
        decorator=node.decorator_list[0]
        assert not any(arg.arg=='gpu' for arg in decorator.keywords)
        assert next(arg.value.value for arg in decorator.keywords if arg.arg=='timeout')==(3600 if node.name=='main_package_latency' else 7200)
        assert isinstance(node.body[0],ast.Expr) and node.body[0].value.func.id=='require_cpu'
