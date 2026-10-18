"""Official Tiny timing must fail closed and resume without repeating decoding."""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import threading
from types import ModuleType

import pytest

from scripts.evaluation import moonshine_tiny_official_latency as worker


@pytest.fixture
def trial(tmp_path,monkeypatch):
    package=tmp_path/'package';package.mkdir()
    (package/'model.py').write_text('class Model:\n    pass\n')
    manifest=tmp_path/'manifest.csv'
    with manifest.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=['id','audio_filepath','mfa_speech_start']);writer.writeheader()
        writer.writerows({'id':str(i),'audio_filepath':str(i)+'.wav','mfa_speech_start':.25} for i in range(123))
    official=tmp_path/'source.json';official.write_text(json.dumps({'commit':'test-evaluator'}))
    decoder=ModuleType('track2_decode');calls=[]
    def batch(model,entries,chunk):
        assert chunk==1600;calls.append(('batch',entries[0][0]));return [entries[0][0]],['hello']
    def paced(model,entries,chunk,interval):
        assert chunk==1600 and interval==.1;uid=entries[0][0];calls.append(('paced',uid))
        return {uid:{'timing':{'audio_send_start_time':100.,'audio_end_oracle_time':101.,'final_visible_time':101.1},
                     'events':[{'event':'partial_callback','time':100.5,'text':'hello'},
                               {'event':'final_visible','time':101.1,'text':'hello'}]}}
    decoder.run_batch_decode=batch;decoder.run_streaming_decode=paced
    monkeypatch.setitem(sys.modules,'track2_decode',decoder)
    scorer_path=Path(__file__).parents[1]/'artifacts/compact_ctc/track2_official/utils/compute_latency.py'
    spec=importlib.util.spec_from_file_location('compute_latency',scorer_path)
    scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    monkeypatch.setitem(sys.modules,'compute_latency',scorer)
    reject=ModuleType('track2_reject_check');reject.check_submission=lambda *args:{'rejected':False}
    monkeypatch.setitem(sys.modules,'track2_reject_check',reject)
    return package,tmp_path/'out',manifest,official,decoder,calls


def test_complete_trial_uses_official_definitions_and_is_not_repeated_on_resume(trial):
    package,out,manifest,official,decoder,calls=trial
    report=worker.measure(package,out,manifest,official)
    assert len(calls)==246
    assert report['metrics']['ttft_stable_sec']['p50']==pytest.approx(.25)
    assert report['metrics']['ttlt_sec']['p50']==pytest.approx(.1)
    assert report['pareto_latency_p50_ms']==pytest.approx(175.)
    assert worker.measure(package,out,manifest,official)==report
    assert len(calls)==246
    official.write_text(json.dumps({'commit':'different-evaluator'}))
    with pytest.raises(ValueError,match='Resume identity differs'):
        worker.measure(package,out,manifest,official)


def test_decoder_thread_failure_cannot_be_reported_as_valid_latency(trial):
    package,out,manifest,official,decoder,calls=trial
    original=decoder.run_streaming_decode
    def broken(*args):
        def fail():raise RuntimeError('inference failure')
        child=threading.Thread(target=fail);child.start();child.join()
        return original(*args)
    decoder.run_streaming_decode=broken;prior=threading.excepthook
    with pytest.raises(RuntimeError,match='Official sender/decoder thread failed'):
        worker.measure(package,out,manifest,official)
    assert threading.excepthook is prior
    assert not (out/'report.json').exists() and not (out/'partials.json').exists()
