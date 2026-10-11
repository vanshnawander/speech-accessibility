"""CPU-only synthetic checks; no base model, Dev decoding, or CUDA calls."""
import argparse
import csv
import json
from pathlib import Path
import sys
import wave

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.evaluation import local_parakeet_full_dev as evaluation
def test_text_observer_skips_prompt_blanks_and_whitespace():
    now = [10.0]
    observer = evaluation.TextTimingObserver(
        lambda ids: ''.join({1:' ', 2:'hello', 3:' world'}[i] for i in ids),
        start=10, skip_ids={0}, clock=lambda:now[0])
    observer.put(np.array([[0]]))
    now[0] = 11
    observer.put(np.array([0]))
    observer.put(np.array([1]))
    assert observer.first_text is None
    assert observer.first_token == 1
    now[0] = 12
    observer.put(np.array([2]))
    now[0] = 13
    observer.put(np.array([3]))
    observer.end()
    assert observer.first_text == 2
    assert observer.last_token == 3
    assert observer.text == 'hello world'
    assert observer.ended


def test_empty_output_has_no_fabricated_ttft():
    observer = evaluation.TextTimingObserver(lambda _: '', 0, {0}, clock=lambda:1)
    observer.put(np.array([[0]]))
    observer.put(np.array([0]))
    observer.end()
    assert observer.text == ''
    assert observer.first_text is None
    assert observer.first_token is None


def test_resume_recovers_only_interrupted_tail_and_rejects_duplicate_ids(tmp_path):
    path = tmp_path/'predictions.jsonl'
    row = {'id':'one', 'raw_hypos':'hello'}
    path.write_text(json.dumps(row)+'\n'+ '{"id":"two')
    assert evaluation.load_progress(path, {'one','two'}) == {'one':row}
    assert path.read_text() == json.dumps(row)+'\n'
    assert len(list(tmp_path.glob('interrupted_tail_*.bin'))) == 1
    path.write_text(json.dumps(row)+'\n'+json.dumps(row)+'\n')
    with pytest.raises(RuntimeError, match='Duplicate'):
        evaluation.load_progress(path, {'one'})
    path.write_text('{bad}\n'+json.dumps(row)+'\n')
    with pytest.raises(RuntimeError, match='Corrupt'):
        evaluation.load_progress(path, {'one'})


def test_valid_final_json_without_newline_is_recovered(tmp_path):
    path = tmp_path/'progress.jsonl'
    path.write_text('{"id":"one","raw_hypos":""}')
    assert evaluation.load_progress(path, {'one'})['one']['raw_hypos'] == ''
    assert path.read_bytes().endswith(b'\n')


def test_prepare_preserves_official_ids_refs_order_and_long_audio(tmp_path, monkeypatch):
    work, dev = tmp_path/'work', tmp_path/'dev'
    work.mkdir(); (dev/'speaker').mkdir(parents=True)
    monkeypatch.setattr(evaluation, 'WORK', work)
    files = []
    for name, seconds in [('first', 31), ('second', 1), ('extra', 1)]:
        filename = f'{name}_16kHz.wav'
        files.append({'Filename':filename, 'Prompt':{'Transcript':f'Local {name}'}})
        with wave.open(str(dev/'speaker'/filename), 'wb') as audio:
            audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            audio.writeframes(b'\0'*(seconds*16000*2))
    (dev/'speaker.json').write_text(json.dumps({'Files':files,'Etiology':'test'}))
    source = work/'source.csv'
    official = [{'id':name, 'speaker':'speaker', 'etiology':'test',
                 'audio_filepath':f'processed/Dev/speaker/{name}.wav',
                 'duration':seconds, 'text':f'Official {name}',
                 'norm_text_with_disfluency':f'official {name}',
                 'norm_text_without_disfluency':f'{name}'}
                for name, seconds in [('second', 1), ('first', 31)]]
    with source.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(official[0]))
        writer.writeheader(); writer.writerows(official)
    evaluation.prepare(dev, 2, 1, source)
    rows = evaluation.read_rows(work/'Dev_full.csv')
    assert [r['id'] for r in rows] == ['second','first']
    assert rows[1]['duration'] == '31.0'
    assert rows[1]['norm_text_without_disfluency'] == 'first'
    assert rows[1]['audio_filepath'].endswith('first_16kHz.wav')
    assert (work/'ref2.Dev-full.norm.trn').read_text() == 'second (utt000001)\nfirst (utt000002)\n'
    assert evaluation.read_rows(work/'local_only_recordings.csv')[0]['id'] == 'extra'
    report = json.loads((work/'manifest_summary.json').read_text())
    assert report['metadata_reference_differences'] == 2
    assert report['local_recordings_outside_official_dev'] == 1


def test_summary_excludes_null_ttft_and_has_correct_percentiles():
    assert evaluation.summary([None])['count'] == 0
    report = evaluation.summary([None, 1, 2, 3, 4])
    assert report['count'] == 4
    assert report['p50'] == 2.5
    assert report['p95'] == pytest.approx(3.85)


def test_incomplete_dev_cannot_be_scored(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, 'preflight', lambda _:([{'id':'one'},{'id':'two'}], None, None, {}))
    (tmp_path/'evaluation_config.json').write_text('{}')
    (tmp_path/'predictions.jsonl').write_text('{"id":"one","raw_hypos":"hello"}\n')
    with pytest.raises(RuntimeError, match='every prediction'):
        evaluation.score(argparse.Namespace(output=str(tmp_path)))


def test_competition_scoring_pipeline_on_synthetic_text_only(tmp_path, monkeypatch):
    # Exercise the real compiled sclite + official SGML/UNK parser on text.
    # This creates no ASR predictions and reads no Dev recording.
    import evaluate as official
    monkeypatch.setenv('PATH', str(evaluation.ROOT/'external/SCTK/bin')+':'+__import__('os').environ['PATH'])
    refs = tmp_path/'refs'; refs.mkdir()
    work = tmp_path/'score'; work.mkdir()
    (refs/'ref1.synthetic.norm.trn').write_text(
        'hello um world (utt000001)\nturn on lights (utt000002)\ncall unk please (utt000003)\n')
    (refs/'ref2.synthetic.norm.trn').write_text(
        'hello world (utt000001)\nturn on lights (utt000002)\ncall unk please (utt000003)\n')
    result = official.score_split_with_sclite('synthetic', ['one','two','three'],
        ['hello world','turn off lights','call alice please'], str(refs), str(work))
    assert result['n_utts'] == 3
    assert result['wer'] == pytest.approx(1/8)
    assert result['cer'] == pytest.approx(2/42)
