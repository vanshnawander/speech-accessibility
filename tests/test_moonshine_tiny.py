"""Coverage, Train-only distillation, and the shared PAD/EOS training regression."""
from pathlib import Path
import sys
import wave

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/training'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/evaluation'))
from moonshine_tiny_utils import plan_epoch,distillation_target


def test_sampler_covers_all_durations_without_crossing_memory_limits():
    rows=[{'duration':.5+i%180,'tokens':[4]*(i%40+1),'corpus':'human'} for i in range(720)]
    policy=dict(max_items=32,padded_seconds=768,attention_cost=60000,decoder_tokens=2048,accumulation=2)
    plan=plan_epoch(rows,0,policy)
    assert sorted(i for update in plan for group in update for i in group)==list(range(len(rows)))
    assert plan==plan_epoch(rows,0,policy) and plan!=plan_epoch(rows,1,policy)
    for update in plan:
        for group in update:
            longest=max(rows[i]['duration'] for i in group); width=max(len(rows[i]['tokens']) for i in group)
            assert len(group)<=32 and len(group)*longest<=768
            assert len(group)*longest**2<=60000 and len(group)*width<=2048


def test_teacher_and_human_microbatches_remain_separately_weightable():
    rows=[{'duration':2,'tokens':[7,2],'corpus':c} for c in ['human']*80+['teacher']*80]
    policy=dict(max_items=8,padded_seconds=64,attention_cost=1000,decoder_tokens=128,accumulation=2)
    plan=plan_epoch(rows,0,policy)
    assert all(len({rows[i]['corpus'] for i in group})==1 for update in plan for group in update)
    assert any(len({rows[i]['corpus'] for group in update for i in group})==2 for update in plan)


def test_implausible_pseudo_labels_are_rejected():
    assert distillation_target('a useful teacher transcript',3)=='a useful teacher transcript'
    assert distillation_target('hello',2,capped=True) is None
    assert distillation_target('',2) is None
    assert distillation_target('hello '*100,1) is None


def test_eos_is_scored_when_pad_and_eos_share_an_id(tmp_path):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    import moonshine_tiny_worker as worker
    audio=tmp_path/'test.wav'
    with wave.open(str(audio),'wb') as stream:
        stream.setnchannels(1); stream.setsampwidth(2); stream.setframerate(16000); stream.writeframes(b'\0\0'*1600)
    rows=[{'id':str(i),'audio_filepath':str(audio),'duration':.1,'tokens':t}
          for i,t in enumerate(([10,2],[20,30,2]))]
    def processor(audio,**kwargs):
        return {'input_values':torch.zeros(2,1600),'attention_mask':torch.ones(2,1600,dtype=torch.long)}
    with ThreadPoolExecutor(2) as readers: batch=worker.collate_cpu(processor,rows,readers)
    assert batch['labels'].tolist()==[[10,2,-100],[20,30,2]]
    assert batch['decoder_input_ids'].tolist()==[[1,10,2],[1,20,30]]
    assert (batch['labels']==2).sum().item()==2


def test_official_sample_scoring_uses_the_decoded_ids(tmp_path,monkeypatch):
    """Generic GLM sampling must not replace Tiny's fixed evaluation subset."""
    import csv
    import json
    import moonshine_tiny_worker as tiny
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/evaluation'))
    import glm_asr_nano_dev_worker as official
    from moonshine_tiny_utils import key
    records=[{'id':str(i),'speaker':'dev','audio_filepath':f'processed/Dev/dev/{i}.wav',
              'duration':'1','norm_text_with_disfluency':'hello','norm_text_without_disfluency':'hello'}
             for i in range(47929)]
    manifest=tmp_path/'Dev.csv'
    with manifest.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    monkeypatch.setattr(tiny,'DEV',manifest)
    selected=tiny.dev_rows(1000)
    assert {r['id'] for r in selected}=={r['id'] for r in sorted(records,key=lambda r:key(r['id']))[:1000]}
    target=tmp_path/'sample_1000'; target.mkdir()
    (target/'segments.jsonl').write_text(''.join(json.dumps({'id':r['id'],'index':0,'text':'hello'})+'\n' for r in selected))
    (target/'config.json').write_text('{}')
    monkeypatch.setattr(official,'OUT_ROOT',tmp_path)
    monkeypatch.setattr(official,'manifest_rows',tiny.dev_rows)
    def fake_sctk(command,**kwargs):
        # Only bypass the external binary, retaining its real input construction.
        (target/'wer_cer.json').write_text(json.dumps({'n_utts':1000,'wer':0.,'cer':0.}))
    monkeypatch.setattr(official.subprocess,'run',fake_sctk)
    result=official.score(lambda:None,1000)
    with (target/'predictions.csv').open() as stream: scored=list(csv.DictReader(stream))
    assert result['records']==1000 and {r['id'] for r in scored}=={r['id'] for r in selected}


def test_zip_rebuild_handles_modal_timestamps_without_self_hashes(tmp_path,monkeypatch):
    import os
    import json
    import moonshine_tiny_cpu_worker as cpu
    submission=tmp_path/'source'; submission.mkdir()
    for name in ('model.py','setup.sh'):
        path=submission/name; path.write_text('# package test\n'); os.utime(path,(0,0))
    checkpoint=tmp_path/'checkpoint'; checkpoint.mkdir()
    for name in ('encoder_model.onnx','decoder_model.onnx','decoder_with_past_model.onnx',
                 'config.json','tokenizer.json','preprocessor_config.json'):
        path=checkpoint/name; path.write_bytes(b'fixture'); os.utime(path,(0,0))
    monkeypatch.setattr(cpu,'SUBMISSION',submission)
    for _ in range(2):
        report=cpu.build_package(checkpoint,tmp_path/'output',{'test':True})
        assert report['zip_crc_and_all_member_hashes_verified']
        extracted=Path(report['extracted'])
        checks=json.loads((extracted/'SHA256SUMS.json').read_text())
        assert 'SHA256SUMS.json' not in checks
        assert all(cpu.digest(extracted/name)==sha for name,sha in checks.items())
