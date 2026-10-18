"""Export the actual ~1M checkpoint, compare CPU precisions and score streaming."""
import importlib.util
import hashlib
import heapq
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

from indra_ctc import IndraCTC,Config
from compact_ctc import TextCodec
from compact_ctc_worker import sha,write_json
from indra_ctc_worker import ROOT
import pretrained_ctc_worker as shared


def training_probe_rows(manifest, count=128):
    """A fixed diagnostic drawn only from the actual training manifest."""
    from normalize_hyp import normalize_text
    with Path(manifest).open() as stream:
        rows = heapq.nsmallest(count, (json.loads(line) for line in stream if line.strip()),
            key=lambda row: hashlib.sha256(('ctc-train-probe-v1:' + row['id']).encode()).digest())
    result = []
    for row in rows:
        reference = normalize_text(row['text'])
        result.append({'id':row['id'], 'audio_filepath':row['audio_filepath'],
                       'duration':row['duration'], 'norm_text_with_disfluency':reference,
                       'norm_text_without_disfluency':reference})
    return result


class Step(torch.nn.Module):
    def __init__(self,model):super().__init__();self.model=model
    def forward(self,features,*state):
        logits,*new=self.model.step(features,*state)
        return logits.argmax(-1),*new


class StableLayerNorm(torch.nn.Module):
    """Center before squaring, avoiding cancellation in fused ONNX variance."""
    def __init__(self, original):
        super().__init__()
        self.weight=original.weight
        self.bias=original.bias
        self.eps=original.eps

    def forward(self, values):
        centered=values-values.mean(-1,keepdim=True)
        normalized=centered*torch.rsqrt(centered.square().mean(-1,keepdim=True)+self.eps)
        return normalized*self.weight+self.bias


def stable_export_norms(module):
    for name,child in list(module.named_children()):
        if isinstance(child,torch.nn.LayerNorm):
            setattr(module,name,StableLayerNorm(child))
        else:
            stable_export_norms(child)


def export_frontend(folder):
    """Recover the exact frontend that produced the shared training features."""
    feature_manifest=shared.ROOT/'features_batched/complete.json'
    complete=json.loads(feature_manifest.read_text())
    identity=complete['identity'];base=shared.ROOT/'base_ctc.nemo'
    base_sha=sha(base);feature_sha=sha(feature_manifest)
    if base_sha!=identity['base_sha256']:
        raise ValueError('Tiny CPU frontend base differs from shared training features')
    source_train_sha=sha(shared.ROOT/'data/train.jsonl')
    if source_train_sha!=identity['train_sha256']:
        raise ValueError('Shared feature manifest belongs to different training audio')
    audit=json.loads((ROOT/'data/audit.json').read_text())
    if audit['source_train_sha256']!=source_train_sha or audit['train_sha256']!=sha(ROOT/'data/train.jsonl'):
        raise ValueError('Tiny training manifest differs from audited shared frontend data')
    training_config=ROOT/'training/config.json'
    if training_config.exists():
        training_identity=json.loads(training_config.read_text())
        if training_identity['feature_manifest_sha256']!=feature_sha:
            raise ValueError('Tiny selected training used a different feature cache')
        if training_identity['audit_sha256']!=sha(ROOT/'data/audit.json'):
            raise ValueError('Tiny selected training audit differs')

    from nemo.collections.asr.models import EncDecCTCModelBPE
    from pretrained_onnx_model import Frontend
    from track2_decode import read_wave
    import glm_asr_nano_dev_worker as official
    model=EncDecCTCModelBPE.restore_from(str(base),map_location=torch.device('cpu')).eval()
    torch.set_num_threads(1)
    f=model.preprocessor.featurizer;f.dither=0.;f.pad_to=0
    if f.stft_pad_amount is not None or f.frame_splicing!=1 or str(f.normalize).lower() not in ('na','none','false'):
        raise ValueError('Tiny standalone frontend cannot reproduce training frontend')
    window=f.window.cpu().numpy();margin=(f.n_fft-len(window))//2
    window=np.pad(window,(margin,f.n_fft-len(window)-margin))
    np.savez(folder/'frontend.npz',fb=f.fb.cpu().numpy()[0],window=window)
    config={'n_fft':f.n_fft,'hop':f.hop_length,'preemphasis':f.preemph,'mag_power':f.mag_power,
            'log_guard':float(f.log_zero_guard_value_fn(torch.ones(1))),
            'log_guard_type':f.log_zero_guard_type,'pad_value':f.pad_value}
    frontend=Frontend(folder,config)
    rng=np.random.default_rng(20261018)
    waves=[np.zeros(3200,np.float32),rng.normal(0,.05,17001).astype(np.float32)]
    waves.extend(read_wave(r['audio_filepath']) for r in official.manifest_rows(2))
    errors=[]
    with torch.inference_mode():
        for wave in waves:
            expected,_=model.preprocessor(input_signal=torch.from_numpy(wave)[None],length=torch.tensor([len(wave)]))
            actual=frontend(wave)
            np.testing.assert_allclose(actual,expected[0].numpy(),atol=2e-5,rtol=2e-5)
            errors.append(float(np.max(np.abs(actual-expected[0].numpy()))))
    source=Path('/app/pretrained_onnx_model.py').read_text()
    frontend_source=source[source.index('class Frontend:'):source.index('\n\nclass Model:')]
    (folder/'feature_frontend.py').write_text('from pathlib import Path\nimport numpy as np\n\n'+frontend_source+'\n')
    provenance={'base_sha256':base_sha,'feature_manifest_sha256':feature_sha,
                'source_train_sha256':source_train_sha,'training_audit_sha256':sha(ROOT/'data/audit.json'),
                'training_config_sha256':sha(training_config) if training_config.exists() else None,
                'frontend_arrays_sha256':sha(folder/'frontend.npz'),
                'frontend_runtime_sha256':sha(folder/'feature_frontend.py'),
                'numpy_vs_training_frontend_cases':len(waves),'frontend_max_absolute_error':max(errors)}
    return config,provenance


def export(checkpoint,folder):
    from pretrained_ctc_onnx import session
    if torch.cuda.is_available():raise RuntimeError('Tiny CPU export must not run on a GPU')
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model=IndraCTC(Config(**saved['config'])).eval();model.load_state_dict(saved['model']);torch.set_num_threads(1)
    # Export only: original trained tensors and native reference stay unchanged.
    stable_export_norms(model)
    folder.mkdir(parents=True,exist_ok=True);state=model.initial_state()
    inputs=['features',*[f'state_{i}' for i in range(len(state))]]
    outputs=['ids',*[f'next_state_{i}' for i in range(len(state))]]
    step=Step(model).eval()
    with torch.inference_mode():
        features=torch.randn(1,10,80)
        torch.onnx.export(step,(features,*state),str(folder/'model.onnx'),dynamo=False,opset_version=17,
            input_names=inputs,output_names=outputs,dynamic_axes={'features':{1:'feature_frames'},'ids':{1:'encoder_frames'}})
        import onnxruntime as ort
        options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
        options.add_session_config_entry('optimization.disable_specified_optimizers',
            'LayerNormFusion,SimplifiedLayerNormFusion,SkipLayerNormFusion')
        engine=ort.InferenceSession(str(folder/'model.onnx'),options,providers=['CPUExecutionProvider'])
        expected_state=state;actual_state=[s.numpy() for s in state];error=0.
        for count in (2,8,10,6,24,2,100,10,8):
            features=torch.randn(1,count,80)
            expected,*expected_state=step(features,*expected_state)
            values=dict(zip(inputs,[features.numpy(),*actual_state]))
            actual,*actual_state=engine.run(None,{p.name:values[p.name] for p in engine.get_inputs()})
            np.testing.assert_array_equal(actual,expected.numpy())
            for a,b in zip(actual_state,expected_state):
                np.testing.assert_allclose(a,b.numpy(),atol=2e-4,rtol=1e-4)
                error=max(error,float(np.abs(a-b.numpy()).max()))
    frontend,provenance=export_frontend(folder)
    shutil.copy2('/app/indra_submission_model.py',folder/'model.py')
    provenance['submission_runtime_sha256']=sha(folder/'model.py')
    write_json(folder/'runtime.json',{'threads':1,'frontend':frontend,'symbols':TextCodec.symbols,
        'input_names':inputs,'state_shapes':[list(s.shape) for s in state],
        'model':model.metadata(),'weights_sha256':sha(checkpoint),'frontend_provenance':provenance})
    return {'onnx_state_max_absolute_error':error,'dynamic_chunk_cases':9,'model':model.metadata(),
            'frontend_provenance':provenance,'runtime_config_sha256':sha(folder/'runtime.json')}


def evaluate(commit=lambda:None,smoke=False):
    from onnxruntime.quantization import QuantType,quantize_dynamic
    from pretrained_ctc_cpu_optimize import score
    import glm_asr_nano_dev_worker as official
    from track2_decode import read_wave,run_streaming_decode
    from compute_latency import compute_latency_from_partial_json
    import csv
    out=ROOT/('cpu_smoke' if smoke else 'evaluation');out.mkdir(exist_ok=True)
    checkpoint=ROOT/'training/selected.pt'
    saved=json.loads((ROOT/'training/export.json').read_text())
    if sha(checkpoint)!=saved['selected_sha256']:raise ValueError('Selected tiny checkpoint differs')
    if not smoke and (out/'report.json').exists():
        prior=json.loads((out/'report.json').read_text())
        if prior.get('accuracy'):
            if prior.get('weights_sha256')!=saved['selected_sha256']:
                raise ValueError('Completed tiny CPU accuracy belongs to a different checkpoint')
            from ctc_cpu_package_finalize import finalize
            return finalize(out,commit)
    report=export(checkpoint,out/'fp32');fp32=out/'fp32';int8=out/'int8';int8.mkdir(exist_ok=True)
    for name in ('frontend.npz','feature_frontend.py','model.py','runtime.json'):shutil.copy2(fp32/name,int8/name)
    quantize_dynamic(str(fp32/'model.onnx'),str(int8/'model.onnx'),op_types_to_quantize=['MatMul','Gemm'],
        per_channel=True,reduce_range=True,weight_type=QuantType.QInt8)
    sys.path.insert(0,str(fp32));spec=importlib.util.spec_from_file_location('tiny_runtime',fp32/'model.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    selection=official.manifest_rows(5 if smoke else 500)
    selection_ids={r['id'] for r in official.manifest_rows(500)}
    final_rows=[r for r in official.manifest_rows(1500) if r['id'] not in selection_ids]
    if smoke:final_rows=final_rows[:5]
    audios=[read_wave(r['audio_filepath']) for r in selection]
    def decode(runtime,waves):
        predictions,times,ends=[],[],[]
        for i,wave in enumerate(waves):
            runtime.reset()
            for start in range(0,len(wave),1600):
                before=time.perf_counter();runtime.accept_chunk(wave[start:start+1600]);times.append((time.perf_counter()-before)*1000)
            before=time.perf_counter();predictions.append(runtime.input_finished());ends.append(time.perf_counter()-before)
            if (i+1)%100==0:print(json.dumps({'tiny_cpu_decoded':i+1}),flush=True)
        return predictions,times,ends
    # Verify complete Torch-vs-ONNX decoded strings, not only random-step tensors.
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
    native=IndraCTC(Config(**saved['config'])).eval();native.load_state_dict(saved['model'])
    runtime=module.Model(fp32);codec=TextCodec()
    with torch.inference_mode():
        for wave in audios[:5]:
            features=runtime.frontend(wave)[:,:len(wave)//runtime.frontend.hop].T.copy()
            logits,lengths=native(torch.from_numpy(features)[None],torch.tensor([len(features)]))
            expected=codec.decode(logits[0,:int(lengths[0])].argmax(-1).tolist())
            actual=decode(runtime,[wave])[0][0]
            if expected!=actual:raise ValueError('Tiny full CPU stream differs from Torch whole-recording')
    if not smoke:
        train_rows=training_probe_rows(ROOT/'data/train.jsonl')
        train_predictions,_,_=decode(module.Model(fp32),[read_wave(r['audio_filepath']) for r in train_rows])
        training_probe={'accuracy':score(train_rows,train_predictions,out/'train_probe_128'),
            'records':len(train_rows),'weights_sha256':sha(checkpoint),
            'ids_sha256':hashlib.sha256('\n'.join(r['id'] for r in train_rows).encode()).hexdigest(),
            'scope':'Fixed TRAIN128 diagnostic using normalized human training labels; not validation or generalization accuracy'}
        report['training_probe128']=training_probe
        write_json(out/'training_probe128.json',training_probe);commit()
        print(json.dumps({'training_probe128':training_probe}),flush=True)
    candidates=[]
    for precision,folder in (('fp32',fp32),('int8',int8)):
        timings=[]
        for threads in (1,2,4):
            config=json.loads((folder/'runtime.json').read_text());config['threads']=threads;write_json(folder/'runtime.json',config)
            runtime=module.Model(folder);decode(runtime,[w[:160000] for w in audios[:5]])
            _,times,_=decode(runtime,[w[:160000] for w in audios[:5]])
            timings.append({'threads':threads,'p95_ms':float(np.percentile(times,95))});del runtime
        timing=min(timings,key=lambda t:t['p95_ms']);config['threads']=timing['threads'];write_json(folder/'runtime.json',config)
        runtime=module.Model(folder);predictions,times,_=decode(runtime,audios)
        metrics=score(selection,predictions,out/('selection_'+precision))
        candidates.append({'precision':precision,'threads':timing['threads'],'p95_ms':float(np.percentile(times,95)),
                           'selection_metrics':metrics,'thread_benchmark':timings});del runtime
        write_json(out/'candidates.json',candidates);commit()
    ref=candidates[0]['selection_metrics']
    eligible=[c for c in candidates if c['selection_metrics']['wer']<=ref['wer']+.005 and c['selection_metrics']['cer']<=ref['cer']+.003]
    chosen=min(eligible,key=lambda c:c['p95_ms']);package=out/'submission'
    shutil.copytree(out/chosen['precision'],package,dirs_exist_ok=True)
    (package/'setup.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\npython -m pip install numpy==2.2.6 onnxruntime==1.23.2 threadpoolctl==3.6.0\n');(package/'setup.sh').chmod(0o755)
    (package/'README.md').write_text('Causal convolutional CTC student trained on SAPC with human transcripts and filtered Cohere sequence supervision.\n'
        'Architecture inspired by https://github.com/datalab-to/indra; no OCR weights copied.\n'
        'Per-frame LayerNorm, left-only convolution caches, causal prefix SE and 20ms output frames.\n'
        f"Parameters: {native.metadata()['parameters']}; precision: {chosen['precision']}.\n")
    runtime=module.Model(package);predictions,times,ends=decode(runtime,[read_wave(r['audio_filepath']) for r in final_rows])
    report.update({'accuracy':score(final_rows,predictions,out/'independent_1000'),'backend':chosen,'candidates':candidates,
        'weights_sha256':sha(checkpoint),'empty_predictions':sum(not p.strip() for p in predictions),
        'selection':'Dev500 precision/thread/checkpoint selection; disjoint Dev1000 final measurement',
        'quantization_gate':'WER <=FP32+0.5 percentage points and CER <=FP32+0.3 points on selection sample',
        'cpu':{'chunk_p50_ms':float(np.percentile(times,50)),'chunk_p95_ms':float(np.percentile(times,95)),
               'chunk_p99_ms':float(np.percentile(times,99)),'deadline_misses':sum(t>100 for t in times),
               'chunks':len(times),'rtf':(sum(times)/1000+sum(ends))/sum(float(r['duration']) for r in final_rows)}})
    write_json(out/'report.json',report);commit()
    if not smoke:
        from ctc_cpu_package_finalize import finalize
        return finalize(out,commit)
    archive=shutil.make_archive(str(out/'submission_track2'),'zip',package)
    report.update({'submission_zip':archive,'submission_sha256':sha(archive)});write_json(out/'report.json',report);commit()
    return report
