"""Choose a fast trained CPU backend using Dev500; score disjoint Dev1000."""
import csv
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path('/runs/experiments/compact_ctc_20261016_v1/pretrained_medium')


def score(rows, predictions, folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(['id','raw_hypos'])
        writer.writerows((r['id'],p) for r,p in zip(rows,predictions))
    with (folder/'manifest.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    split = 'Dev-ctc-backend'
    for n, column in ((1,'norm_text_with_disfluency'),(2,'norm_text_without_disfluency')):
        (folder/f'ref{n}.{split}.norm.trn').write_text(''.join(
            f"{r[column]} (utt{i:06d})\n" for i,r in enumerate(rows,1)))
    subprocess.run([sys.executable,'/app/SAPC-template/utils/evaluate.py','--split',split,
        '--hyp-csv',str(folder/'predictions.csv'),'--manifest-csv',str(folder/'manifest.csv'),
        '--ref-dir',str(folder),'--eval-dir',str(folder/'sclite'),'--out-json',str(folder/'metrics.json')],
        env=dict(os.environ,PATH='/opt/SCTK/bin:'+os.environ.get('PATH','')),check=True)
    return json.loads((folder/'metrics.json').read_text())


def optimize(commit=lambda: None, root=None, context_override=None):
    if context_override is not None and (type(context_override) is not int or context_override not in (0, 1)):
        raise ValueError('context_override must be 0, 1 or None')
    root = Path(root) if root is not None else ROOT
    from compact_ctc_worker import sha,write_json
    out = root/'cpu_optimized'
    out.mkdir(exist_ok=True)
    checkpoint = root/'training/selected.nemo'
    export = json.loads((root/'training/export.json').read_text())
    checkpoint_sha = sha(checkpoint)
    if checkpoint_sha != export['selected_sha256']:
        raise ValueError('Trained model export checksum differs')
    if (out/'report.json').exists():
        report = json.loads((out/'report.json').read_text())
        if report.get('accuracy') and (not report.get('submission_sha256') or report.get('latency_status')=='pending'):
            if report.get('weights_sha256') != checkpoint_sha:
                raise ValueError('Partial CPU optimization belongs to a different selected checkpoint')
            if context_override is not None and report.get('context') != [70, context_override]:
                raise ValueError('Partial CPU optimization uses a different attention context')
            from ctc_cpu_package_finalize import finalize
            return finalize(out,commit)
        if report.get('submission_sha256'):
            if report.get('weights_sha256') != checkpoint_sha:
                raise ValueError('Completed CPU optimization belongs to a different selected checkpoint')
            if context_override is not None and report.get('context') != [70, context_override]:
                raise ValueError('Completed CPU optimization uses a different attention context')
            if sha(out/'submission_track2.zip') != report['submission_sha256']:
                raise ValueError('Completed CPU optimization ZIP checksum differs')
            return report
    from pretrained_ctc_onnx import lite_smoke
    import glm_asr_nano_dev_worker as official
    from track2_decode import read_wave,run_streaming_decode
    from compute_latency import compute_latency_from_partial_json
    from onnxruntime.quantization import QuantType,quantize_dynamic
    from pretrained_onnx_model import Model
    if context_override is None:
        best = json.loads((root/'training/best.json').read_text())['quick_dev']
        context = 0 if best['0']['wer'] <= best['1']['wer']+.01 else 1
    else:
        context = context_override
    fp32 = out/'fp32'; int8 = out/'int8'
    # Full native-cache and frontend parity, then actual complete transcripts.
    parity = lite_smoke(checkpoint,fp32,context=context)
    int8.mkdir(exist_ok=True)
    for name in ('frontend.npz','tokenizer.model','runtime.json','model.py'):
        shutil.copy2(fp32/name,int8/name)
    for name in ('first','next'):
        quantize_dynamic(str(fp32/(name+'.onnx')),str(int8/(name+'.onnx')),
            op_types_to_quantize=['MatMul'],per_channel=True,reduce_range=True,weight_type=QuantType.QInt8)
    selection = official.manifest_rows(500)
    selection_ids = {r['id'] for r in selection}
    final_rows = [r for r in official.manifest_rows(1500) if r['id'] not in selection_ids]
    if len(final_rows) != 1000:
        raise ValueError('Expected disjoint Dev1000')
    audios = [read_wave(r['audio_filepath']) for r in selection]
    candidates = []
    def decode(runtime, waves):
        predictions,times,ends = [],[],[]
        for n,wave in enumerate(waves):
            runtime.reset()
            for start in range(0,len(wave),1600):
                before = time.perf_counter(); runtime.accept_chunk(wave[start:start+1600])
                times.append((time.perf_counter()-before)*1000)
            before = time.perf_counter(); predictions.append(runtime.input_finished())
            ends.append(time.perf_counter()-before)
            if (n+1)%100 == 0:
                print(json.dumps({'backend_decoded':n+1}),flush=True)
        return predictions,times,ends
    for precision,folder in (('fp32',fp32),('int8',int8)):
        thread_results = []
        for threads in (1,2,4):
            config = json.loads((folder/'runtime.json').read_text()); config['threads'] = threads
            write_json(folder/'runtime.json',config)
            runtime = Model(folder)
            decode(runtime,[w[:160000] for w in audios[:5]])  # warm-up
            _,times,_ = decode(runtime,[w[:160000] for w in audios[:5]])
            thread_results.append({'threads':threads,'p95_ms':float(np.percentile(times,95))})
            del runtime
        timing = min(thread_results,key=lambda r:r['p95_ms'])
        config['threads'] = timing['threads']; write_json(folder/'runtime.json',config)
        runtime = Model(folder)
        predictions,times,_ = decode(runtime,audios)
        metrics = score(selection,predictions,out/('selection_'+precision))
        candidate = {'precision':precision,'threads':timing['threads'],'thread_benchmark':thread_results,
                     'selection_metrics':metrics,'p95_ms':float(np.percentile(times,95))}
        candidates.append(candidate); write_json(out/'candidates.json',candidates); commit()
        del runtime
    reference = candidates[0]['selection_metrics']
    eligible = [r for r in candidates if r['selection_metrics']['wer'] <= reference['wer']+.005
                and r['selection_metrics']['cer'] <= reference['cer']+.003]
    chosen = min(eligible,key=lambda r:r['p95_ms'])
    package = out/'submission'
    shutil.copytree(out/chosen['precision'],package,dirs_exist_ok=True)
    (package/'report.json').unlink(missing_ok=True)
    (package/'setup.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\npython -m pip install numpy==2.2.6 onnxruntime==1.23.2 sentencepiece==0.2.1 threadpoolctl==3.6.0\n')
    (package/'setup.sh').chmod(0o755)
    (package/'README.md').write_text('CPU streaming Conformer CTC, adapted on SAPC training data with Cohere sequence supervision.\n'
        'Base: NVIDIA stt_en_fastconformer_hybrid_medium_streaming_80ms, revision 4207369a331fbeb613ec686cba970c2f76f8c30d, CC BY 4.0.\n'
        'https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_medium_streaming_80ms\n'
        'Modifications: removed RNNT, fine-tuned CTC encoder/head, zero/80ms attention contexts, cached ONNX export.\n'
        f"Precision: {chosen['precision']}; see experiment report for measured quality and latency.\n")
    spec = importlib.util.spec_from_file_location('optimized_submission',package/'model.py')
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    runtime = module.Model()
    predictions,times,ends = decode(runtime,[read_wave(r['audio_filepath']) for r in final_rows])
    metrics = score(final_rows,predictions,out/'independent_1000')
    report = {'accuracy':metrics,'weights_sha256':sha(checkpoint),'context':[70,context],
        'backend':chosen,'candidates':candidates,'parity':parity,
        'quantization_gate':'Dev500 WER increase <=0.5 percentage points and CER increase <=0.3 points vs FP32; fastest eligible p95',
        'selection':'Backend/threads use Dev500; final Dev1000 has no overlapping recording IDs',
        'cpu':{'chunk_p50_ms':float(np.percentile(times,50)),'chunk_p95_ms':float(np.percentile(times,95)),
               'chunk_p99_ms':float(np.percentile(times,99)),'deadline_misses':sum(t>100 for t in times),
               'chunks':len(times),'rtf':(sum(times)/1000+sum(ends))/sum(float(r['duration']) for r in final_rows)},
        'empty_predictions':sum(not p.strip() for p in predictions)}
    write_json(out/'report.json',report);commit()
    from ctc_cpu_package_finalize import finalize
    return finalize(out,commit)
