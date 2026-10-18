"""Separate causal 1M student; explicit images also reconstruct inside Modal."""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
ROOT = Path('/runs/experiments/compact_ctc_20261016_v1/pretrained_medium')
MODEL_ID = 'nvidia/stt_en_fastconformer_hybrid_medium_streaming_80ms'
app = modal.App('sapc2-indra-ctc-1m')
runs = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)
prepared = modal.Volume.from_name('sapc2-prepared', create_if_missing=False)
source = modal.Volume.from_name('research-release', create_if_missing=False)
volumes = {'/runs': runs, '/prepared': prepared, '/source': source}
teacher_volumes = {**volumes, '/model': modal.Volume.from_name('sapc2-cohere-transcribe-model', create_if_missing=False)}
teacher_image = (modal.Image.debian_slim(python_version='3.12')
    .uv_pip_install('torch==2.9.1', 'torchaudio==2.9.1', 'transformers==5.16.1',
                    'safetensors==0.8.0', 'accelerate==1.14.0', 'numpy==2.2.6',
                    'librosa==0.11.0', 'soundfile==0.13.1', 'scipy==1.17.1',
                    'huggingface-hub==1.28.0', 'sentencepiece==0.2.1', 'protobuf==6.33.5',
                    'nvidia-ml-py==13.580.82')
    .env({'PYTHONPATH': '/app', 'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4'}))
for filename in ('compact_ctc.py', 'compact_ctc_worker.py', 'moonshine_refinement_utils.py',
                 'cohere_lora_worker.py', 'cohere_transcribe_worker.py'):
    teacher_image = teacher_image.add_local_file(HERE / 'scripts/training' / filename, '/app/' + filename)
teacher_image = (teacher_image
    .add_local_file(HERE / 'scripts/training/pretrained_teacher_worker.py', '/app/pretrained_teacher_worker.py')
    .add_local_file(HERE / 'scripts/evaluation/glm_asr_nano_dev_worker.py', '/app/glm_asr_nano_dev_worker.py')
    .add_local_file(HERE / 'submissions/track1/cohere_full/cohere_decoding.py', '/app/cohere_decoding.py'))
base_image = (modal.Image.debian_slim(python_version='3.12')
    .apt_install('libsndfile1', 'sox', 'git', 'build-essential')
    .uv_pip_install('torch==2.9.1', 'torchaudio==2.9.1', 'torchvision==0.24.1',
                    'nemo_toolkit[asr]==2.7.0', 'numpy==2.2.6',
                    'transformers==4.57.6', 'protobuf==5.29.5', 'nvidia-ml-py==13.580.82')
    .env({'PYTHONPATH': '/app', 'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4'}))
export_image = (base_image.uv_pip_install('onnxruntime==1.23.2')
    .add_local_file(HERE / 'submissions/track2/pretrained_ctc/onnx_model.py', '/app/pretrained_onnx_model.py')
    .add_local_file(HERE / 'scripts/evaluation/pretrained_ctc_onnx.py', '/app/pretrained_ctc_onnx.py')
    .add_local_file(HERE / 'scripts/training/pretrained_ctc_stream.py', '/app/pretrained_ctc_stream.py')
    .add_local_file(HERE / 'scripts/evaluation/glm_asr_nano_dev_worker.py', '/app/glm_asr_nano_dev_worker.py'))
image = (base_image
    .add_local_dir(HERE / 'SAPC-template/utils', '/app/SAPC-template/utils')
    .add_local_file(HERE / 'scripts/training/pretrained_ctc_worker.py', '/app/pretrained_ctc_worker.py')
    .add_local_file(HERE / 'scripts/training/compact_ctc.py', '/app/compact_ctc.py')
    .add_local_file(HERE / 'scripts/training/compact_ctc_worker.py', '/app/compact_ctc_worker.py')
    .add_local_file(HERE / 'scripts/training/moonshine_refinement_utils.py', '/app/moonshine_refinement_utils.py')
    .add_local_file(HERE / 'scripts/evaluation/glm_asr_nano_dev_worker.py', '/app/glm_asr_nano_dev_worker.py')
    .add_local_file(HERE / 'scripts/training/pretrained_ctc_stream.py', '/app/pretrained_ctc_stream.py'))
score_image = (base_image.uv_pip_install('onnxruntime==1.23.2')
    .run_commands('git clone https://github.com/usnistgov/SCTK.git /opt/SCTK',
                  'git -C /opt/SCTK checkout 9688a26882a688132a5e414cadcb4c19b6fffaba',
                  'make -C /opt/SCTK config > /tmp/sctk.log 2>&1',
                  'make -C /opt/SCTK -j4 all >> /tmp/sctk.log 2>&1',
                  'make -C /opt/SCTK install >> /tmp/sctk.log 2>&1')
    .env({'PYTHONPATH': '/app:/app/SAPC-template/utils', 'CUDA_VISIBLE_DEVICES': ''})
    .add_local_dir(HERE / 'SAPC-template/utils', '/app/SAPC-template/utils')
    .add_local_file(HERE / 'SAPC-template/track2_starting_kit/local_decode.py', '/app/track2_decode.py')
    .add_local_file(HERE / 'scripts/training/compact_ctc.py', '/app/compact_ctc.py')
    .add_local_file(HERE / 'scripts/training/compact_ctc_worker.py', '/app/compact_ctc_worker.py')
    .add_local_file(HERE / 'scripts/training/moonshine_refinement_utils.py', '/app/moonshine_refinement_utils.py')
    .add_local_file(HERE / 'scripts/evaluation/glm_asr_nano_dev_worker.py', '/app/glm_asr_nano_dev_worker.py')
    .add_local_file(HERE / 'scripts/training/pretrained_ctc_stream.py', '/app/pretrained_ctc_stream.py'))
score_image = (score_image
    .add_local_file(HERE / 'scripts/evaluation/pretrained_ctc_cpu_worker.py', '/app/pretrained_ctc_cpu_worker.py')
    .add_local_file(HERE / 'submissions/track2/pretrained_ctc/model.py', '/app/pretrained_submission_model.py')
    .add_local_file(HERE / 'submissions/track2/pretrained_ctc/setup.sh', '/app/pretrained_setup.sh')
    .add_local_file(HERE / 'submissions/track2/pretrained_ctc/README.md', '/app/pretrained_README.md'))
optimized_score_image = (score_image
    .add_local_file(HERE / 'scripts/evaluation/pretrained_ctc_onnx.py', '/app/pretrained_ctc_onnx.py')
    .add_local_file(HERE / 'scripts/evaluation/pretrained_ctc_cpu_optimize.py', '/app/pretrained_ctc_cpu_optimize.py')
    .add_local_file(HERE / 'submissions/track2/pretrained_ctc/onnx_model.py', '/app/pretrained_onnx_model.py'))

BASE_ROOT=ROOT
ROOT=BASE_ROOT.parent/'indra_ctc_1m'
image=(image
    .add_local_file(HERE/'scripts/training/indra_ctc.py','/app/indra_ctc.py')
    .add_local_file(HERE/'scripts/training/indra_ctc_worker.py','/app/indra_ctc_worker.py'))
score_image=(optimized_score_image
    .add_local_file(HERE/'scripts/training/pretrained_ctc_worker.py','/app/pretrained_ctc_worker.py')
    .add_local_file(HERE/'scripts/training/indra_ctc.py','/app/indra_ctc.py')
    .add_local_file(HERE/'scripts/training/indra_ctc_worker.py','/app/indra_ctc_worker.py')
    .add_local_file(HERE/'scripts/evaluation/indra_ctc_cpu_worker.py','/app/indra_ctc_cpu_worker.py')
    .add_local_file(HERE/'submissions/track2/compact_ctc/indra_model.py','/app/indra_submission_model.py'))
image=image.add_local_file(HERE/'scripts/training/indra_ctc_handoff.py','/app/indra_ctc_handoff.py')


@app.function(image=image,cpu=(4,4),memory=(16384,16384),timeout=600,volumes=volumes,max_containers=1)
def prepare():
    from indra_ctc_worker import prepare as run
    runs.reload();return run(runs.commit)


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(49152,49152),timeout=10800,
              scaledown_window=5,volumes=volumes,max_containers=1)
def train():
    from indra_ctc_worker import benchmark,fit
    import shutil
    runs.reload()
    snapshot=ROOT/'source_snapshot_train';snapshot.mkdir(exist_ok=True)
    for filename in ('indra_ctc.py','indra_ctc_worker.py','pretrained_ctc_worker.py'):
        shutil.copy2('/app/'+filename,snapshot/filename)
    # Keep the 32GB shared features in the same host RAM for both phases.
    benchmark_report=benchmark(runs.commit)
    return {'benchmark':benchmark_report,'training':fit(runs.commit,seconds=9000)}


@app.function(image=score_image,cpu=(4,4),memory=(16384,16384),timeout=7200,volumes=volumes,max_containers=1)
def evaluate():
    from indra_ctc_cpu_worker import evaluate as run
    runs.reload();return run(runs.commit)


@app.function(image=score_image,cpu=(4,4),memory=(16384,16384),timeout=600,volumes=volumes,max_containers=1)
def preflight():
    import time
    import sys
    import torch
    import numpy as np
    from dataclasses import asdict
    from indra_ctc import IndraCTC,Config
    from indra_ctc_cpu_worker import export
    from compact_ctc import TextCodec
    import glm_asr_nano_dev_worker as official
    from track2_decode import read_wave
    from onnxruntime.quantization import QuantType,quantize_dynamic
    import importlib.util
    runs.reload();folder=ROOT/'preflight';folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(17)
    native=IndraCTC().eval()
    torch.save({'model':native.state_dict(),'config':asdict(native.config)},folder/'random.pt')
    report=export(folder/'random.pt',folder/'submission')
    package=folder/'submission';sys.path.insert(0,str(package))
    spec=importlib.util.spec_from_file_location('tiny_preflight',package/'model.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    runtime=module.Model(package);times=[];codec=TextCodec()
    with torch.inference_mode():
        for row in official.manifest_rows(3):
            audio=read_wave(row['audio_filepath'])
            features=runtime.frontend(audio)[:,:len(audio)//runtime.frontend.hop].T.copy()
            logits,lengths=native(torch.from_numpy(features)[None],torch.tensor([len(features)]))
            expected=codec.decode(logits[0,:int(lengths[0])].argmax(-1).tolist())
            for chunk in (1600,733):
                runtime.reset()
                for start in range(0,len(audio),chunk):
                    before=time.perf_counter();runtime.accept_chunk(audio[start:start+chunk]);times.append((time.perf_counter()-before)*1000)
                actual=runtime.input_finished()
                if actual!=expected:raise ValueError(f'Untrained tiny ONNX stream differs: {row["id"]} chunk={chunk} expected={expected!r} actual={actual!r}')
    quantize_dynamic(str(package/'model.onnx'),str(folder/'int8.onnx'),op_types_to_quantize=['MatMul','Gemm'],
                     per_channel=True,reduce_range=True,weight_type=QuantType.QInt8)
    import onnxruntime as ort
    engine=ort.InferenceSession(str(folder/'int8.onnx'),providers=['CPUExecutionProvider'])
    values=dict(zip(runtime.config['input_names'],[np.zeros((1,10,80),np.float32),*[np.zeros(s,np.float32) for s in runtime.config['state_shapes']]]))
    engine.run(None,{p.name:values[p.name] for p in engine.get_inputs()})
    report.update({'whole_stream_parity_cases':6,'random_weights_only':True,
                   'p50_ms':float(np.percentile(times,50)),'p95_ms':float(np.percentile(times,95)),
                   'onnx_bytes':(package/'model.onnx').stat().st_size,'int8_bytes':(folder/'int8.onnx').stat().st_size,
                   'scope':'Untrained architecture/runtime preflight; no ASR quality claim'})
    (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n');runs.commit();return report


@app.function(image=modal.Image.debian_slim(python_version='3.12'),cpu=.25,memory=512,
              timeout=21600,volumes={'/runs':runs},max_containers=1)
def launch():
    import time
    runs.reload();ROOT.mkdir(parents=True,exist_ok=True);marker=ROOT/'pipeline.json'
    if marker.exists():
        previous=json.loads(marker.read_text())
        archive=ROOT/'pipeline_before_dev_duration_fix.json'
        if previous['phase'] not in ('gpu_benchmark_and_training','failed') or (ROOT/'training/config.json').exists() or archive.exists():
            raise RuntimeError('Small-model training already started; inspect it before retrying')
        marker.replace(archive)

    state={'phase':'preparing','started_unix':time.time(),'total_experiment_budget_usd':30,
           'prior_work_reserve_usd':10,'large_model_ceiling_estimate_usd':8.5,
           'small_model_ceiling_estimate_usd':9.5,'unallocated_reserve_usd':2,
           'gpu_hard_seconds':10800,'gpu_soft_training_seconds':9000,
           'cpu_evaluation_hard_seconds':7200,'automatic_gpu_continuations':False,
           'budget_note':'Conservative resource/time caps; not an invoice; approximately $0.10 reserved for cancelled benchmark',
           'data':'Reuse shared 279349-record manifest, frontend cache and completed Cohere pass; report character-CTC exclusions'}
    def save():marker.write_text(json.dumps(state,indent=2)+'\n');runs.commit()
    save()
    try:
        if not (ROOT/'preflight/report.json').exists():raise RuntimeError('CPU ONNX/streaming preflight must pass before GPU allocation')
        state['data']=prepare.remote();runs.reload();state['phase']='gpu_benchmark_and_training';save()
        state['result']=train.remote();runs.reload();state['phase']='cpu_streaming_evaluation';save()
        state['evaluation']=evaluate.remote();runs.reload();state['phase']='complete';state['finished_unix']=time.time();save()
    except Exception as error:
        state['phase']='failed';state['error']=repr(error);save();raise
    return state


@app.function(image=image,cpu=(4,4),memory=(16384,16384),timeout=300,volumes=volumes,max_containers=1)
def repair_failed_dev():
    from indra_ctc_handoff import handoff
    runs.reload();return handoff(runs.commit)


@app.function(image=image,gpu='L40S',cpu=(8,8),memory=(49152,49152),timeout=9900,
              scaledown_window=5,volumes=volumes,max_containers=1)
def resume_train():
    from indra_ctc_worker import fit
    import shutil
    runs.reload();snapshot=ROOT/'source_snapshot_recovered';snapshot.mkdir(exist_ok=True)
    for filename in ('indra_ctc.py','indra_ctc_worker.py','pretrained_ctc_worker.py','indra_ctc_handoff.py'):
        shutil.copy2('/app/'+filename,snapshot/filename)
    return fit(runs.commit,seconds=9000)


@app.function(image=modal.Image.debian_slim(python_version='3.12'),cpu=.25,memory=512,
              timeout=21600,volumes={'/runs':runs},max_containers=1)
def recover():
    import time
    runs.reload();marker=ROOT/'pipeline.json';previous=json.loads(marker.read_text())
    archive=ROOT/'pipeline_failed_dev_import.json'
    if previous['phase']!='failed' or 'normalize_hyp' not in previous.get('error','') or archive.exists():
        raise RuntimeError('Only the inspected failed Dev import run can recover here')
    marker.replace(archive)
    state={**previous,'phase':'cpu_recovery_validation','recovered_unix':time.time(),
           'remaining_gpu_hard_seconds':9900,'automatic_gpu_continuations':False}
    def save():marker.write_text(json.dumps(state,indent=2)+'\n');runs.commit()
    save()
    try:
        state['handoff']=repair_failed_dev.remote();runs.reload();state['phase']='gpu_training';save()
        state['training']=resume_train.remote();runs.reload();state['phase']='cpu_streaming_evaluation';save()
        state['evaluation']=evaluate.remote();runs.reload();state['phase']='complete';state['finished_unix']=time.time();save()
    except Exception as error:
        state['phase']='failed';state['error']=repr(error);save();raise
    return state


@app.local_entrypoint()
def main(action:str='launch'):
    if action=='launch':result=launch.remote()
    elif action=='prepare':result=prepare.remote()
    elif action=='evaluate':result=evaluate.remote()
    elif action=='preflight':result=preflight.remote()
    elif action=='recover':result=recover.remote()
    else:raise ValueError('Choose launch, prepare or evaluate')
    out=HERE/'artifacts/compact_ctc/indra_ctc_1m';out.mkdir(parents=True,exist_ok=True)
    (out/(action+'.json')).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
