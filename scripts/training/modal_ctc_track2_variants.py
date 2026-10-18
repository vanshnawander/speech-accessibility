"""Export and qualify immutable current 1M/2M/5M snapshots on CPU only."""
import json
from pathlib import Path

import modal


HERE=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
ROOT=Path('/runs/experiments/compact_ctc_20261016_v1')
app=modal.App('sapc2-ctc-track2-variants')
runs=modal.Volume.from_name('sapc2-training-runs',create_if_missing=False)
volumes={'/runs':runs,
         '/prepared':modal.Volume.from_name('sapc2-prepared',create_if_missing=False),
         '/source':modal.Volume.from_name('research-release',create_if_missing=False)}

# Keep this explicit recipe identical locally and remotely. All package installs
# and SCTK compilation happen before adding the source mounts.
image=(modal.Image.debian_slim(python_version='3.12')
    .apt_install('libsndfile1','sox','git','build-essential')
    .uv_pip_install('torch==2.9.1','torchaudio==2.9.1','torchvision==0.24.1',
                    'nemo_toolkit[asr]==2.7.0','numpy==2.2.6',
                    'transformers==4.57.6','protobuf==5.29.5','nvidia-ml-py==13.580.82')
    .uv_pip_install('onnxruntime==1.23.2','sentencepiece==0.2.1','threadpoolctl==3.6.0')
    .run_commands('git clone https://github.com/usnistgov/SCTK.git /opt/SCTK',
                  'git -C /opt/SCTK checkout 9688a26882a688132a5e414cadcb4c19b6fffaba',
                  'make -C /opt/SCTK config > /tmp/sctk.log 2>&1',
                  'make -C /opt/SCTK -j4 all >> /tmp/sctk.log 2>&1',
                  'make -C /opt/SCTK install >> /tmp/sctk.log 2>&1')
    .env({'PYTHONPATH':'/app:/app/current_track2_utils:/app/SAPC-template/utils','CUDA_VISIBLE_DEVICES':'',
          'TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1',
          'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'})
    .add_local_dir(HERE/'SAPC-template/utils','/app/SAPC-template/utils')
    .add_local_file(HERE/'artifacts/compact_ctc/track2_official/track2_starting_kit/local_decode.py','/app/track2_decode.py')
    .add_local_dir(HERE/'artifacts/compact_ctc/track2_official/utils','/app/current_track2_utils')
    .add_local_file(HERE/'artifacts/compact_ctc/track2_official/source.json','/app/track2_official_source.json'))
for name in ('compact_ctc.py','compact_ctc_worker.py','moonshine_refinement_utils.py',
             'pretrained_ctc_worker.py','pretrained_ctc_stream.py','indra_ctc.py','indra_ctc_worker.py'):
    image=image.add_local_file(HERE/'scripts/training'/name,'/app/'+name)
for name in ('pretrained_ctc_cpu_worker.py','pretrained_ctc_cpu_optimize.py',
             'indra_ctc_cpu_worker.py','pretrained_ctc_onnx.py',
             'ctc_full_dev_cpu_worker.py','glm_asr_nano_dev_worker.py','ctc_cpu_package_finalize.py',
             'ctc_track2_variants.py','ctc_track2_contract.py'):
    image=image.add_local_file(HERE/'scripts/evaluation'/name,'/app/'+name)
for source,target in (
    ('submissions/track2/pretrained_ctc/model.py','pretrained_submission_model.py'),
    ('submissions/track2/pretrained_ctc/onnx_model.py','pretrained_onnx_model.py'),
    ('submissions/track2/pretrained_ctc/setup.sh','pretrained_setup.sh'),
    ('submissions/track2/pretrained_ctc/README.md','pretrained_README.md'),
    ('submissions/track2/compact_ctc/indra_model.py','indra_submission_model.py')):
    image=image.add_local_file(HERE/source,'/app/'+target)


def require_cpu():
    import os
    import torch
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or torch.cuda.is_available():
        raise RuntimeError('CTC finalization requires CPU-only execution')


@app.function(image=image,cpu=(4,4),memory=(16384,16384),timeout=7200,
              volumes=volumes,max_containers=3,retries=0)
def package(variant,checkpoint_sha=None):
    require_cpu(); runs.reload()
    from ctc_track2_variants import evaluate
    return evaluate(variant,runs.commit,checkpoint_sha=checkpoint_sha)


@app.function(image=image,cpu=(4,4),memory=(16384,16384),timeout=7200,
              volumes=volumes,max_containers=1,retries=0)
def package_latest(variant,reference):
    require_cpu(); runs.reload()
    from ctc_track2_variants import snapshot_latest_native,evaluate,read
    root=snapshot_latest_native(variant,reference,commit=runs.commit)
    identity=read(root/'snapshot.json')
    result=evaluate(variant,runs.commit,checkpoint_sha=identity['weights_sha256'])
    return {**result,'checkpoint_snapshot':identity,'candidate_root':str(root)}


@app.function(image=image,cpu=(4,4),memory=(16384,16384),timeout=900,
              volumes=volumes,max_containers=3,retries=0)
def smoke(variant):
    require_cpu(); runs.reload()
    from ctc_track2_variants import snapshot,digest,write
    root=snapshot(variant,commit=runs.commit)
    if variant=='1m':
        import indra_ctc_cpu_worker as worker
        worker.ROOT=root
        report=worker.export(root/'training/selected.pt',root/'cpu_export_smoke')
    else:
        from pretrained_ctc_onnx import lite_smoke
        report=lite_smoke(root/'training/selected.nemo',root/'cpu_export_smoke',context=0)
    report.update({'variant':variant,'snapshot':str(root),'gpu_used':False})
    write(root/'cpu_export_smoke/report.json',report);runs.commit()
    return report


@app.local_entrypoint()
def main(variant:str='all',action:str='smoke',checkpoint_sha:str='',recovery_pointer:str=''):
    if variant not in ('all','1m','2m','5m'):raise ValueError('Choose all, 1m, 2m or 5m')
    if action not in ('smoke','package'):raise ValueError('Choose smoke or package')
    if checkpoint_sha and (variant=='all' or action!='package'):
        raise ValueError('A pinned snapshot requires one variant and --action package')
    if recovery_pointer:
        if variant not in ('2m','5m') or action!='package' or checkpoint_sha:
            raise ValueError('A recovery pointer requires one native variant and --action package')
        reference=json.loads(Path(recovery_pointer).read_text())
        result=package_latest.remote(variant,reference)
        out=HERE/'artifacts/compact_ctc/latest_packages';out.mkdir(parents=True,exist_ok=True)
        target=out/(variant+'_step'+str(reference['step'])+'.json')
        target.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result,indent=2),flush=True)
        return
    variants=('1m','2m','5m') if variant=='all' else (variant,)
    function=smoke if action=='smoke' else package
    # Run independent CPU jobs concurrently; training containers stay untouched.
    calls=[(v,function.spawn(v,checkpoint_sha=checkpoint_sha or None) if action=='package'
            else function.spawn(v)) for v in variants]
    out=HERE/'artifacts/compact_ctc/track2_variants';out.mkdir(parents=True,exist_ok=True)
    failed=[]
    for name,call in calls:
        try:result=call.get()
        except Exception as error:
            result={'ready_for_submission':False,'error':str(error)};failed.append(name)
        (out/(name+'_'+action+'.json')).write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({'variant':name,'action':action,'result':result}),flush=True)
    if failed:raise RuntimeError('CPU qualification failed for: '+', '.join(failed))
