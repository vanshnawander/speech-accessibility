"""Independent, bounded CPU export/scoring of the two trained CTC students.

This app contains no GPU functions and does not reconstruct a training launcher.
Run with --action main-evaluate, main-optimize, small-evaluate, main-qualify or
small-qualify after the corresponding immutable training export is committed.
"""
import json
from pathlib import Path

import modal


HERE=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
ROOT=Path('/runs/experiments/compact_ctc_20261016_v1')
app=modal.App('sapc2-ctc-cpu-finalize')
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
    .env({'PYTHONPATH':'/app:/app/SAPC-template/utils','CUDA_VISIBLE_DEVICES':'',
          'TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'1',
          'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'})
    .add_local_dir(HERE/'SAPC-template/utils','/app/SAPC-template/utils')
    .add_local_file(HERE/'SAPC-template/track2_starting_kit/local_decode.py','/app/track2_decode.py'))
for name in ('compact_ctc.py','compact_ctc_worker.py','moonshine_refinement_utils.py',
             'pretrained_ctc_worker.py','pretrained_ctc_stream.py','indra_ctc.py','indra_ctc_worker.py'):
    image=image.add_local_file(HERE/'scripts/training'/name,'/app/'+name)
for name in ('pretrained_ctc_cpu_worker.py','pretrained_ctc_cpu_optimize.py',
             'indra_ctc_cpu_worker.py','pretrained_ctc_onnx.py',
             'ctc_full_dev_cpu_worker.py','glm_asr_nano_dev_worker.py','ctc_cpu_package_finalize.py'):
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


@app.function(image=image,cpu=(8,8),memory=(32768,32768),timeout=7200,
              volumes=volumes,max_containers=1)
def main_evaluate():
    require_cpu();runs.reload()
    from pretrained_ctc_cpu_worker import evaluate
    return evaluate(runs.commit)


@app.function(image=image,cpu=(4,4),memory=(16384,16384),timeout=7200,
              volumes=volumes,max_containers=1)
def main_optimize():
    require_cpu();runs.reload()
    from pretrained_ctc_cpu_optimize import optimize
    return optimize(runs.commit)


@app.function(image=image,cpu=(4,4),memory=(16384,16384),timeout=3600,
              volumes=volumes,max_containers=1)
def main_package_latency():
    require_cpu();runs.reload()
    from ctc_cpu_package_finalize import finalize,digest
    root=ROOT/'pretrained_medium'
    report=json.loads((root/'cpu_optimized/report.json').read_text())
    exported=json.loads((root/'training/export.json').read_text())
    if report['weights_sha256']!=exported['selected_sha256'] or digest(root/'training/selected.nemo')!=report['weights_sha256']:
        raise ValueError('CPU package accuracy belongs to a different selected checkpoint')
    return finalize(root/'cpu_optimized',runs.commit)


@app.function(image=image,cpu=(4,4),memory=(16384,16384),timeout=7200,
              volumes=volumes,max_containers=1)
def small_evaluate():
    require_cpu();runs.reload()
    from indra_ctc_cpu_worker import evaluate
    return evaluate(runs.commit)


@app.function(image=image,cpu=(4,4),memory=(16384,16384),timeout=7200,
              volumes=volumes,max_containers=1)
def main_qualify():
    require_cpu();runs.reload()
    from ctc_full_dev_cpu_worker import qualify
    return qualify(ROOT/'pretrained_medium/cpu_optimized',runs.commit)


@app.function(image=image,cpu=(4,4),memory=(16384,16384),timeout=7200,
              volumes=volumes,max_containers=1)
def small_qualify():
    require_cpu();runs.reload()
    from ctc_full_dev_cpu_worker import qualify
    return qualify(ROOT/'indra_ctc_1m/evaluation',runs.commit)


@app.local_entrypoint()
def main(action:str='main-optimize'):
    actions={'main-evaluate':main_evaluate,'main-optimize':main_optimize,
             'main-package-latency':main_package_latency,
             'small-evaluate':small_evaluate,'main-qualify':main_qualify,'small-qualify':small_qualify}
    if action not in actions:raise ValueError('Choose '+', '.join(actions))
    result=actions[action].remote()
    out=HERE/'artifacts/compact_ctc/cpu_finalize';out.mkdir(parents=True,exist_ok=True)
    (out/(action+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
