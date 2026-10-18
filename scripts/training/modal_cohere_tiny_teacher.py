"""Generate a bounded Train-only Cohere distillation pilot on L40S."""
from pathlib import Path
import json
import modal

HERE=Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
app=modal.App('sapc2-cohere-to-moonshine-tiny-teacher')
runs=modal.Volume.from_name('sapc2-training-runs',create_if_missing=False)
prepared=modal.Volume.from_name('sapc2-prepared',create_if_missing=False)
source=modal.Volume.from_name('research-release',create_if_missing=False)
image=(modal.Image.debian_slim(python_version='3.12')
       .uv_pip_install('torch==2.9.1','transformers==5.16.1','tokenizers==0.23.2',
                       'numpy==2.2.6','librosa==0.11.0','soundfile==0.13.1','sentencepiece==0.2.1',
                       'protobuf==6.33.5','safetensors==0.8.0','huggingface-hub==1.28.0')
       .env({'PYTHONPATH':'/app:/app/SAPC-template/utils','HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false'})
       .add_local_dir(HERE/'SAPC-template/utils','/app/SAPC-template/utils')
       .add_local_file(HERE/'scripts/training/moonshine_tiny_utils.py','/app/moonshine_tiny_utils.py')
       .add_local_file(HERE/'scripts/training/cohere_tiny_teacher_worker.py','/app/cohere_tiny_teacher_worker.py')
       .add_local_file(HERE/'scripts/evaluation/quick_dev_eval.py','/app/quick_dev_eval.py'))


@app.function(image=image,gpu='L40S',cpu=12,memory=65536,timeout=4*3600,
              volumes={'/runs':runs,'/prepared':prepared,'/source':source},max_containers=1,retries=1)
def generate(count=4096):
    runs.reload()
    from cohere_tiny_teacher_worker import run
    return run(runs.commit,count)


@app.local_entrypoint()
def main(count:int=4096):
    result=generate.remote(count)
    out=HERE/'artifacts/moonshine_tiny'; out.mkdir(parents=True,exist_ok=True)
    (out/'teacher_pilot.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
