"""Pinned Cohere parent image recipe with fast edit-distance scoring added before mounts."""
import modal


def cohere_image(here):
    image=(modal.Image.debian_slim(python_version='3.12')
        .uv_pip_install('torch==2.9.1','transformers==5.16.1','tokenizers==0.23.2',
            'safetensors==0.8.0','accelerate==1.14.0','peft==0.20.0',
            'numpy==2.2.6','librosa==0.11.0','soundfile==0.13.1',
            'scipy==1.17.1','huggingface-hub==1.28.0','sentencepiece==0.2.1',
            'protobuf==6.33.5','torchmetrics==1.8.2','lightning-utilities==0.15.2','nvidia-ml-py==13.580.82')
        .apt_install('build-essential','git')
        .run_commands('git clone https://github.com/usnistgov/SCTK.git /opt/SCTK',
            'git -C /opt/SCTK checkout 9688a26882a688132a5e414cadcb4c19b6fffaba',
            'make -C /opt/SCTK config','make -C /opt/SCTK -j4 all > /opt/sctk-build.log 2>&1',
            'make -C /opt/SCTK install >> /opt/sctk-build.log 2>&1')
        .env({'PYTHONPATH':'/app:/app/SAPC-template/utils','HF_HUB_OFFLINE':'1',
            'TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'8','CUBLAS_WORKSPACE_CONFIG':':4096:8'})
        .uv_pip_install('rapidfuzz==3.14.3')
        .add_local_dir(here/'SAPC-template/utils','/app/SAPC-template/utils'))
    for name in ('cohere_lora_worker.py','cohere_transcribe_worker.py','moonshine_refinement_utils.py'):
        image=image.add_local_file(here/'scripts/training'/name,'/app/'+name)
    for name in ('glm_asr_nano_dev_worker.py','quick_dev_eval.py'):
        image=image.add_local_file(here/'scripts/evaluation'/name,'/app/'+name)
    return image.add_local_file(here/'submissions/track1/cohere_full/cohere_decoding.py','/app/cohere_decoding.py')
