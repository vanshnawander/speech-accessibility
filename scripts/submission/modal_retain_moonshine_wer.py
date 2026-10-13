"""Retain future best-WER Moonshine weights without changing its running trainer."""
from pathlib import Path
import json
import time
import modal

app = modal.App('sapc2-moonshine-wer-checkpoint-retention')
HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
runs = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)
image = (modal.Image.debian_slim(python_version='3.11')
         .uv_pip_install('torch==2.9.1', 'torchaudio==2.9.1', 'torchvision==0.24.1',
                         index_url='https://download.pytorch.org/whl/cpu')
         .uv_pip_install('transformers==5.16.1', 'tokenizers==0.23.2', 'safetensors==0.8.0',
                         'huggingface-hub==1.28.0', 'numpy==2.2.6', 'librosa==0.11.0',
                         'soundfile==0.13.1', 'scipy==1.17.1')
         .env({'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'})
         .add_local_file(HERE / 'submissions/track2/moonshine/model.py', '/app/model.py')
         .add_local_file(HERE / 'submissions/track2/moonshine/setup.sh', '/app/setup.sh'))
TRAINING = Path('/runs/experiments/moonshine_refinement_v1/training/full_fit_v2/adamw')
FILES = ('model.safetensors', 'config.json', 'generation_config.json', 'preprocessor_config.json',
         'processor_config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json')


@app.function(image=image, cpu=2, memory=8192, timeout=24*3600, volumes={'/runs': runs})
def watch(deadline: float, budget_seconds: int = 21*3600):
    """Recover newly ranked WER checkpoints from two durable trainer generations.

    Historical weights already absent from both generations cannot be recovered.
    Write only a separate retention folder, preserving the running training code.
    """
    import gc
    import shutil
    import torch
    from transformers import MoonshineStreamingConfig, MoonshineStreamingForConditionalGeneration
    torch.set_num_threads(2)
    started = time.monotonic()
    retained = TRAINING/'retained_wer_models'
    retained.mkdir(exist_ok=True)
    attempted = set()
    while time.time() < deadline and time.monotonic()-started < budget_seconds:
        runs.reload()
        records = [json.loads(p.read_text()) for p in TRAINING.glob('eval_*.json')]
        top = sorted(records, key=lambda r: (r['dev']['wer'], r['dev']['cer']))[:5]
        missing = [r for r in top if not (TRAINING/f'dev_step_{r["step"]:06d}'/'model.safetensors').is_file()
                   and not (retained/f'dev_step_{r["step"]:06d}'/'model.safetensors').is_file()]
        # Only new evaluations can still be in the two recovery generations.
        newest = max((r['step'] for r in records), default=0)
        candidates = [r for r in missing if r['step'] >= newest-100 and r['step'] not in attempted]
        for record in candidates:
            recovered = False
            for name in ('trainer.pt', 'trainer.previous.pt'):
                trainer = TRAINING/name
                if not trainer.is_file():
                    continue
                state = torch.load(trainer, map_location='cpu', weights_only=False)
                if state['step'] != record['step']:
                    del state
                    gc.collect()
                    continue
                reference = next(p.parent for p in TRAINING.glob('dev_step_*/config.json')
                                 if all((p.parent/f).is_file() for f in FILES))
                config = MoonshineStreamingConfig.from_pretrained(str(reference), local_files_only=True)
                model = MoonshineStreamingForConditionalGeneration(config)
                model.load_state_dict(state['model'], strict=True)
                del state
                destination = retained/f'dev_step_{record["step"]:06d}'
                pending = destination.with_name(destination.name+'.pending')
                if pending.exists():
                    shutil.rmtree(pending)
                model.save_pretrained(str(pending), safe_serialization=True)
                for filename in FILES:
                    if filename != 'model.safetensors':
                        shutil.copy2(reference/filename, pending/filename)
                (pending/'retention.json').write_text(json.dumps(record, indent=2)+'\n')
                pending.rename(destination)
                del model
                gc.collect()
                runs.commit()
                print(json.dumps({'event':'best_wer_weights_retained','step':record['step'],
                                  'wer':record['dev']['wer'],'cer':record['dev']['cer']}), flush=True)
                recovered = True
                break
            if recovered:
                attempted.add(record['step'])
        result = TRAINING/'result.json'
        if result.is_file() and json.loads(result.read_text())['status'] != 'time_slice':
            return {'status':'training_finished','retained_steps':sorted(attempted)}
        time.sleep(15)
    if time.time() < deadline:
        call = watch.spawn(deadline)
        return {'status':'next_slice','call_id':call.object_id}
    return {'status':'watch_deadline','retained_steps':sorted(attempted)}


@app.local_entrypoint()
def main():
    """Start one detached CPU watcher for future WER candidates, capped at eight days."""
    call = watch.spawn(time.time()+8*24*3600)
    output = HERE/'artifacts/moonshine_refinement/wer_retention_watcher.json'
    output.write_text(json.dumps({'function_call_id':call.object_id,'deadline_days':8}, indent=2)+'\n')
    print(call.object_id)
