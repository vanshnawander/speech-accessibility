"""Modal-only Cohere ASR full training and verified Track 1 submissions.

launch: stage -> audit -> zero-shot/recovery tests -> parallel full Dev baseline
and eight-epoch full fitting -> best WER/CER full Dev -> verified ZIPs.
Use --action status for durable progress; the host never loads models or audio.
"""
import json
import os
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
REMOTE = Path('/runs/experiments/cohere_transcribe_20261012_v1')
app = modal.App('sapc2-cohere-transcribe-full')
source = modal.Volume.from_name('research-release', create_if_missing=False)
prepared = modal.Volume.from_name('sapc2-prepared', create_if_missing=False)
runs = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)
models = modal.Volume.from_name('sapc2-cohere-transcribe-model', create_if_missing=True)
volumes = {'/source': source, '/prepared': prepared, '/runs': runs, '/model': models}
cpu_image = modal.Image.debian_slim(python_version='3.12')

# Status/help should never build a CUDA image or read the user's Hub credential.
WORK = os.environ.get('SAPC_COHERE_REGISTER_WORK') == '1' or not modal.is_local()
if WORK:
    token = None
    if modal.is_local():
        from huggingface_hub import get_token
        token = get_token()
    if modal.is_local() and not token:
        raise RuntimeError('An authenticated Hub token is required to stage this gated model')
    # Preserve the same dependency graph when Modal reimports the module remotely.
    # The serialized local secret is hydrated there; no token is embedded in code.
    auth = [modal.Secret.from_dict({'HF_TOKEN': token or '__remote_hydrated_secret__'})]
    image = (modal.Image.debian_slim(python_version='3.12')
             .uv_pip_install('torch==2.9.1', 'transformers==5.16.1', 'tokenizers==0.23.2',
                             'safetensors==0.8.0', 'accelerate==1.14.0', 'numpy==2.2.6',
                             'librosa==0.11.0', 'soundfile==0.13.1', 'scipy==1.17.1',
                             'huggingface-hub==1.28.0', 'sentencepiece==0.2.1', 'protobuf==6.33.5',
                             'torchmetrics==1.8.2', 'lightning-utilities==0.15.2')
             .apt_install('build-essential', 'git')
             .run_commands('git clone https://github.com/usnistgov/SCTK.git /opt/SCTK',
                           'git -C /opt/SCTK checkout 9688a26882a688132a5e414cadcb4c19b6fffaba',
                           'make -C /opt/SCTK config',
                           'make -C /opt/SCTK -j4 all > /opt/sctk-build.log 2>&1',
                           'make -C /opt/SCTK install >> /opt/sctk-build.log 2>&1')
             .env({'PYTHONPATH': '/app:/app/SAPC-template/utils', 'TOKENIZERS_PARALLELISM': 'false'})
             .add_local_file(ROOT / 'scripts/training/cohere_transcribe_worker.py', '/app/cohere_transcribe_worker.py')
             .add_local_file(ROOT / 'scripts/training/moonshine_refinement_utils.py', '/app/moonshine_refinement_utils.py')
             .add_local_file(ROOT / 'scripts/evaluation/glm_asr_nano_dev_worker.py', '/app/glm_asr_nano_dev_worker.py')
             .add_local_file(ROOT / 'scripts/evaluation/quick_dev_eval.py', '/app/quick_dev_eval.py')
             .add_local_file(ROOT / 'submissions/track1/cohere_full/cohere_decoding.py', '/app/cohere_decoding.py')
             .add_local_dir(ROOT / 'SAPC-template/utils', '/app/SAPC-template/utils'))
    # Execute the actual submission setup script, including its base-interpreter
    # import checks. These files are copied at build time, not merely mounted.
    package_image = (modal.Image.debian_slim(python_version='3.11')
                     .apt_install('python3-venv')
                     .add_local_file(ROOT / 'submissions/track1/cohere_full/model.py', '/app/submission/model.py', copy=True)
                     .add_local_file(ROOT / 'submissions/track1/cohere_full/setup.sh', '/app/submission/setup.sh', copy=True)
                     .add_local_file(ROOT / 'submissions/track1/cohere_full/cohere_decoding.py', '/app/submission/cohere_decoding.py', copy=True)
                     .run_commands('bash /app/submission/setup.sh')
                     .env({'PYTHONPATH': '/app:/app/SAPC-template/utils', 'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'})
                     .add_local_file(ROOT / 'scripts/training/cohere_transcribe_worker.py', '/app/cohere_transcribe_worker.py')
                     .add_local_file(ROOT / 'scripts/training/moonshine_refinement_utils.py', '/app/moonshine_refinement_utils.py')
                     .add_local_file(ROOT / 'scripts/evaluation/glm_asr_nano_dev_worker.py', '/app/glm_asr_nano_dev_worker.py')
                     .add_local_file(ROOT / 'submissions/track1/cohere_full/cohere_decoding.py', '/app/cohere_decoding.py')
                     .add_local_file(ROOT / 'scripts/submission/cohere_package_worker.py', '/app/cohere_package_worker.py'))

    @app.function(image=image, cpu=4, memory=16384, timeout=7200,
                  volumes={'/model': models}, secrets=auth)
    def stage():
        from cohere_transcribe_worker import stage as worker
        return worker(models.commit)

    @app.function(image=image, cpu=8, memory=32768, timeout=7200, volumes=volumes)
    def audit():
        from cohere_transcribe_worker import prepare
        return prepare(runs.commit)

    @app.function(image=image, gpu='H100', cpu=16, memory=131072,
                  timeout=24 * 3600, volumes=volumes, max_containers=1)
    def fit(run_name='full_adamw_v1', smoke=False, stop_after=0, max_epochs=8, auto_resume=True):
        from cohere_transcribe_worker import train, write_json
        result = train(runs.commit, run_name=run_name, smoke=smoke,
                       stop_after=stop_after, max_epochs=max_epochs)
        if not smoke and auto_resume:
            if result['state'] == 'time_slice':
                call = fit.spawn(run_name=run_name, max_epochs=max_epochs, auto_resume=True)
                write_json(REMOTE / 'training' / run_name / 'continuation.json', {'function_call_id': call.object_id})
                runs.commit()
            elif result['state'] in ('complete', 'fit_target_reached'):
                call = finish.spawn(run_name)
                write_json(REMOTE / 'finish_call.json', {'function_call_id': call.object_id})
                runs.commit()
        return result

    @app.function(image=image, gpu='A100-80GB', cpu=12, memory=65536,
                  timeout=24 * 3600, volumes=volumes, max_containers=1)
    def decode(selection='baseline', limit=32, batch_size=16):
        from cohere_transcribe_worker import decode as worker
        return worker(runs.commit, selection, limit, batch_size)

    @app.function(image=image, cpu=8, memory=32768, timeout=7200, volumes=volumes)
    def score(selection='baseline', limit=32):
        from cohere_transcribe_worker import score as worker
        return worker(runs.commit, selection, limit)

    @app.function(image=package_image, gpu='A100-80GB', cpu=8, memory=65536,
                  timeout=7200, volumes=volumes, max_containers=1)
    def package(selection='baseline'):
        import sys
        sys.path.insert(0, '/opt/sapc_cohere_venv/lib/python3.11/site-packages')
        from cohere_package_worker import package as worker
        return worker(runs.commit, selection)

    @app.function(image=cpu_image, cpu=1, memory=2048, timeout=24 * 3600, volumes={'/runs': runs})
    def baseline_finalize():
        def note(phase, **values):
            runs.reload()
            path = REMOTE / 'baseline_workflow.json'
            pending = path.with_suffix('.next')
            pending.write_text(json.dumps({'phase': phase, **values}, indent=2))
            pending.replace(path)
            runs.commit()
        try:
            note('full_dev_decoding')
            decode.remote('baseline', 0, 16)
            note('full_dev_scoring')
            baseline = score.remote('baseline', 0)
            note('submission_packaging', wer=baseline['wer'], cer=baseline['cer'])
            archive = package.remote('baseline')
            note('complete', baseline=baseline, archive=archive)
            return {'baseline': baseline, 'archive': archive}
        except Exception as error:
            note('failed', error=repr(error))
            raise

    @app.function(image=cpu_image, cpu=1, memory=2048, timeout=24 * 3600, volumes={'/runs': runs})
    def pipeline(max_epochs=8):
        def record(phase, **values):
            path = REMOTE / 'workflow.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            pending = path.with_suffix('.next')
            pending.write_text(json.dumps({'phase': phase, **values}, indent=2))
            pending.replace(path)
            runs.commit()
        try:
            runs.reload()
            (REMOTE / 'launch.json').write_text(json.dumps({
                'state': 'launched', 'pipeline_call_id': modal.current_function_call_id(),
                'max_epochs': max_epochs}, indent=2))
            runs.commit()
            record('staging')
            staged = stage.remote()
            record('data_audit', model=staged)
            data = audit.remote()
            record('baseline_smoke', data=data)
            runs.reload()
            cached = REMOTE / 'evaluations/baseline/sample_32/status.json'
            saved = json.loads(cached.read_text()) if cached.exists() else {}
            scored = REMOTE / 'evaluations/baseline/sample_32/results.json'
            scored_records = json.loads(scored.read_text()).get('records') if scored.exists() else None
            complete_predictions = (saved.get('state') == 'decoded' and saved.get('completed_records') == 32)
            if not complete_predictions and scored_records != 32:
                decode.remote('baseline', 32, 8)
            sample = score.remote('baseline', 32)
            record('full_weight_recovery_smoke', sample=sample)
            runs.reload()
            smoke_result = REMOTE / 'training/smoke_full_v1/result.json'
            final = json.loads(smoke_result.read_text()) if smoke_result.exists() else {}
            if final.get('state') != 'complete' or final.get('step') != 4:
                first = fit.remote('smoke_full_v1', True, 2, 1, False)
                final = first if first['state'] == 'complete' else fit.remote('smoke_full_v1', True, 0, 1, False)
            if final['step'] != 4 or final.get('restore_evidence', {}).get('step') != 2:
                raise RuntimeError('Full-weight committed interruption/recovery failed')
            record('long_recording_smoke', sample=sample, smoke=final)
            decode.remote('baseline', -5, 1)
            longest = score.remote('baseline', -5)
            record('launching_full_training', sample=sample, longest=longest, smoke=final)
            baseline_call = baseline_finalize.spawn()
            call = fit.spawn(max_epochs=max_epochs)
            record('full_training', training_call_id=call.object_id,
                   baseline_call_id=baseline_call.object_id, sample=sample,
                   longest=longest, smoke=final, max_epochs=max_epochs)
            return {'training_call_id': call.object_id, 'baseline_call_id': baseline_call.object_id,
                    'sample': sample, 'longest': longest, 'smoke': final}
        except Exception as error:
            record('failed', error=repr(error))
            raise

    @app.function(image=cpu_image, cpu=1, memory=2048, timeout=24 * 3600, volumes={'/runs': runs})
    def finish(run_name='full_adamw_v1'):
        try:
            runs.reload()
            workflow = json.loads((REMOTE / 'workflow.json').read_text())
            if workflow.get('baseline_call_id'):
                modal.FunctionCall.from_id(workflow['baseline_call_id']).get()
            results = {}
            for selection in (run_name, run_name + '_cer'):
                decode.remote(selection, 0, 16)
                metrics = score.remote(selection, 0)
                archive = package.remote(selection)
                results[selection] = {'metrics': metrics, 'archive': archive}
            result = compare.remote(run_name)
            runs.reload()
            (REMOTE / 'completed_submissions.json').write_text(json.dumps(results, indent=2))
            (REMOTE / 'workflow.json').write_text(json.dumps({'phase': 'complete', 'submissions': results}, indent=2))
            runs.commit()
            return result
        except Exception as error:
            runs.reload()
            (REMOTE / 'workflow.json').write_text(json.dumps({'phase': 'final_evaluation_failed', 'error': repr(error)}))
            runs.commit()
            raise

    @app.function(image=image, cpu=1, memory=4096, volumes={'/runs': runs})
    def compare(selection='full_adamw_v1'):
        from cohere_transcribe_worker import comparison
        return comparison(runs.commit, selection)


@app.function(image=cpu_image, cpu=1, memory=4096, timeout=120, volumes={'/runs': runs})
def status():
    runs.reload()
    result = {}
    for relative in ('launch.json', 'workflow.json', 'baseline_workflow.json', 'data/report.json', 'comparison.json',
                     'completed_submissions.json', 'training/full_adamw_v1/latest.json',
                     'training/full_adamw_v1/config.json',
                     'training/full_adamw_v1/rankings.json', 'training/full_adamw_v1/result.json',
                     'training/smoke_full_v1/latest.json', 'evaluations/baseline/sample_32/results.json',
                     'evaluations/baseline/sample_-5/results.json', 'evaluations/baseline/full/status.json',
                     'evaluations/baseline/full/results.json', 'submissions/baseline/report.json'):
        path = REMOTE / relative
        if path.exists():
            result[relative] = json.loads(path.read_text())
    events = REMOTE / 'training/full_adamw_v1/events.jsonl'
    if events.exists():
        with events.open('rb') as stream:
            stream.seek(max(0, events.stat().st_size - 8192))
            lines = stream.read().splitlines()
        result['recent_training_updates'] = [json.loads(line) for line in lines[-3:]]
    return result or {'state': 'not_started'}


@app.function(image=cpu_image, cpu=1, volumes={'/runs': runs})
def reserve_launch(retry=False):
    runs.reload()
    REMOTE.mkdir(parents=True, exist_ok=True)
    path = REMOTE / 'launch.json'
    if path.exists():
        previous = json.loads(path.read_text())
        if not retry:
            return {'existing': previous}
        if previous.get('pipeline_call_id'):
            try:
                value = modal.FunctionCall.from_id(previous['pipeline_call_id']).get(timeout=0)
            except TimeoutError:
                raise RuntimeError('Pipeline is still live; refusing duplicate retry')
            except Exception as error:
                previous['terminal_error'] = type(error).__name__
            else:
                raise RuntimeError('Pipeline returned successfully; use status rather than retry')
        workflow = REMOTE / 'workflow.json'
        phase = json.loads(workflow.read_text()).get('phase') if workflow.exists() else None
        if phase in ('full_training', 'complete', 'final_evaluation_failed'):
            raise RuntimeError('Full training was already launched; retry would duplicate it')
        import time
        (REMOTE / f'launch_failed_{time.time_ns()}.json').write_text(json.dumps(previous, indent=2))
        path.unlink()
    with path.open('x') as stream:
        json.dump({'state': 'reserved'}, stream)
    runs.commit()
    return {'reserved': True}


@app.function(image=cpu_image, cpu=1, volumes={'/runs': runs})
def reserve_resume():
    runs.reload()
    folder = REMOTE / 'training/full_adamw_v1'
    if not (folder / 'latest.json').exists():
        raise RuntimeError('Main training has not saved a checkpoint; use pipeline status/retry')
    if (folder / 'result.json').exists():
        result = json.loads((folder / 'result.json').read_text())
        if result['state'] in ('complete', 'fit_target_reached'):
            return {'state': 'already_finished', 'result': result}
    calls = []
    workflow = json.loads((REMOTE / 'workflow.json').read_text())
    if workflow.get('training_call_id'):
        calls.append(workflow['training_call_id'])
    for path in (folder / 'continuation.json', folder / 'manual_resume.json'):
        if path.exists():
            calls.append(json.loads(path.read_text())['function_call_id'])
    if not calls:
        raise RuntimeError('No durable training call IDs; inspect live apps before recovery')
    for call_id in calls:
        try:
            modal.FunctionCall.from_id(call_id).get(timeout=0)
        except TimeoutError:
            raise RuntimeError('A trainer is still live; refusing duplicate resume')
        except Exception:
            pass  # A terminal failed/cancelled call can be resumed from its committed state.
    config = json.loads((folder / 'config.json').read_text())
    call = fit.spawn(max_epochs=config['max_epochs'])
    result = {'state': 'resumed', 'function_call_id': call.object_id,
              'max_epochs': config['max_epochs']}
    (folder / 'manual_resume.json').write_text(json.dumps(result, indent=2))
    runs.commit()
    return result


@app.local_entrypoint()
def main(action: str = 'status', selection: str = 'baseline', limit: int = 32,
         batch_size: int = 16, max_epochs: int = 8):
    if action == 'status':
        result = status.remote()
    elif not WORK:
        raise ValueError('Set SAPC_COHERE_REGISTER_WORK=1 to register work functions')
    elif action in ('launch', 'retry'):
        reservation = reserve_launch.remote(action == 'retry')
        if 'existing' in reservation:
            result = reservation
        else:
            call = pipeline.spawn(max_epochs)
            result = {'state': 'launched', 'pipeline_call_id': call.object_id, 'max_epochs': max_epochs}
    elif action == 'stage':
        result = stage.remote()
    elif action == 'audit':
        result = audit.remote()
    elif action == 'decode':
        result = decode.remote(selection, limit, batch_size)
    elif action == 'score':
        result = score.remote(selection, limit)
    elif action == 'package':
        result = package.remote(selection)
    elif action == 'resume':
        call = reserve_resume.spawn()
        result = {'resume_orchestration_call_id': call.object_id}
    elif action == 'finish':
        call = finish.spawn(selection)
        result = {'finish_call_id': call.object_id}
    else:
        raise ValueError('Unknown action: ' + action)
    output = ROOT / 'artifacts/cohere_transcribe'
    output.mkdir(parents=True, exist_ok=True)
    (output / f'{action}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
