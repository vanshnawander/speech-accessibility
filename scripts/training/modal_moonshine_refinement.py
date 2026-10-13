"""Audit, smoke-test, compare optimizers, and launch full Moonshine Train fitting."""
from pathlib import Path
import json
import modal

HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
app = modal.App('sapc2-moonshine-train-fit-v1')
runs = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)
prepared = modal.Volume.from_name('sapc2-prepared', create_if_missing=False)
source = modal.Volume.from_name('research-release', create_if_missing=False)
image = (modal.Image.debian_slim(python_version='3.12')
         .uv_pip_install('torch==2.9.1', 'torchaudio==2.9.1', 'torchvision==0.24.1',
                         'transformers==5.16.1', 'tokenizers==0.23.2', 'safetensors==0.8.0',
                         'accelerate==1.14.0', 'numpy==2.2.6', 'librosa==0.11.0',
                         'soundfile==0.13.1', 'scipy==1.17.1', 'huggingface-hub==1.28.0')
         .env({'PYTHONPATH': '/app:/app/SAPC-template/utils', 'HF_HUB_OFFLINE': '1',
               'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '12'})
         .add_local_dir(HERE / 'SAPC-template/utils', '/app/SAPC-template/utils')
         .add_local_file(HERE / 'scripts/evaluation/quick_dev_eval.py', '/app/quick_dev_eval.py')
         .add_local_file(HERE / 'external/soap_optimizer/soap.py', '/app/soap.py'))
for filename in ('moonshine_streaming_train_worker.py', 'moonshine_refinement_utils.py',
                 'moonshine_refinement_worker.py'):
    image = image.add_local_file(HERE / 'scripts/training' / filename, '/app/' + filename)
volumes = {'/runs': runs, '/prepared': prepared, '/source': source}


@app.function(image=image, cpu=8, memory=16384, timeout=3600, volumes=volumes)
def audit():
    """Prepare tokenized data and validate Train/heldout provenance and audio paths."""
    from moonshine_refinement_worker import prepare
    return prepare(runs.commit)


@app.function(image=image, gpu='L40S', cpu=12, memory=65536, timeout=24 * 3600, volumes=volumes)
def train(method='adamw', pilot=False, pilot_steps=40, max_epochs=8,
          run_name='main', budget_seconds=21 * 3600, auto_resume=True):
    """Run a resumable L40S training slice and chain another slice when necessary."""
    from moonshine_refinement_worker import run, atomic_json, ROOT
    result = run(runs.commit, method=method, pilot=pilot, pilot_steps=pilot_steps,
                 max_epochs=max_epochs, run_name=run_name, budget_seconds=budget_seconds)
    if result['status'] == 'time_slice' and auto_resume:
        call = train.spawn(method=method, pilot=pilot, pilot_steps=pilot_steps,
                           max_epochs=max_epochs, run_name=run_name, auto_resume=True)
        atomic_json(Path(result['run_dir']) / 'next_call.json', {'function_call_id': call.object_id})
        runs.commit()
        result['next_call_id'] = call.object_id
    return result


@app.function(image=image, gpu='L40S', cpu=12, memory=65536, timeout=6 * 3600, volumes=volumes)
def smoke(method='adamw'):
    """Test a committed interruption followed by exact optimizer/sampler restoration."""
    from moonshine_refinement_worker import run
    first = run(runs.commit, method=method, pilot=True, pilot_steps=4,
                run_name='smoke_resume_v2', budget_seconds=1)
    final = run(runs.commit, method=method, pilot=True, pilot_steps=4,
                run_name='smoke_resume_v2', budget_seconds=5 * 3600)
    if final['completed_step'] != 4 or final['last_eval']['dev']['records'] != 200:
        raise RuntimeError('Smoke did not complete four updates and Dev200 scoring')
    return {'method': method, 'first_saved_step': first['completed_step'],
            'final': final, 'resume_passed': True}


@app.function(image=image, cpu=2, memory=4096, timeout=6 * 3600, volumes=volumes)
def launch(pilot_steps=40, max_epochs=8):
    """Run paired pilots, record a provisional optimizer decision, and start full fitting."""
    from moonshine_refinement_worker import atomic_json, ROOT
    runs.reload()
    if (ROOT / 'launch_v2.json').exists():
        return json.loads((ROOT / 'launch_v2.json').read_text())
    smoke_needed = []
    for method in ('adamw', 'soap'):
        smoke_result = ROOT / 'pilots/smoke_resume_v2' / method / 'result.json'
        if not smoke_result.exists():
            smoke_needed.append(method)
            continue
        evidence = json.loads(smoke_result.read_text())
        if evidence['completed_step'] != 4 or evidence['status'] == 'time_slice':
            smoke_needed.append(method)
    smoke_calls = {method: smoke.spawn(method) for method in smoke_needed}
    for method, call in smoke_calls.items():
        evidence = call.get()
        if not evidence['resume_passed']:
            raise RuntimeError(f'{method} GPU recovery smoke failed')
    calls = {method: train.spawn(method=method, pilot=True, pilot_steps=pilot_steps,
                                 run_name=f'paired_{pilot_steps}_v2', auto_resume=False)
             for method in ('adamw', 'soap')}
    results, errors = {}, {}
    for method, call in calls.items():
        try:
            results[method] = call.get()
        except Exception as error:
            errors[method] = repr(error)
    if not results:
        raise RuntimeError(f'Both optimizers failed: {errors}')
    eligible = {method: result for method, result in results.items()
                if result['last_eval']['dev']['cer'] <= result['baseline']['dev']['cer'] + .01
                and result['last_eval']['heldout_nll'] <= result['baseline']['heldout_nll'] * 1.03}
    candidates = eligible or results
    winner = min(candidates, key=lambda method: candidates[method]['last_eval']['train_probe_nll'])
    call = train.spawn(method=winner, max_epochs=max_epochs, run_name='full_fit_v2')
    decision = {'provisional_optimizer': winner, 'pilot_results': results, 'pilot_errors': errors,
                'selection': 'minimum Train-probe NLL with Dev CER and heldout-loss guardrails when available',
                'pilot_guardrails_satisfied': bool(eligible), 'candidate_optimizers': list(candidates),
                'full_training_call_id': call.object_id, 'max_epochs': max_epochs,
                'train_fit_target_nll': .03, 'dev_stops_training': False}
    atomic_json(ROOT / 'launch_v2.json', decision)
    runs.commit()
    print(json.dumps(decision, indent=2), flush=True)
    return decision


@app.function(image=image, cpu=1, memory=2048, timeout=120, volumes=volumes)
def status():
    """Read durable evaluation, checkpoint, and progress records without a GPU."""
    from moonshine_refinement_worker import ROOT
    runs.reload()
    result = {}
    for path in ROOT.rglob('result.json'):
        result[str(path.relative_to(ROOT))] = json.loads(path.read_text())
    for path in ROOT.rglob('events.jsonl'):
        lines = path.read_text().splitlines()
        if lines:
            result[str(path.relative_to(ROOT))] = json.loads(lines[-1])
    for directory in (ROOT / 'training').glob('*/adamw'):
        evaluations = sorted(directory.glob('eval_*.json'))
        result[str(directory.relative_to(ROOT)) + '/recent_evaluations'] = [
            json.loads(path.read_text()) for path in evaluations[-3:]]
    if (ROOT / 'launch_v2.json').exists():
        result['launch'] = json.loads((ROOT / 'launch_v2.json').read_text())
    return result


@app.local_entrypoint()
def main(action: str = 'audit', pilot_steps: int = 40, max_epochs: int = 8):
    """Save audit/smoke/launch/status evidence locally; launch uses detached Modal runs."""
    if action == 'audit':
        result = audit.remote()
    elif action == 'smoke':
        # Use separate GPU processes so each optimizer's peak allocation is meaningful.
        calls = {method: smoke.spawn(method) for method in ('adamw', 'soap')}
        result = {method: call.get() for method, call in calls.items()}
    elif action == 'launch':
        audit.remote()
        result = launch.remote(pilot_steps, max_epochs)
    elif action == 'status':
        result = status.remote()
    elif action == 'resume':
        result = resume.remote()
    else:
        raise ValueError('action must be audit, smoke, launch, status, or resume')
    output = HERE / 'artifacts/moonshine_refinement'
    output.mkdir(parents=True, exist_ok=True)
    (output / f'{action}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


@app.function(image=image, cpu=1, memory=2048, timeout=120, volumes=volumes)
def resume():
    """Continue the existing full run without repeating pilot selection."""
    from moonshine_refinement_worker import ROOT, atomic_json
    import time
    runs.reload()
    directory = ROOT/'training/full_fit_v2/adamw'
    if not (directory/'trainer.pt').is_file():
        raise RuntimeError('Existing durable trainer checkpoint is required')
    config = json.loads((directory/'config.json').read_text())
    if (directory/'result.json').is_file():
        result = json.loads((directory/'result.json').read_text())
        if result['status'] != 'time_slice':
            return {'already_finished': True, 'result': result}
    call = train.spawn(method='adamw',run_name='full_fit_v2',max_epochs=config['max_epochs'])
    result = {'function_call_id':call.object_id,'run_dir':str(directory),
              'resume_time_unix':time.time(),'optimizer':'adamw'}
    atomic_json(directory/f'resume_{time.time_ns()}.json',result)
    runs.commit()
    return result
