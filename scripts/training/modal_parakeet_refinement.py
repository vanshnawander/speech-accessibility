"""Audit, smoke-test, compare optimizers, and launch full Parakeet Ultra Track 1 Train fitting."""
from pathlib import Path
import json
import modal

HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
app = modal.App('sapc2-parakeet-ultra-train-fit-v1')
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
                 'finetune_parakeet.py', 'full_finetune_parakeet.py',
                 'parakeet_refinement_utils.py', 'parakeet_refinement_backend.py', 'parakeet_tdt_dp.py',
                 'parakeet_refinement_worker.py'):
    image = image.add_local_file(HERE / 'scripts/training' / filename, '/app/' + filename)
volumes = {'/runs': runs, '/prepared': prepared, '/source': source}


@app.function(image=image, cpu=8, memory=16384, timeout=3600, volumes=volumes)
def audit():
    """Prepare tokenized data and validate Train/heldout provenance and audio paths."""
    from parakeet_refinement_worker import prepare
    return prepare(runs.commit)


@app.function(image=image, gpu='L40S', cpu=12, memory=65536, timeout=24 * 3600,
              max_containers=1, volumes=volumes)
def train(method='adamw', pilot=False, pilot_steps=40, max_epochs=8,
          run_name='main', budget_seconds=21 * 3600, auto_resume=True, precision='bf16'):
    """Run a resumable L40S training slice and chain another slice when necessary."""
    from parakeet_refinement_worker import run, atomic_json, ROOT
    result = run(runs.commit, method=method, pilot=pilot, pilot_steps=pilot_steps,
                 max_epochs=max_epochs, run_name=run_name, budget_seconds=budget_seconds, precision=precision)
    if result['status'] == 'time_slice' and auto_resume:
        call = train.spawn(method=method, pilot=pilot, pilot_steps=pilot_steps,
                           max_epochs=max_epochs, run_name=run_name, auto_resume=True, precision=precision)
        atomic_json(Path(result['run_dir']) / 'next_call.json', {'function_call_id': call.object_id})
        runs.commit()
        result['next_call_id'] = call.object_id
    return result


@app.function(image=image, gpu='L40S', cpu=12, memory=65536, timeout=6 * 3600, volumes=volumes)
def smoke(method='adamw'):
    """Test a committed interruption followed by exact optimizer/sampler restoration."""
    from parakeet_refinement_worker import run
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
    from parakeet_refinement_worker import atomic_json, ROOT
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
    if 'soap' in eligible and eligible['soap']['last_eval']['train_probe_nll'] <= min(r['last_eval']['train_probe_nll'] for r in candidates.values()) * 1.03:
        winner = 'soap'
    call = train.spawn(method=winner, max_epochs=max_epochs, run_name='full_fit_v2')
    decision = {'provisional_optimizer': winner, 'pilot_results': results, 'pilot_errors': errors,
                'selection': 'prefer requested SOAP within 3% of best Train loss if Dev CER and heldout guardrails pass; otherwise best eligible Train loss',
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
    from parakeet_refinement_worker import ROOT
    runs.reload()
    result = {}
    for path in ROOT.rglob('result.json'):
        result[str(path.relative_to(ROOT))] = json.loads(path.read_text())
    for path in ROOT.rglob('events.jsonl'):
        lines = path.read_text().splitlines()
        if lines:
            result[str(path.relative_to(ROOT))] = json.loads(lines[-1])
    for directory in (ROOT / 'training').glob('*/soap'):
        for path in directory.glob('full_train_epoch_*.progress.json'):
            result[str(path.relative_to(ROOT))] = json.loads(path.read_text())
        policy = directory/'evaluation_policy.json'
        if policy.exists():
            result[str(policy.relative_to(ROOT))] = json.loads(policy.read_text())
        evaluations = sorted(directory.glob('eval_*.json'))
        result[str(directory.relative_to(ROOT)) + '/recent_evaluations'] = [
            json.loads(path.read_text()) for path in evaluations[-3:]]
        history = []
        for path in evaluations:
            record = json.loads(path.read_text())
            history.append({key: record[key] for key in
                            ('step', 'train_probe_nll', 'heldout_nll', 'dev')})
        result[str(directory.relative_to(ROOT)) + '/evaluation_history'] = history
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
    elif action == 'controls-audit':
        result = controls_audit.remote()
    elif action == 'diagnose':
        result = diagnose.remote()
    elif action == 'precision-smoke':
        result = precision_smoke.remote()
    elif action == 'resume-fp32':
        evidence = json.loads((HERE/'artifacts/parakeet_refinement/precision-smoke.json').read_text())
        result = resume_fp32.remote(evidence)
    elif action == 'resume':
        result = resume_existing.remote()
    else:
        raise ValueError('Unknown action; use audit, smoke, launch, status, controls-audit, diagnose, precision-smoke, resume-fp32, or resume')
    output = HERE / 'artifacts/parakeet_refinement'
    output.mkdir(parents=True, exist_ok=True)
    (output / f'{action}.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


@app.function(image=image, gpu='L40S', cpu=12, memory=65536, timeout=3600, volumes=volumes)
def diagnose():
    """Compare complete native and optimized gradients on a copy of current weights."""
    import random
    import torch
    from concurrent.futures import ThreadPoolExecutor
    import parakeet_refinement_backend as backend
    from parakeet_refinement_worker import ROOT, SOURCE, read_cache, SEED
    runs.reload()
    checkpoint = ROOT/'training/full_fit_v2/soap/trainer.pt'
    if not checkpoint.is_file():
        raise RuntimeError('Await first durable 100-update checkpoint')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    saved_step = state['step']
    model = backend.load_model(SOURCE)
    model.load_state_dict(state['model'])
    del state
    # cuDNN needs training-mode RNN forwards to save backward intermediates.
    # Match the production policy (frozen BN statistics and zero dropout).
    backend.training_mode(model)
    rows = read_cache('train')
    random.Random(SEED).shuffle(rows)
    short = [r for r in rows[:4096] if 3 <= float(r['duration']) <= 8][:2]
    processor = backend.load_processor(SOURCE)
    with ThreadPoolExecutor(max_workers=2) as pool:
        inputs, labels = backend.collate(processor, short, pool, model.config.pad_token_id)
    # Remove BF16 rounding as a confounder when comparing every encoder gradient.
    inputs = inputs.to(dtype=torch.float32)
    start = torch.full((2,1), model.config.blank_token_id, device='cuda', dtype=torch.long)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=False):
        native = model(**inputs, labels=labels, decoder_input_ids=torch.cat([start,labels],dim=1),
                       use_decoder_cache=False).loss
    native.backward()
    reference = {name:p.grad.detach().float().cpu().clone() for name,p in model.named_parameters() if p.grad is not None}
    native_norm = sum(float(g.square().sum()) for g in reference.values())**.5
    model.zero_grad(set_to_none=True)
    reduced = backend.reduced_loss(model,inputs,labels,autocast_enabled=False)
    reduced.backward()
    errors, norm_square = [], 0.
    for name,p in model.named_parameters():
        if name not in reference:
            continue
        gradient = p.grad.detach().float().cpu()
        denominator = float(reference[name].square().sum())
        norm_square += float(gradient.square().sum())
        numerator = float((gradient-reference[name]).square().sum())
        errors.append({'name':name,'reference_norm':denominator**.5,'gradient_norm':float(gradient.norm()),
                       'relative_error':(numerator/max(denominator,1e-20))**.5,'squared_error':numerator})
    total_error = (sum(r['squared_error'] for r in errors)/max(native_norm**2,1e-20))**.5
    result = {'saved_step':saved_step,'precision':'float32','native_loss':float(native.detach()),'optimized_loss':float(reduced.detach()),
              'native_gradient_norm':native_norm,'optimized_gradient_norm':norm_square**.5,
              'gradient_relative_error':total_error,'largest_gradient_layers':sorted(errors,key=lambda r:r['gradient_norm'],reverse=True)[:10],
              'rows':[r['id'] for r in short]}
    model.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        mixed = model(**inputs, labels=labels, decoder_input_ids=torch.cat([start,labels],dim=1),
                      use_decoder_cache=False).loss
    mixed.backward()
    result['same_checkpoint_bf16_native_loss'] = float(mixed.detach())
    result['same_checkpoint_bf16_native_gradient_norm'] = sum(
        float(p.grad.float().square().sum()) for p in model.parameters() if p.grad is not None)**.5
    print(json.dumps(result,indent=2),flush=True)
    return result


@app.function(image=image, gpu='L40S', cpu=12, memory=65536, timeout=3600, volumes=volumes)
def precision_smoke():
    """Test FP32 updates with real production batches and restored SOAP optimizer state."""
    import random
    import time
    import torch
    from concurrent.futures import ThreadPoolExecutor
    import parakeet_refinement_backend as backend
    from parakeet_refinement_worker import ROOT, SOURCE, SEED, read_cache, optimizers, loss_score
    from parakeet_refinement_utils import update_plan, record_weights
    runs.reload()
    state = torch.load(ROOT/'training/full_fit_v2/soap/trainer.pt', map_location='cpu', weights_only=False)
    model = backend.load_model(SOURCE)
    model.load_state_dict(state['model'])
    model._tdt_autocast_enabled = False
    options = optimizers(model, 'soap', state['config']['peak_lr'])
    for name, optimizer in options.items():
        optimizer.load_state_dict(state['optimizers'][name])
    step, epoch, offset = state['step'], state['epoch'], state['offset']
    del state
    rows = read_cache('train')
    random.Random(SEED).shuffle(rows)
    plan = update_plan(rows, SEED+epoch, max_items=32, attention_cost=6000, accumulation=4)
    processor = backend.load_processor(SOURCE)
    results = []
    torch.cuda.reset_peak_memory_stats()
    with ThreadPoolExecutor(max_workers=12) as pool:
        probe = rows[:64]
        before = loss_score(model,processor,probe,pool)
        for update in plan[offset:offset+4]:
            started = time.monotonic()
            backend.training_mode(model)
            for optimizer in options.values():
                optimizer.zero_grad(set_to_none=True)
            loss_value = 0.
            for indices, weight in zip(update,record_weights(update,rows)):
                loss = backend.batch_loss(model,processor,[rows[i] for i in indices],pool)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite FP32 smoke loss')
                (loss*weight).backward()
                loss_value += float(loss.detach())*weight
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            for optimizer in options.values():
                optimizer.step()
            results.append({'loss':loss_value,'gradient_norm':float(norm),
                            'seconds':time.monotonic()-started,'records':sum(map(len,update))})
        after = loss_score(model,processor,probe,pool)
    result = {'saved_step':step,'precision':'float32','updates':results,
              'train_probe_records':len(probe),'before_train_probe_nll':before,'after_train_probe_nll':after,
              'peak_allocated_gb':torch.cuda.max_memory_allocated()/1e9,
              'production_batch_limits_unchanged':True}
    print(json.dumps(result,indent=2),flush=True)
    return result


@app.function(image=image, cpu=4, memory=32768, timeout=3600, volumes=volumes)
def resume_fp32(evidence):
    """Fork the latest durable trainer state into an audited FP32 continuation.

    The original GPU application must be stopped before invoking this action.
    Model weights, optimizer moments, epoch, sampler offset, RNG and LR scale
    are preserved. Historical BF16 loss comparisons are explicitly reset.
    """
    import math
    import shutil
    import torch
    from parakeet_refinement_worker import ROOT, atomic_json, save_state
    if (len(evidence['updates']) != 4 or evidence['peak_allocated_gb'] >= 46.5
            or any(not math.isfinite(u['loss']) or not math.isfinite(u['gradient_norm'])
                   for u in evidence['updates'])):
        raise RuntimeError('FP32 production-batch smoke did not pass')
    runs.reload()
    destination = ROOT/'training/full_fit_fp32_v3/soap'
    if (destination/'migration.json').exists():
        return json.loads((destination/'migration.json').read_text())
    original = ROOT/'training/full_fit_v2/soap'
    state = torch.load(original/'trainer.pt',map_location='cpu',weights_only=False)
    state['config'] = {**state['config'],'training_precision':'fp32'}
    state['best_probe'], state['bad_probe'], state['full_train_nll'] = float('inf'), 0, None
    destination.mkdir(parents=True,exist_ok=True)
    atomic_json(destination/'config.json',state['config'])
    baseline = json.loads((original/'baseline.json').read_text())
    baseline['precision_note'] = 'Inherited BF16 baseline; FP32 NLL reference is precision_baseline.json'
    atomic_json(destination/'baseline.json',baseline)
    saved_step = state['step']
    save_state(destination,state,runs.commit)
    del state
    call = train.spawn(method='soap',run_name='full_fit_fp32_v3',precision='fp32',max_epochs=8)
    result = {'source':str(original),'run_dir':str(destination),'resumed_step':saved_step,
              'function_call_id':call.object_id,'training_precision':'fp32',
              'preserved':['model','optimizers','epoch','offset','cpu_rng','cuda_rng','lr_scale'],
              'smoke':evidence}
    atomic_json(destination/'migration.json',result)
    runs.commit()
    return result


@app.function(image=image, cpu=1, memory=2048, timeout=120, volumes=volumes)
def resume_existing():
    """Resume the current FP32 trainer, preserving its complete optimizer state."""
    import time
    from parakeet_refinement_worker import ROOT, atomic_json
    runs.reload()
    directory = ROOT/'training/full_fit_fp32_v3/soap'
    if not (directory/'trainer.pt').is_file():
        raise RuntimeError('Existing durable FP32 trainer checkpoint is required')
    config = json.loads((directory/'config.json').read_text())
    if config.get('training_precision') != 'fp32':
        raise RuntimeError('Expected FP32 trainer provenance')
    if (directory/'result.json').is_file():
        result = json.loads((directory/'result.json').read_text())
        if result['status'] != 'time_slice':
            return {'already_finished':True,'result':result}
    call = train.spawn(method='soap',run_name='full_fit_fp32_v3',precision='fp32',
                       max_epochs=config['max_epochs'])
    result = {'function_call_id':call.object_id,'run_dir':str(directory),
              'resume_time_unix':time.time(),'training_precision':'fp32'}
    atomic_json(directory/f'resume_{time.time_ns()}.json',result)
    runs.commit()
    return result


@app.function(image=image, cpu=4, memory=65536, timeout=900, volumes=volumes)
def controls_audit():
    """Validate the durable model, optimizer state, and applied learning rates on CPU."""
    import math
    import torch
    from parakeet_refinement_worker import ROOT
    from moonshine_refinement_utils import learning_rate
    torch.set_num_threads(4)
    runs.reload()
    directory = ROOT/'training/full_fit_fp32_v3/soap'
    path = directory/'trainer.pt'
    state = torch.load(path,map_location='cpu',weights_only=False)
    config = json.loads((directory/'config.json').read_text())
    if state['config'] != config:
        raise RuntimeError('Checkpoint/config mismatch')
    required = {'model','optimizers','step','epoch','offset','cpu_rng','cuda_rng','lr_scale'}
    if not required <= set(state):
        raise RuntimeError('Resume state is incomplete')
    finite = all(torch.isfinite(value).all().item() for value in state['model'].values()
                 if torch.is_floating_point(value))
    if not finite:
        raise RuntimeError('Checkpoint model contains nonfinite values')
    def finite_tree(value):
        if isinstance(value,torch.Tensor):
            return not torch.is_floating_point(value) or torch.isfinite(value).all().item()
        if isinstance(value,dict):
            return all(finite_tree(item) for item in value.values())
        if isinstance(value,(list,tuple)):
            return all(finite_tree(item) for item in value)
        return not isinstance(value,float) or math.isfinite(value)
    optimizer_finite = finite_tree(state['optimizers'])
    if not optimizer_finite:
        raise RuntimeError('Checkpoint optimizer contains nonfinite values')
    events, incomplete_event_lines = [], 0
    for line in (directory/'events.jsonl').read_text().splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            incomplete_event_lines += 1
    events = [event for event in events if event['step'] <= state['step']]
    evaluations = [json.loads(path.read_text()) for path in sorted(directory.glob('eval_*.json'))]
    def scale_for(step):
        prior = [record for record in evaluations if record['step'] < step]
        return max(prior,key=lambda record:record['step'])['lr_scale'] if prior else None
    total = sum(config['epoch_steps'])
    checked = []
    for event in events[-100:]:
        scale = scale_for(event['step'])
        if scale is None:
            continue
        expected = learning_rate(event['step'],total,peak=config['peak_lr'])*scale
        if not math.isclose(event['lr'],expected,rel_tol=1e-12,abs_tol=1e-15):
            raise RuntimeError('Applied cosine schedule mismatch')
        checked.append({'step':event['step'],'logged_lr':event['lr'],'expected_lr':expected,'lr_scale':scale})
    groups = {name:[{key:group.get(key) for key in ('lr','betas','weight_decay',
                                                   'precondition_frequency','max_precond_dim')}
                   for group in optimizer['param_groups']]
              for name,optimizer in state['optimizers'].items()}
    if checked:
        for optimizer_groups in groups.values():
            if any(not math.isclose(group['lr'],checked[-1]['logged_lr'],rel_tol=1e-12) for group in optimizer_groups):
                raise RuntimeError('Restored optimizer LR does not match saved update')
    return {'checkpoint':str(path),'checkpoint_bytes':path.stat().st_size,
            'saved_step':state['step'],'saved_epoch':state['epoch'],'saved_offset':state['offset'],
            'model_finite':finite,'optimizer_finite':optimizer_finite,
            'model_tensors':len(state['model']),
            'optimizer_groups':groups,'lr_scale':state['lr_scale'],'config':config,
            'lr_checks':checked,'lr_checks_passed':len(checked),
            'incomplete_event_lines':incomplete_event_lines,
            'best_probe':state['best_probe'],'bad_probe':state['bad_probe'],
            'full_train_nll':state['full_train_nll'],
            'previous_checkpoint_exists':(directory/'trainer.previous.pt').is_file(),
            'full_train_records':[str(p) for p in directory.glob('full_train_epoch_*.json')]}
