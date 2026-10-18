"""Latency-first CPU-streaming CTC student; GPU training and teacher only on Modal."""
import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
REMOTE = Path('/runs/experiments/compact_ctc_20261016_v1')
TEACHER = Path('/runs/experiments/cohere_lora_20261014_v1/merged/epoch_03')
app = modal.App('sapc2-compact-causal-ctc')
runs = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)
prepared = modal.Volume.from_name('sapc2-prepared', create_if_missing=False)
source = modal.Volume.from_name('research-release', create_if_missing=False)
models = modal.Volume.from_name('sapc2-cohere-transcribe-model', create_if_missing=False)
volumes = {'/runs': runs, '/prepared': prepared, '/source': source, '/model': models}
base_image = (modal.Image.debian_slim(python_version='3.12')
         .uv_pip_install('torch==2.9.1', 'torchaudio==2.9.1', 'transformers==5.16.1',
                         'safetensors==0.8.0', 'accelerate==1.14.0', 'numpy==2.2.6',
                         'librosa==0.11.0', 'soundfile==0.13.1', 'scipy==1.17.1',
                         'huggingface-hub==1.28.0', 'sentencepiece==0.2.1', 'protobuf==6.33.5',
                         'nvidia-ml-py==13.580.82')
         .env({'PYTHONPATH': '/app', 'HF_HUB_OFFLINE': '1',
               'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4'}))
image = base_image
for filename in ('compact_ctc.py', 'compact_ctc_worker.py', 'moonshine_refinement_utils.py',
                 'cohere_lora_worker.py', 'cohere_transcribe_worker.py'):
    image = image.add_local_file(HERE / 'scripts/training' / filename, '/app/' + filename)
image = image.add_local_file(HERE / 'scripts/evaluation/glm_asr_nano_dev_worker.py', '/app/glm_asr_nano_dev_worker.py')
image = image.add_local_file(HERE / 'submissions/track1/cohere_full/cohere_decoding.py', '/app/cohere_decoding.py')
evaluation_image = (base_image.apt_install('build-essential', 'git')
    .uv_pip_install('torchmetrics==1.8.2', 'lightning-utilities==0.15.2')
    .run_commands('git clone https://github.com/usnistgov/SCTK.git /opt/SCTK',
                  'git -C /opt/SCTK checkout 9688a26882a688132a5e414cadcb4c19b6fffaba',
                  'make -C /opt/SCTK config', 'make -C /opt/SCTK -j4 all > /opt/sctk-build.log 2>&1',
                  'make -C /opt/SCTK install >> /opt/sctk-build.log 2>&1')
    .env({'PYTHONPATH': '/app:/app/SAPC-template/utils', 'CUDA_VISIBLE_DEVICES': ''})
    .add_local_dir(HERE / 'SAPC-template/utils', '/app/SAPC-template/utils')
    .add_local_file(HERE / 'SAPC-template/track2_starting_kit/local_decode.py', '/app/track2_decode.py')
    .add_local_file(HERE / 'scripts/training/compact_ctc.py', '/app/compact_ctc.py')
    .add_local_file(HERE / 'scripts/training/compact_ctc_worker.py', '/app/compact_ctc_worker.py')
    .add_local_file(HERE / 'scripts/training/moonshine_refinement_utils.py', '/app/moonshine_refinement_utils.py')
    .add_local_file(HERE / 'scripts/evaluation/glm_asr_nano_dev_worker.py', '/app/glm_asr_nano_dev_worker.py')
    .add_local_file(HERE / 'scripts/evaluation/benchmark_compact_ctc.py', '/app/benchmark_compact_ctc.py')
    .add_local_file(HERE / 'submissions/track2/compact_ctc/model.py', '/app/compact_ctc_submission.py'))


@app.function(image=image, cpu=8, memory=32768, timeout=3600, volumes=volumes, max_containers=1)
def audit(stack: int = 4):
    from compact_ctc_worker import prepare
    report = prepare('/source/SAPC2-train-dev/manifest/Train.csv',
                     '/source/SAPC2-train-dev/manifest/Dev.csv',
                     '/runs/main/finetuning_data/validation.jsonl',
                     REMOTE / ('data' if stack == 4 else f'data_s{stack}'), stack=stack, audio_root='/prepared')
    runs.commit()
    return report


@app.function(image=image, gpu='L40S', cpu=8, memory=49152, timeout=3600,
              volumes=volumes, max_containers=1)
def pilot(width: int = 128, updates: int = 20):
    """Bounded integration pilot, including longest Train audio and actual teacher."""
    from compact_ctc import Config
    from compact_ctc_worker import read_rows, sha, write_json, generate_teacher, fit
    import torch
    runs.reload()
    source = REMOTE / 'data'
    folder = REMOTE / f'pilot_w{width}'
    data = folder / 'data'
    data.mkdir(parents=True, exist_ok=True)
    train = read_rows(source / 'train.jsonl')
    train = sorted(train, key=lambda r: (r['duration'], r['id']))
    selected = [*train[:16], train[-1]]
    heldout = read_rows(source / 'validation.jsonl')[:4]
    for split, rows in (('train', selected), ('validation', heldout)):
        target = data / (split + '.jsonl')
        content = ''.join(json.dumps(r) + '\n' for r in rows)
        if target.exists() and target.read_text() != content:
            raise ValueError('Pilot selection changed')
        target.write_text(content)
    write_json(data / 'audit.json', {'pilot': True, 'stack': 4,
               'source_audit_sha256': sha(source / 'audit.json'),
               'splits': {s: {'sha256': sha(data / (s + '.jsonl'))} for s in ('train', 'validation')}})
    result = generate_teacher(data / 'train.jsonl', data / 'teacher', TEACHER, runs.commit)
    if not result['complete']:
        raise RuntimeError('Pilot teacher pass incomplete')
    torch.cuda.empty_cache()
    result = fit(data, folder / 'training', Config(width=width), epochs=40,
                 max_updates=updates, teacher_warmup=0, commit=runs.commit,
                 checkpoint_every=2, eval_every=10)
    result['scope'] = 'Integration pilot on 17 Train recordings, including longest; no ASR accuracy claim'
    write_json(folder / 'report.json', result); runs.commit()
    return result


@app.function(image=image, gpu='L40S', cpu=8, memory=65536, timeout=20*3600,
              volumes=volumes, max_containers=1)
def teacher():
    from compact_ctc_worker import generate_teacher
    runs.reload()
    result = generate_teacher(REMOTE / 'data/train.jsonl', REMOTE / 'data/teacher', TEACHER, runs.commit)
    if not result['complete']:
        followup = teacher.spawn()
        result['continuation_call_id'] = followup.object_id
    return result


@app.function(image=image, gpu='L40S', cpu=12, memory=65536, timeout=20*3600,
              volumes=volumes, max_containers=1)
def train(width: int = 128, epochs: int = 40, teacher_weight: float = .2):
    from compact_ctc import Config
    from compact_ctc_worker import fit
    runs.reload()
    output = REMOTE / f'width{width}_kd{teacher_weight:g}'
    result = fit(REMOTE / 'data', output, Config(width=width), epochs=epochs,
                 teacher_weight=teacher_weight, commit=runs.commit)
    if not result['complete']:
        followup = train.spawn(width, epochs, teacher_weight)
        result['continuation_call_id'] = followup.object_id
    return result


@app.function(image=image, gpu='L40S', cpu=16, memory=98304, timeout=12600,
              volumes=volumes, max_containers=1)
def compare():
    """One bounded GPU allocation: teacher + four equal-time training arms.

    3.5-hour infrastructure timeout includes setup and leaves half an hour of
    the user's four-GPU-hour ceiling for the completed integration pilot.
    This action never schedules another GPU allocation.
    """
    import gc
    import hashlib
    import time
    import torch
    from compact_ctc import Config
    from compact_ctc_worker import (read_rows, sha, write_json, generate_teacher,
                                    fit, cache_features, benchmark_gpu_policies)
    runs.reload()
    root = REMOTE / 'comparison_4h'
    if (root / 'complete.json').exists():
        return json.loads((root / 'complete.json').read_text())
    if (root / 'started.json').exists():
        raise RuntimeError('Comparison already started; inspect status rather than spending a second GPU budget')
    started = time.monotonic()
    write_json(root / 'started.json', {'gpu_timeout_seconds': 12600, 'teacher_seconds': 1200,
               'arm_seconds': 1800, 'widths': [128, 192], 'teacher_weights': [0, .2],
               'stack': 2, 'gpu': torch.cuda.get_device_name(), 'status': 'starting'})
    runs.commit()
    torch.set_num_threads(4)
    data_source = REMOTE / 'data_s2'
    all_rows = read_rows(data_source / 'train.jsonl')
    bins = [[], [], [], []]
    for row in all_rows:
        d = row['duration']
        bins[0 if d <= 3 else 1 if d <= 8 else 2 if d <= 20 else 3].append(row)
    selected = []
    for bucket in bins:
        selected.extend(sorted(bucket, key=lambda r: hashlib.sha256(r['id'].encode()).digest())[:1024])
    longest = max(all_rows, key=lambda r: r['duration'])
    if longest['id'] not in {r['id'] for r in selected}:
        selected[-1] = longest
    selected.sort(key=lambda r: r['id'])
    cohort = root / 'teacher_source'
    cohort.mkdir(parents=True, exist_ok=True)
    (cohort / 'train.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in selected))
    teacher_report = generate_teacher(cohort / 'train.jsonl', cohort / 'teacher', TEACHER,
                                     runs.commit, seconds=1200)
    completed = read_rows(cohort / 'teacher/predictions.jsonl')
    ids = {r['id'] for r in completed}
    selected = [r for r in selected if r['id'] in ids]
    if len(selected) < 128:
        raise RuntimeError('Too few teacher examples for a meaningful bounded training comparison')
    data = root / 'data'
    data.mkdir(parents=True, exist_ok=True)
    (data / 'train.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in selected))
    (data / 'validation.jsonl').write_bytes((data_source / 'validation.jsonl').read_bytes())
    write_json(data / 'audit.json', {'stack': 2, 'comparison_subset': True,
               'source_audit_sha256': sha(data_source / 'audit.json'),
               'selection': '1024 hash-selected records per duration bin plus longest; if teacher budget expires retain only decoded IDs for ALL arms',
               'records': len(selected), 'hours': sum(r['duration'] for r in selected) / 3600,
               'splits': {s: {'sha256': sha(data / (s + '.jsonl'))} for s in ('train', 'validation')}})
    (data / 'teacher').mkdir(exist_ok=True)
    predictions = data / 'teacher/predictions.jsonl'
    predictions.write_text(''.join(json.dumps(r) + '\n' for r in completed))
    identity = {**teacher_report['identity'], 'source_train_sha256': teacher_report['identity']['train_sha256'],
                'train_sha256': sha(data / 'train.jsonl')}
    write_json(data / 'teacher/progress.json', {'complete': True, 'completed': len(selected),
               'required': len(selected), 'prediction_sha256': sha(predictions), 'identity': identity,
               'source_predictions_sha256': teacher_report['prediction_sha256']})
    torch.cuda.empty_cache()
    heldout = read_rows(data / 'validation.jsonl')
    cache = cache_features(selected + heldout, Config(stack=2))
    # The host feature cache avoids repeated FFTs, WAV IO and small GPU copies.
    write_json(root / 'cache.json', {'records': len(cache),
               'bytes': sum(t.numel() * t.element_size() for t in cache.values())})
    benchmarks = {}
    for width in (128, 192):
        benchmarks[str(width)] = benchmark_gpu_policies(selected, cache, Config(width=width, stack=2))
        write_json(root / 'gpu_benchmark.json', benchmarks); runs.commit()
    results = {}
    for width, weight in ((128, .2), (192, .2), (128, 0.), (192, 0.)):
        if time.monotonic() - started > 11000:
            raise RuntimeError('GPU budget guard reached before all arms; completed checkpoints remain available')
        name = f'w{width}_kd{weight:g}'
        write_json(root / 'phase.json', {'phase': name, 'elapsed_seconds': time.monotonic() - started})
        runs.commit()
        # All arms use the same corpus, seed, objective schedule and wall budget.
        results[name] = fit(data, root / name, Config(width=width, stack=2), epochs=400,
                teacher_weight=weight, teacher_warmup=50, peak_lr=1e-3, seconds=1800,
                warmup_updates=100, decay_updates=2000,
                checkpoint_every=50, eval_every=250, policy=benchmarks[str(width)]['selected']['policy'], feature_cache=cache,
                commit=runs.commit)
        gc.collect(); torch.cuda.empty_cache()
    result = {'arms': results, 'teacher': teacher_report, 'records': len(selected),
              'elapsed_gpu_function_seconds': time.monotonic() - started,
              'status': 'bounded_training_complete; CPU evaluation pending',
              'not_convergence': True}
    write_json(root / 'complete.json', result); runs.commit()
    call = evaluate_comparison.spawn()
    result['cpu_evaluation_call_id'] = call.object_id
    write_json(root / 'complete.json', result); runs.commit()
    return result


@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes=volumes, max_containers=1)
def utilization_handoff():
    """One explicit, checked migration from the stopped underfilled teacher pass."""
    import shutil
    from compact_ctc_worker import read_rows, sha, teacher_identity, write_json, TEACHER_SHA
    runs.reload()
    root = REMOTE / 'comparison_4h'
    archive = REMOTE / 'comparison_4h_before_utilization_fix'
    if archive.exists():
        raise RuntimeError('Utilization handoff already performed')
    old = root / 'teacher_source/teacher'
    identity = json.loads((old / 'identity.json').read_text())
    expected = '7e50497e0a56277528b59c43b18320b49cffd40417d924e1e83d4db6bc90fe54'
    if identity['worker_sha256'] != expected or identity['weights_sha256'] != TEACHER_SHA:
        raise ValueError('Unexpected previous teacher worker or weights')
    if sha(root / 'teacher_source/train.jsonl') != identity['train_sha256']:
        raise ValueError('Previous teacher source manifest changed')
    if list(root.glob('w*/recovery.pt')):
        raise RuntimeError('Cannot alter a recipe after student training has begun')
    root.rename(archive)
    source = root / 'teacher_source'
    shutil.copytree(archive / 'teacher_source', source)
    predictions = source / 'teacher/predictions.jsonl'
    original = predictions.read_bytes()
    clean = original if original.endswith(b'\n') else original.rsplit(b'\n', 1)[0] + b'\n'
    predictions.write_bytes(clean)
    done = read_rows(predictions)
    allowed = {r['id'] for r in read_rows(source / 'train.jsonl')}
    if {r['id'] for r in done} - allowed:
        raise ValueError('Foreign teacher IDs')
    revised = teacher_identity(source / 'train.jsonl', TEACHER)
    write_json(source / 'teacher/identity.json', revised)
    report = {'old_app_stopped': 'ap-cdDj0FhPHoWgisjqEn0PLR',
              'reason': 'Measured mostly 0-25% utilization with mixed small batches; enlarge duration-sorted batches and prefetch CPU preparation',
              'old_identity': identity, 'new_identity': revised,
              'retained_records': len(done), 'retained_prediction_sha256': sha(predictions),
              'archive': str(archive), 'discarded_incomplete_tail_bytes': len(original) - len(clean),
              'student_updates_before_handoff': 0,
              'new_training_warmup_updates': 100, 'new_training_lr_decay_updates': 2000,
              'budget': 'Original GPU allocation stopped after about 10 minutes; replacement still has 3.5-hour hard cap; pilot and handoff fit the reserved half hour'}
    write_json(root / 'handoff.json', report)
    write_json(source / 'teacher/execution_history.json', report)
    runs.commit()
    return report


@app.function(image=evaluation_image, cpu=8, memory=32768, timeout=4*3600,
              volumes=volumes, max_containers=1)
def evaluate_comparison():
    """CPU-only accuracy, chunk cost and paced latency on the official 123 clips."""
    import csv
    import importlib.util
    import os
    import shutil
    import subprocess
    import sys
    import torch
    import glm_asr_nano_dev_worker as official
    from compact_ctc_worker import read_audio, sha, write_json
    from benchmark_compact_ctc import measure
    from compute_latency import compute_latency_from_partial_json
    from track2_decode import run_batch_decode, run_streaming_decode
    root = REMOTE / 'comparison_4h'
    runs.reload()
    complete = json.loads((root / 'complete.json').read_text())
    rows = official.manifest_rows(1000)
    streaming = Path('/source/SAPC2-train-dev/manifest/Dev_streaming.csv')
    with streaming.open() as stream:
        stream_rows = list(csv.DictReader(stream))
    if len(stream_rows) != 123:
        raise ValueError('Expected 123 official streaming recordings')
    entries = [(r['id'], str(Path('/prepared') / r['audio_filepath'])) for r in stream_rows]
    results = {}
    for name in complete['arms']:
        output = root / 'evaluation' / name
        output.mkdir(parents=True, exist_ok=True)
        if (output / 'results.json').exists():
            results[name] = json.loads((output / 'results.json').read_text())
            continue
        runtime = output / 'runtime'
        runtime.mkdir(exist_ok=True)
        checkpoint = root / name / 'latest.pt'
        shutil.copy2(checkpoint, runtime / 'checkpoint.pt')
        shutil.copy2('/app/compact_ctc.py', runtime / 'compact_ctc.py')
        shutil.copy2('/app/compact_ctc_submission.py', runtime / 'model.py')
        specification = importlib.util.spec_from_file_location('student_' + name, runtime / 'model.py')
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        model = module.Model()
        sample = read_audio(rows[0])[:160000]
        timings = []
        for threads in (1, 2, 4):
            torch.set_num_threads(threads)
            timings.append({'threads': threads, **measure(model.model, sample, repeats=2)})
        best = min(timings, key=lambda x: x['chunk_ms']['95'])
        torch.set_num_threads(best['threads'])
        write_json(output / 'chunk_benchmark.json', timings)
        ids, predictions = run_batch_decode(model, [(r['id'], r['audio_filepath']) for r in rows], 1600)
        with (output / 'predictions.csv').open('w', newline='') as stream:
            writer = csv.writer(stream); writer.writerow(['id', 'raw_hypos'])
            writer.writerows(zip(ids, predictions))
        manifest = output / 'manifest.csv'
        with manifest.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        split = 'Dev-compact-1000'
        for number, column in ((1, 'norm_text_with_disfluency'), (2, 'norm_text_without_disfluency')):
            (output / f'ref{number}.{split}.norm.trn').write_text(''.join(
                f"{r[column]} (utt{i:06d})\n" for i, r in enumerate(rows, 1)))
        environment = dict(os.environ, PATH='/opt/SCTK/bin:' + os.environ.get('PATH', ''))
        subprocess.run([sys.executable, '/app/SAPC-template/utils/evaluate.py', '--split', split,
                        '--hyp-csv', str(output / 'predictions.csv'), '--manifest-csv', str(manifest),
                        '--ref-dir', str(output), '--eval-dir', str(output / 'sclite'),
                        '--out-json', str(output / 'wer_cer.json')], env=environment, check=True)
        accuracy = json.loads((output / 'wer_cer.json').read_text())
        if accuracy['n_utts'] != 1000:
            raise ValueError('Incomplete accuracy evaluation')
        runs.commit()
        partials = run_streaming_decode(model, entries, 1600, .1)
        write_json(output / 'partials.json', partials)
        latency = compute_latency_from_partial_json(str(output / 'partials.json'), str(streaming))
        result = {'accuracy_dev1000': accuracy, 'latency_dev123': latency, 'cpu_chunk_benchmark': best,
                  'checkpoint_sha256': sha(checkpoint), 'checkpoint': str(checkpoint),
                  'empty_predictions': sum(not text.strip() for text in predictions),
                  'scope': 'Bounded initial training, official sample accuracy and CPU-paced 123-clip latency; not full Dev or a converged model'}
        write_json(output / 'results.json', result); runs.commit()
        results[name] = result
    summary = {'arms': results, 'status': 'initial_comparison_complete',
               'selection': 'Review WER/CER with TTFT stable, chunk p95 and TTLT; do not select a blank model solely for low latency'}
    write_json(root / 'evaluation/summary.json', summary); runs.commit()
    return summary


@app.function(image=evaluation_image, cpu=8, memory=16384, timeout=1800,
              volumes=volumes, max_containers=1)
def evaluation_smoke(checkpoint: str = 'pilot_w128/training/latest.pt', limit: int = 2, paced: bool = True):
    """Verify actual trained-weight loading and official CPU scorer before long fitting."""
    import csv
    import importlib.util
    import os
    import shutil
    import subprocess
    import sys
    import torch
    import glm_asr_nano_dev_worker as official
    from compact_ctc_worker import write_json
    from compute_latency import compute_latency_from_partial_json
    from track2_decode import run_batch_decode, run_streaming_decode
    relative = Path(checkpoint)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Checkpoint must be relative to the experiment')
    root = REMOTE / ('evaluation_smoke' if limit == 2 else 'quick_quality')
    runtime = root / 'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    runs.reload()
    shutil.copy2(REMOTE / relative, runtime / 'checkpoint.pt')
    shutil.copy2('/app/compact_ctc_submission.py', runtime / 'model.py')
    specification = importlib.util.spec_from_file_location('student_smoke', runtime / 'model.py')
    module = importlib.util.module_from_spec(specification); specification.loader.exec_module(module)
    model = module.Model()
    rows = official.manifest_rows(limit)
    ids, predictions = run_batch_decode(model, [(r['id'], r['audio_filepath']) for r in rows], 1600)
    with (root / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(['id', 'raw_hypos']); writer.writerows(zip(ids, predictions))
    with (root / 'manifest.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    for number, column in ((1, 'norm_text_with_disfluency'), (2, 'norm_text_without_disfluency')):
        (root / f'ref{number}.smoke.norm.trn').write_text(''.join(
            f"{r[column]} (utt{i:06d})\n" for i, r in enumerate(rows, 1)))
    env = dict(os.environ, PATH='/opt/SCTK/bin:' + os.environ.get('PATH', ''))
    subprocess.run([sys.executable, '/app/SAPC-template/utils/evaluate.py', '--split', 'smoke',
                    '--hyp-csv', str(root / 'predictions.csv'), '--manifest-csv', str(root / 'manifest.csv'),
                    '--ref-dir', str(root), '--eval-dir', str(root / 'sclite'),
                    '--out-json', str(root / 'wer_cer.json')], env=env, check=True)
    streaming = Path('/source/SAPC2-train-dev/manifest/Dev_streaming.csv')
    with streaming.open() as stream:
        short = min(csv.DictReader(stream), key=lambda r: float(r['duration']))
    partials = run_streaming_decode(model, [(short['id'], str(Path('/prepared') / short['audio_filepath']))], 1600, .1) if paced else None
    if partials is not None:
        write_json(root / 'partials.json', partials)
    result = {'cpu_only': not torch.cuda.is_available(), 'records': len(rows),
              'scorer': json.loads((root / 'wer_cer.json').read_text()),
              'latency': compute_latency_from_partial_json(str(root / 'partials.json'), str(streaming)) if paced else None,
              'checkpoint': str(REMOTE / relative),
              'scope': 'Small early diagnostic; not full Dev or final selection'}
    write_json(root / 'report.json', result); runs.commit()
    return result


@app.function(image=modal.Image.debian_slim(python_version='3.12'), volumes={'/runs': runs})
def status():
    runs.reload()
    result = {str(p.relative_to(REMOTE)): json.loads(p.read_text())
            for p in REMOTE.rglob('*.json') if p.name in ('progress.json', 'audit.json', 'report.json',
                'launch.json', 'phase.json', 'complete.json', 'summary.json', 'gpu_benchmark.json',
                'started.json', 'live.json', 'handoff.json')}
    predictions = REMOTE / 'comparison_4h/teacher_source/teacher/predictions.jsonl'
    if predictions.exists():
        with predictions.open() as stream:
            result['live_teacher_records'] = sum(1 for line in stream if line.endswith('\n'))
    return result


@app.local_entrypoint()
def main(action: str = 'status', width: int = 128, epochs: int = 40,
         updates: int = 20, teacher_weight: float = .2):
    if action == 'audit':
        result = audit.remote()
    elif action == 'pilot':
        result = pilot.remote(width, updates)
    elif action == 'teacher':
        result = teacher.remote()
    elif action == 'train':
        result = train.remote(width, epochs, teacher_weight)
    elif action == 'status':
        result = status.remote()
    elif action == 'compare':
        audit.remote(2)
        result = compare.remote()
    elif action == 'evaluate':
        result = evaluate_comparison.remote()
    elif action == 'evaluation-smoke':
        result = evaluation_smoke.remote()
    elif action == 'quick-quality':
        result = evaluation_smoke.remote('comparison_4h/w128_kd0.2/latest.pt', 100, False)
    elif action == 'utilization-handoff':
        result = utilization_handoff.remote()
    else:
        raise ValueError('Choose audit, pilot, teacher, train, compare, evaluate or status')
    local = HERE / 'artifacts/compact_ctc'
    local.mkdir(parents=True, exist_ok=True)
    (local / (action + '.json')).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
