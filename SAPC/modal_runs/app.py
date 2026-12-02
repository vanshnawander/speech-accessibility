"""Run SAPC Moonshine training on Modal GPUs, reusing the local `moonshine` package unchanged.

All commands run from the SAPC folder, in the fi-bench env:

    modal run modal_runs/app.py::manifests              # once: Train/Dev manifests from the official CSVs (CPU)
    modal run modal_runs/app.py::upload --local runs/students/m15_cut_from_tiny --name m15_cut_from_tiny
    modal run modal_runs/app.py::benchmark --config modal_runs/configs/m15.json      # ~10 min of GPU
    modal run --detach modal_runs/app.py::train --config modal_runs/configs/m15.json --run m15 --max-hours 7.5
    modal run modal_runs/app.py::status --run m15
    modal run modal_runs/app.py::download --run m15     # -> SAPC/runs/from_modal/m15/

Layout on Modal (volume sapc2-training-runs, mounted at /runs):
    /runs/sapc_moonshine/manifests/   train.jsonl, dev.jsonl (absolute /prepared audio paths)
    /runs/sapc_moonshine/inputs/      uploaded starting checkpoints and teachers
    /runs/sapc_moonshine/runs/<run>/  training runs (same layout as local runs)
Nothing else on the shared volume is written. Read-only data: /prepared (audio), /source (CSVs).

Cost control (budget: $60 total, raised from $30): at most two GPU containers at once; each training call stops
itself after --max-hours (checkpoint first) and is hard-killed by its Modal timeout shortly
after. The run is resumable, so a preempted container restarts from its last checkpoint.
"""
import json
from pathlib import Path
import threading

import modal

SAPC_LOCAL = Path(__file__).resolve().parents[1]
REMOTE = Path('/runs/sapc_moonshine')
GPU = 'L40S'
GPU_HOURLY_USD = 1.95  # approximate L40S on-demand price, for the cost estimates printed below

app = modal.App('sapc-moonshine')
runs_volume = modal.Volume.from_name('sapc2-training-runs')
volumes = {
    '/runs': runs_volume,
    '/prepared': modal.Volume.from_name('sapc2-prepared'),
    '/source': modal.Volume.from_name('research-release'),
}

image = (
    modal.Image.debian_slim(python_version='3.12')
    .uv_pip_install('torch==2.9.1', 'torchaudio==2.9.1', 'librosa==0.11.0', 'soundfile==0.13.1',  # Cohere's feature extractor
                    'transformers==5.7.0', 'tokenizers', 'safetensors==0.8.0',
                    'numpy==2.2.6', 'rapidfuzz==3.14.3', 'nvidia-ml-py', 'huggingface-hub')
    .env({'PYTHONPATH': '/app', 'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4',
          'PYTORCH_ALLOC_CONF': 'expandable_segments:True',
          'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})
    .add_local_dir(SAPC_LOCAL / 'moonshine', '/app/moonshine', ignore=['__pycache__'])
    .add_local_file(SAPC_LOCAL / 'modal_runs/publish.py', '/app/modal_runs/publish.py')
)


def commit_periodically(stop, budget_path, used_before, started, seconds=60):
    """Every minute: record GPU hours used so far, and make checkpoints durable on the volume."""
    import time
    while not stop.wait(seconds):
        used = used_before + (time.monotonic() - started) / 3600
        budget_path.write_text(json.dumps({'gpu_hours_used': round(used, 4)}))
        runs_volume.commit()


# ---------------------------------------------------------------------------
# Manifests (CPU)
# ---------------------------------------------------------------------------

@app.function(image=image, cpu=8, memory=16384, timeout=3600, volumes=volumes)
def build_manifests(splits=('Train', 'Dev')):
    """Train/Dev manifests in the local manifest format, from the official CSVs on Modal.

    Same row schema as prepare_data.py, so all training code works unchanged. Uses the
    official normalized references, and the same target cleaning as the local manifests.
    """
    from concurrent.futures import ThreadPoolExecutor
    import csv
    import wave
    from moonshine.text import clean_transcript, training_target

    def samples(path):
        with wave.open(path, 'rb') as stream:
            return stream.getnframes()

    out = REMOTE / 'manifests'
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / 'report.json'
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    for split in splits:
        with open(f'/source/SAPC2-train-dev/manifest/{split}.csv', newline='', encoding='utf-8') as stream:
            source = list(csv.DictReader(stream))
        paths = ['/prepared/' + row['audio_filepath'] for row in source]
        counts = []
        with ThreadPoolExecutor(32) as pool:
            for count in pool.map(samples, paths):
                counts.append(count)
                if len(counts) % 20000 == 0:
                    print(f'{split}: {len(counts)}/{len(paths)} WAV headers read', flush=True)
        fallbacks = 0
        with (out / f'{split.lower()}.jsonl').open('w') as stream:
            for row, path, count in zip(source, paths, counts):
                refs = [row['norm_text_with_disfluency'], row['norm_text_without_disfluency']]
                record = {'id': row['id'], 'speaker': row['speaker'], 'etiology': row['etiology'],
                          'audio_filepath': path, 'samples': count, 'duration': count / 16000,
                          'text': row['text'], 'refs': refs}
                if split == 'Train':
                    raw = clean_transcript(row['text'])
                    target = training_target(raw)
                    if not target:
                        fallbacks += 1
                        target = refs[0].strip()
                    if not target:
                        continue
                    record['target'] = target
                stream.write(json.dumps(record) + '\n')
        report[split] = {'recordings': len(source), 'speakers': len({r['speaker'] for r in source}),
                         'hours': sum(counts) / 16000 / 3600, 'normalized_fallback_targets': fallbacks}
        report_path.write_text(json.dumps(report, indent=2))
        runs_volume.commit()
    return report


@app.local_entrypoint()
def manifests(splits: str = 'Train,Dev'):
    print(json.dumps(build_manifests.remote(tuple(splits.split(','))), indent=2))


@app.function(image=image, cpu=4, memory=16384, timeout=1800, volumes=volumes)
def build_unseen_dev():
    """dev_seen.jsonl / dev_unseen.jsonl next to the volume's manifests (see moonshine/dev_unseen.py)."""
    from moonshine.dev_unseen import main as split_dev
    import sys
    runs_volume.reload()
    sys.argv = ['dev_unseen', '--manifests', str(REMOTE / 'manifests')]
    report = split_dev()
    runs_volume.commit()
    return report


@app.local_entrypoint()
def unseen_dev():
    print(json.dumps(build_unseen_dev.remote(), indent=2))


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

@app.function(image=image, cpu=2, memory=4096, timeout=1800, volumes=volumes)
def stage_hf_model(repo, revision, name, hf_token=None):
    """Download a Hugging Face checkpoint into /runs/sapc_moonshine/inputs/<name> (pinned revision).

    hf_token: needed for gated repositories; passed per call, never stored."""
    from huggingface_hub import snapshot_download
    target = REMOTE / 'inputs' / name
    path = snapshot_download(repo, revision=revision, local_dir=str(target), token=hf_token,
                             allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja'])
    (target / 'source.json').write_text(json.dumps({'repo': repo, 'revision': revision}))
    runs_volume.commit()
    return sorted(p.name for p in Path(path).iterdir())


@app.local_entrypoint()
def stage(repo: str, revision: str, name: str, gated: bool = False):
    from huggingface_hub import get_token
    print(stage_hf_model.remote(repo, revision, name, get_token() if gated else None))


@app.local_entrypoint()
def upload(local: str, name: str):
    """Copy a local checkpoint folder (relative to SAPC/) to /runs/sapc_moonshine/inputs/<name>."""
    source = SAPC_LOCAL / local
    with runs_volume.batch_upload(force=True) as batch:
        for path in sorted(source.iterdir()):
            if path.is_file() and path.name != 'trainer.pt':  # optimizer state is not needed as an input
                batch.put_file(path, f'/sapc_moonshine/inputs/{name}/{path.name}')
    print(f'uploaded {source} -> {REMOTE}/inputs/{name}')


# ---------------------------------------------------------------------------
# GPU work
# ---------------------------------------------------------------------------

def benchmark_on_gpu(config, policies, updates=8, skip=2):
    import shutil
    import torch
    from moonshine.train import Trainer
    print(json.dumps({'gpu': torch.cuda.get_device_name()}), flush=True)
    scratch = REMOTE / 'runs' / '_benchmark_scratch'
    shutil.rmtree(scratch, ignore_errors=True)
    trainer = Trainer(config, scratch)
    return trainer.benchmark(policies, updates=updates, skip=skip)


@app.function(image=image, gpu=GPU, cpu=8, memory=32768, timeout=40 * 60, volumes=volumes, max_containers=1)
def run_benchmark(config, policies):
    return benchmark_on_gpu(config, policies)


# The same work on bigger GPUs (for the ~2B Cohere model). RAM: an 8 GB FP32 checkpoint plus
# prefetched 128-d feature batches; CPUs: log-mel extraction runs on the CPU.
GPU_VARIANTS = {'h100': 'H100', 'a100': 'A100-80GB'}


@app.function(image=image, gpu='H100', cpu=12, memory=65536, timeout=40 * 60, volumes=volumes, max_containers=1)
def run_benchmark_h100(config, policies):
    return benchmark_on_gpu(config, policies, updates=6, skip=2)


@app.function(image=image, gpu='A100-80GB', cpu=12, memory=65536, timeout=40 * 60, volumes=volumes, max_containers=1)
def run_benchmark_a100(config, policies):
    return benchmark_on_gpu(config, policies, updates=6, skip=2)


@app.local_entrypoint()
def benchmark(config: str, gpu: str = 'l40s'):
    """Measure throughput and GPU utilization for candidate batch policies on the real GPU."""
    settings = json.loads((SAPC_LOCAL / config).read_text())
    policies = settings.pop('benchmark_policies')
    function = {'l40s': run_benchmark, 'h100': run_benchmark_h100, 'a100': run_benchmark_a100}[gpu]
    results = function.remote(settings, policies)
    for r in results:
        r['gpu'] = gpu
    path = SAPC_LOCAL / 'runs/from_modal' / f'benchmark_{Path(config).stem}_{gpu}.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2))
    for r in results:
        p = r['policy']
        if r.get('state') == 'out_of_memory':
            print(f'items {p["max_items"]:>4} padded_s {p["padded_seconds"]:>5} accum {p["accumulation"]}: out of memory')
            continue
        print(f'items {p["max_items"]:>4} padded_s {p["padded_seconds"]:>5} accum {p["accumulation"]}: '
              f'{r["seconds_per_update"]:>5} s/update, {r["recordings_per_second"]:>6} rec/s, '
              f'GPU util {r.get("gpu_util_mean")}% (>{80}%: {r.get("gpu_util_above_80")}), '
              f'data wait {100 * r["data_wait_fraction"]:.1f}%, peak {r["peak_gpu_gb"]} GB')
    print(f'saved {path}')


@app.function(image=image, gpu=GPU, cpu=8, memory=32768, timeout=30 * 60, volumes=volumes, max_containers=1)
def run_memory_probe(config):
    import shutil
    from moonshine.train import Trainer
    scratch = REMOTE / 'runs' / '_probe_scratch'
    shutil.rmtree(scratch, ignore_errors=True)
    Trainer(config, scratch).probe_memory()


@app.function(image=image, gpu='H100', cpu=12, memory=65536, timeout=30 * 60, volumes=volumes, max_containers=1)
def run_memory_probe_h100(config):
    return run_memory_probe.local(config)


@app.local_entrypoint()
def probe(config: str, gpu: str = 'l40s'):
    """Peak GPU memory on the heaviest batches of epoch 1 (run before a long training run)."""
    settings = json.loads((SAPC_LOCAL / config).read_text())
    settings.pop('benchmark_policies', None)
    {'l40s': run_memory_probe, 'h100': run_memory_probe_h100}[gpu].remote(settings)


@app.function(image=image, gpu=GPU, cpu=8, memory=32768, timeout=9 * 3600, volumes=volumes,
              max_containers=2, retries=modal.Retries(max_retries=2, initial_delay=30.0))  # max_containers=2: at most two training runs in parallel
def run_training(config, run, max_hours):
    return train_on_gpu(config, run, max_hours)


@app.function(image=image, gpu='H100', cpu=12, memory=65536, timeout=9 * 3600, volumes=volumes,
              max_containers=2, retries=modal.Retries(max_retries=2, initial_delay=30.0))
def run_training_h100(config, run, max_hours):
    return train_on_gpu(config, run, max_hours)


@app.function(image=image, gpu='A100-80GB', cpu=12, memory=65536, timeout=9 * 3600, volumes=volumes,
              max_containers=1, retries=modal.Retries(max_retries=2, initial_delay=30.0))
def run_training_a100(config, run, max_hours):
    return train_on_gpu(config, run, max_hours)


def train_on_gpu(config, run, max_hours):
    """Train (or resume) /runs/sapc_moonshine/runs/<run>. Returns the final latest.json.

    max_hours is a budget for the run across all attempts: GPU time already used by earlier
    attempts (crash, preemption, a previous call) is read from budget.json and subtracted.
    """
    import time
    from moonshine.train import Trainer
    runs_volume.reload()
    folder = REMOTE / 'runs' / run
    folder.mkdir(parents=True, exist_ok=True)
    budget_path = folder / 'budget.json'
    used = json.loads(budget_path.read_text())['gpu_hours_used'] if budget_path.exists() else 0.0
    remaining = max_hours - used
    if remaining <= 0.05:
        return {'state': 'budget_exhausted', 'gpu_hours_used': used}
    print(json.dumps({'gpu_hours_used_before': used, 'gpu_hours_allowed_now': remaining}), flush=True)
    stop = threading.Event()
    committer = threading.Thread(target=commit_periodically, args=(stop, budget_path, used, time.monotonic()),
                                 daemon=True)
    committer.start()
    try:
        return Trainer(config, folder, remaining).fit()
    finally:
        stop.set()
        runs_volume.commit()


@app.local_entrypoint()
def train(config: str, run: str, max_hours: float = 7.5):
    settings = json.loads((SAPC_LOCAL / config).read_text())
    settings.pop('benchmark_policies', None)
    if max_hours > 8.5:
        raise ValueError('max_hours above 8.5 per run is not allowed (total budget $60 at L40S prices)')
    print(f'Training {run} on {GPU} for at most {max_hours} h '
          f'(GPU about ${GPU_HOURLY_USD * max_hours:.0f}, plus CPU/memory).')
    print(json.dumps(run_training.remote(settings, run, max_hours), indent=2))


# ---------------------------------------------------------------------------
# Stand-alone Dev evaluation (any family, any beam, no training run needed)
# ---------------------------------------------------------------------------

def evaluate_on_gpu(family_name, checkpoint, name, limit, beams, max_items, max_padded_seconds, clip_seconds=None,
                    task_prompt=None):
    """Transcribe Dev (a subset or all of it) and write predictions + quick scores to
    /runs/sapc_moonshine/evals/<name>. Resumable at the folder level: an existing results.json is kept."""
    import torch
    from moonshine.families import by_name
    from moonshine.evaluate import evaluate_on_dev
    out = REMOTE / 'evals' / name
    if (out / 'results.json').exists():
        return json.loads((out / 'results.json').read_text())
    family = by_name(family_name)
    if clip_seconds:
        family.eval_clip_seconds = float(clip_seconds)  # Cohere: decode long audio in chunks of this length
    if task_prompt:
        family.task_prompt = task_prompt  # Granite: the instruction in the chat prompt
    # Inference only: BF16 weights halve the memory and roughly double the speed.
    model = family.load(Path(checkpoint), dtype=torch.bfloat16).cuda().eval()
    processor = family.load_processor(Path(checkpoint))
    result = evaluate_on_dev(model, processor, REMOTE / 'manifests/dev.jsonl', out, limit, beams, max_items,
                             max_padded_seconds, log_every=500, transcribe=family.transcribe)
    result.update({'checkpoint': str(checkpoint), 'family': family_name, 'gpu': torch.cuda.get_device_name(),
                   'task_prompt': task_prompt})
    (out / 'results.json').write_text(json.dumps(result, indent=2))
    runs_volume.commit()
    return result


@app.function(image=image, gpu=GPU, cpu=8, memory=32768, timeout=6 * 3600, volumes=volumes, max_containers=2)
def run_evaluation(family_name, checkpoint, name, limit, beams, max_items, max_padded_seconds, clip_seconds=None,
                   task_prompt=None):
    return evaluate_on_gpu(family_name, checkpoint, name, limit, beams, max_items, max_padded_seconds, clip_seconds, task_prompt)


@app.local_entrypoint()
def evaluate(checkpoint: str, name: str, family: str = 'moonshine', limit: int = 1000, beams: int = 1,
             max_items: int = 32, max_padded_seconds: float = 512.0, task_prompt: str = ''):
    """e.g. modal run modal_runs/app.py::evaluate --family cohere --checkpoint /runs/experiments/.../step_0001000 \
           --name cohere_step1000_dev1000_beam4 --beams 4"""
    result = run_evaluation.remote(family, checkpoint, name, limit, beams, max_items, max_padded_seconds, None, task_prompt or None)
    print(json.dumps({k: result[k] for k in ('recordings', 'wer', 'cer', 'beams', 'capped_outputs', 'seconds', 'gpu')}, indent=2))


# ---------------------------------------------------------------------------
# Publishing to Hugging Face (from the volume; the token is passed per call, never stored)
# ---------------------------------------------------------------------------

@app.function(image=image, cpu=4, memory=16384, timeout=3 * 3600, volumes=volumes)
def publish_run(run, repo, title, family, extra, source_note, hf_token, folder=None):
    """Upload a run's best model (or an explicit checkpoint folder on the volume) with a model card."""
    import sys
    sys.path.insert(0, '/app/modal_runs')
    from publish import model_card
    from huggingface_hub import HfApi
    runs_volume.reload()
    run_folder = REMOTE / 'runs' / run
    weights = Path(folder) if folder else run_folder / 'best'
    events = [json.loads(l) for l in (run_folder / 'events.jsonl').open()] if (run_folder / 'events.jsonl').exists() else []
    config = json.loads((run_folder / 'config.json').read_text()) if (run_folder / 'config.json').exists() else {}
    api = HfApi(token=hf_token)
    api.create_repo(repo, repo_type='model', exist_ok=True, private=False)
    api.upload_folder(folder_path=str(weights), repo_id=repo, repo_type='model',
                      ignore_patterns=['trainer.pt', '*.next', 'best.json', 'export.json'])
    api.upload_file(path_or_fileobj=model_card(title, family, config, events, extra, source_note).encode(),
                    path_in_repo='README.md', repo_id=repo, repo_type='model', token=hf_token)
    return f'published {weights} -> https://huggingface.co/{repo}'


@app.function(image=image, cpu=2, memory=4096, timeout=1800, volumes=volumes)
def copy_folder(source, destination):
    """Snapshot a checkpoint folder on the volume (e.g. a run's live best/ before another run starts from it)."""
    import shutil
    runs_volume.reload()
    if Path(destination).exists():
        return f'{destination} already exists'
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns('trainer.pt', '*.next'))
    runs_volume.commit()
    return f'copied {source} -> {destination}'


@app.local_entrypoint()
def snapshot(source: str, destination: str):
    print(copy_folder.remote(source, destination))


@app.function(image=image, cpu=4, memory=20480, timeout=3600, volumes=volumes)
def cast_checkpoint_bf16(source, destination):
    """Copy a checkpoint folder with its weights cast to BF16 (half the download; the precision Dev was scored in)."""
    import shutil
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    runs_volume.reload()
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    tensors = {}
    with safe_open(str(source / 'model.safetensors'), framework='pt') as weights:
        for name in weights.keys():
            tensor = weights.get_tensor(name)
            tensors[name] = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
    save_file(tensors, str(destination / 'model.safetensors'), metadata={'format': 'pt'})
    for file in source.iterdir():
        if file.suffix == '.json' and file.name not in ('best.json', 'export.json'):
            shutil.copy2(file, destination / file.name)
    config = json.loads((destination / 'config.json').read_text())
    config['dtype'] = 'bfloat16'
    config.pop('torch_dtype', None)
    (destination / 'config.json').write_text(json.dumps(config, indent=2))
    runs_volume.commit()
    return f'{len(tensors)} tensors -> {destination} ({(destination / "model.safetensors").stat().st_size / 1e9:.2f} GB)'


@app.local_entrypoint()
def cast_bf16(source: str, destination: str):
    """e.g. modal run modal_runs/app.py::cast_bf16 --source /runs/experiments/.../step_0001000 --destination /runs/sapc_moonshine/inputs/cohere_step1000_bf16"""
    print(cast_checkpoint_bf16.remote(source, destination))


# ---------------------------------------------------------------------------
# Monitoring and download
# ---------------------------------------------------------------------------

@app.function(image=image, cpu=2, memory=8192, timeout=900, volumes=volumes)
def tensor_check(folder, keys):
    """Mean |value| of the named tensors in <folder>/model.safetensors (zero means a torn or empty write)."""
    from safetensors import safe_open
    runs_volume.reload()
    out = {}
    with safe_open(str(Path(folder) / 'model.safetensors'), framework='pt') as f:
        zero = 0
        for k in f.keys():
            t = f.get_tensor(k)
            if k in keys:
                out[k] = float(t.float().abs().mean())
            if float(t.float().abs().max()) == 0.0:
                zero += 1
    out['all_zero_tensors'] = zero
    return out


@app.local_entrypoint()
def check_tensors(folder: str):
    keys = ['model.encoder.layers.14.norm_out.weight', 'model.encoder.layers.14.self_attn.linear_k.bias',
            'model.transf_decoder._decoder.layers.7.second_sub_layer.out_projection.weight']
    print(json.dumps(tensor_check.remote(folder, keys), indent=1))


@app.function(image=image, cpu=2, memory=4096, timeout=1800, volumes=volumes)
def file_sha256(path):
    """SHA-256 of a file on the volume, to verify a local download against."""
    import hashlib
    runs_volume.reload()
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@app.local_entrypoint()
def sha256(path: str):
    print(file_sha256.remote(path))


@app.function(image=image, cpu=1, memory=1024, timeout=120)
def source_check():
    """SHA-256 of the mounted trainer files: confirms which code a deployment is running."""
    import hashlib
    root = Path('/app/moonshine')
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in sorted(root.glob('*.py'))}


@app.function(image=image, cpu=1, memory=2048, timeout=300, volumes=volumes)
def read_status(run):
    runs_volume.reload()
    folder = REMOTE / 'runs' / run
    events = [json.loads(line) for line in (folder / 'events.jsonl').open()] if (folder / 'events.jsonl').exists() else []
    latest = json.loads((folder / 'latest.json').read_text()) if (folder / 'latest.json').exists() else None
    updates = [e for e in events if e['event'] == 'update']
    return {'latest': latest, 'last_update': updates[-1] if updates else None,
            'dev': [{k: e[k] for k in ('step', 'tag', 'wer', 'cer', 'new_best')} for e in events if e['event'] == 'dev_eval']}


@app.local_entrypoint()
def status(run: str):
    print(json.dumps(read_status.remote(run), indent=2))


@app.local_entrypoint()
def download(run: str):
    """Copy a run's logs, evaluations and best model (not resumable checkpoints) into SAPC/runs/from_modal/<run>."""
    target = SAPC_LOCAL / 'runs/from_modal' / run
    prefix = f'sapc_moonshine/runs/{run}'
    wanted = ('config.json', 'events.jsonl', 'latest.json', 'balanced_sampling.json', 'data_fingerprint.json')
    count = 0
    for entry in runs_volume.iterdir(prefix, recursive=True):
        relative = entry.path[len(prefix) + 1:]
        if entry.type != modal.volume.FileEntryType.FILE:
            continue
        if not (relative in wanted or relative.startswith(('best/', 'evaluations/'))):
            continue
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('wb') as stream:
            for chunk in runs_volume.read_file(entry.path):
                stream.write(chunk)
        count += 1
    print(f'downloaded {count} files -> {target}')


# ---------------------------------------------------------------------------
# Data-pipeline probe: how fast can this container build training microbatches, without a GPU?
# ---------------------------------------------------------------------------

@app.function(image=image, cpu=12, memory=65536, timeout=1800, volumes=volumes)
def probe_data_pipeline(config, audio_readers=48, microbatches=6):
    """Time make_batch on real microbatches of the run's plan (audio read from the volume, speed
    perturbation of oversampled rows, feature extraction), with the thread counts the run uses."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    from moonshine.data import (add_target_tokens, balance_by_duration, keep_training_fields, load_processor,
                                oversample_by_etiology, plan_epoch, read_audio, read_jsonl, resolve)
    runs_volume.reload()
    processor = load_processor(resolve(config['init']))
    rows = keep_training_fields(add_target_tokens(read_jsonl(resolve(config['train_manifest'])), processor.tokenizer))
    rows, _ = balance_by_duration(rows, config['seed'], config.get('balance_max_repeats'))
    rows, _ = oversample_by_etiology(rows, config['seed'], config['etiology_oversampling'], config.get('oversample_speed_range'))
    plan = plan_epoch(rows, config['seed'], config['policy'])
    results = []
    with ThreadPoolExecutor(audio_readers) as readers:
        for update in plan[:microbatches // 2]:
            for microbatch in update:
                group = [rows[i] for i in microbatch]
                started = time.monotonic()
                audio = list(readers.map(read_audio, group))
                read_seconds = time.monotonic() - started
                started = time.monotonic()
                processor(audio, sampling_rate=16000, padding=True, return_attention_mask=True, return_tensors='pt')
                results.append({'recordings': len(group), 'padded_seconds': round(len(group) * max(float(r['duration']) for r in group)),
                                'speed_perturbed': sum(1 for r in group if r.get('speed', 1.0) != 1.0),
                                'read_seconds': round(read_seconds, 2), 'processor_seconds': round(time.monotonic() - started, 2)})
                print(json.dumps(results[-1]), flush=True)
    return results


@app.local_entrypoint()
def data_probe(config: str, audio_readers: int = 48):
    settings = json.loads((SAPC_LOCAL / config).read_text())
    settings.pop('benchmark_policies', None)
    print(json.dumps(probe_data_pipeline.remote(settings, audio_readers), indent=1))
