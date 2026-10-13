"""Snapshot and package the best available Moonshine refinement WER/CER weights."""
from pathlib import Path
import json
import modal

HERE = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/app')
app = modal.App('sapc2-moonshine-candidate-packages')
runs = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)
prepared = modal.Volume.from_name('sapc2-prepared', create_if_missing=False)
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


@app.function(image=image, cpu=12, memory=24576, timeout=6*3600,
              volumes={'/runs': runs, '/prepared': prepared})
def package(tag='20261011'):
    """Select a fixed snapshot, test every checkpoint on CPU, and write complete ZIPs."""
    import csv
    import gc
    import hashlib
    import os
    import shutil
    import sys
    import tempfile
    import time
    import wave
    import zipfile
    import numpy as np
    import torch
    import torchaudio
    import torchvision

    if not tag or any(ch not in '0123456789abcdefghijklmnopqrstuvwxyz_-' for ch in tag):
        raise ValueError('Tag must be a safe lowercase directory name')
    runs.reload()
    root = Path('/runs/exports') / f'moonshine_candidates_{tag}'
    root.mkdir(parents=True, exist_ok=True)
    if (root/'report.json').exists():
        return json.loads((root/'report.json').read_text())

    def digest(path):
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(4*1024*1024), b''):
                h.update(block)
        return h.hexdigest()

    records, unavailable = [], []
    for path in sorted(TRAINING.glob('eval_*.json')):
        record = json.loads(path.read_text())
        source = TRAINING / f'dev_step_{record["step"]:06d}'
        recovered = TRAINING/'retained_wer_models'/source.name
        if not all((source/name).is_file() for name in FILES) and all((recovered/name).is_file() for name in FILES):
            source = recovered
        item = {'step': record['step'], 'wer': record['dev']['wer'], 'cer': record['dev']['cer'],
                'dev_records': record['dev']['records'], 'source': str(source),
                'scoring': record['dev']['scoring']}
        if item['dev_records'] != 500:
            raise RuntimeError('Mixed Dev samples cannot rank candidates')
        (records if all((source/name).is_file() for name in FILES) else unavailable).append(item)
    if len(records) < 5:
        raise RuntimeError(f'At least five saved evaluated candidates required; found {len(records)}')
    wer = sorted(records, key=lambda r: (r['wer'], r['cer']))[:5]
    cer = sorted(records, key=lambda r: (r['cer'], r['wer']))[:5]
    selected = sorted({r['step']: r for r in wer+cer}.values(), key=lambda r: r['step'])
    sys.path.insert(0, '/app')
    if torch.__version__ != '2.9.1+cpu' or torch.version.cuda is not None or torchaudio.__version__ != '2.9.1+cpu' or torchvision.__version__ != '0.24.1+cpu':
        raise RuntimeError('Expected matched CPU PyTorch/audio/vision')
    with Path('/runs/main/quick_dev_results/dev_200.csv').open(newline='') as stream:
        sample = next(row for row in csv.DictReader(stream) if float(row.get('duration', '6')) >= 3)
    audio_path = Path('/prepared') / sample['audio_filepath']
    with wave.open(str(audio_path), 'rb') as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (16000,1,2):
            raise RuntimeError('Invalid smoke WAV')
        audio = np.frombuffer(stream.readframes(stream.getnframes()), dtype='<i2').astype(np.float32)/32768
    # Use one temporary inference directory, replacing it only after releasing its model.
    report = {'training_dir': str(TRAINING), 'tag': tag, 'available_evaluated_weights': len(records),
              'unavailable_evaluations': unavailable, 'best_five_wer_steps': [r['step'] for r in wer],
              'best_five_cer_steps': [r['step'] for r in cer], 'selected': [],
              'selection': 'union of best five WER and best five CER among saved Dev500 checkpoints',
              'cpu_dependencies': {'torch': torch.__version__, 'torchaudio': torchaudio.__version__,
                                   'torchvision': torchvision.__version__},
              'smoke_audio_id': sample['id'], 'hosted_scoring_reproduced': False}
    for record in selected:
        source = Path(record['source'])
        started = time.monotonic()
        tested_weights_sha256 = digest(source/'model.safetensors')
        with tempfile.TemporaryDirectory(prefix='moonshine_submission_') as temp:
            stage = Path(temp)
            # Link immutable checkpoints; packaging does not copy or mutate training files.
            (stage/'checkpoint').symlink_to(source, target_is_directory=True)
            shutil.copy2('/app/model.py', stage/'model.py')
            shutil.copy2('/app/setup.sh', stage/'setup.sh')
            # Invoke the unmodified submission constructor at this packaged path.
            import importlib.util
            spec = importlib.util.spec_from_file_location(f'candidate_{record["step"]}', stage/'model.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            model = module.Model()
            if next(model._model.parameters()).device.type != 'cpu':
                raise RuntimeError('Track 2 model is not on CPU')
            partials = []
            model.set_partial_callback(partials.append)
            for offset in range(0, len(audio), 1600):
                if not isinstance(model.accept_chunk(audio[offset:offset+1600]), str):
                    raise RuntimeError('Invalid chunk return type')
            final = model.input_finished()
            if not final or not partials or model.input_finished() != final:
                raise RuntimeError('Nonempty partial/final or idempotence check failed')
            model.reset()
            if model.input_finished() != '' or model.accept_chunk(np.empty(0, dtype=np.float32)) != '':
                raise RuntimeError('Reset state leaked')
            model.accept_chunk(audio[:8000])
            short = model.input_finished()
            model.reset()
            model.accept_chunk(np.resize(audio, 21*16000+800))
            boundary = model.input_finished()
            if not isinstance(short, str) or not boundary or model.input_finished() != boundary:
                raise RuntimeError('Short-final or 20-second boundary check failed')
            del model
            gc.collect()
            hashes = {f'checkpoint/{name}': digest(source/name) for name in FILES}
            if hashes['checkpoint/model.safetensors'] != tested_weights_sha256:
                raise RuntimeError('Checkpoint changed during CPU smoke')
            hashes.update({name: digest(stage/name) for name in ('model.py','setup.sh')})
            archive = root/f'moonshine_step{record["step"]:06d}_submission.zip'
            pending = archive.with_suffix('.pending.zip')
            with zipfile.ZipFile(pending, 'w', compression=zipfile.ZIP_DEFLATED,
                                 compresslevel=1, allowZip64=True, strict_timestamps=False) as bundle:
                for name in sorted(hashes):
                    bundle.write(stage/name, name)
            with zipfile.ZipFile(pending) as bundle:
                if set(bundle.namelist()) != set(hashes) or bundle.testzip() is not None:
                    raise RuntimeError('ZIP layout or CRC failure')
                for name, expected in hashes.items():
                    h = hashlib.sha256()
                    with bundle.open(name) as stream:
                        for block in iter(lambda: stream.read(4*1024*1024), b''):
                            h.update(block)
                    if h.hexdigest() != expected:
                        raise RuntimeError(f'Archive member changed: {name}')
            os.replace(pending, archive)
            item = {**record, 'archive': str(archive), 'archive_sha256': digest(archive),
                    'bytes': archive.stat().st_size, 'member_sha256': hashes,
                    'cpu_smoke': {'passed': True, 'final': final, 'partials': partials,
                                  'short_final': short, 'boundary_final': boundary,
                                  'elapsed_seconds': time.monotonic()-started}}
            report['selected'].append(item)
            (root/'progress.json').write_text(json.dumps(report, indent=2)+'\n')
            runs.commit()
            print(json.dumps({'event': 'candidate_packaged', **item}), flush=True)
    (root/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    runs.commit()
    return report


@app.local_entrypoint()
def main(tag: str = '20261011', local_only: bool = False):
    """Save the package snapshot and download verified upload ZIPs without weight duplication."""
    import hashlib
    import subprocess
    import zipfile
    from concurrent.futures import ThreadPoolExecutor
    import os
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    destination = HERE/'artifacts/moonshine_refinement/submissions'/tag
    destination.mkdir(parents=True, exist_ok=True)
    result = (json.loads((destination/'report.json').read_text()) if local_only else package.remote(tag))
    (destination/'report.json').write_text(json.dumps(result, indent=2)+'\n')
    def download(record):
        local = destination/Path(record['archive']).name
        pending = local.with_suffix('.pending.zip')
        if not local.exists() and pending.is_file() and pending.stat().st_size == record['bytes']:
            with pending.open('rb') as stream:
                complete = hashlib.file_digest(stream,'sha256').hexdigest() == record['archive_sha256']
            if complete:
                pending.replace(local)
        if not local.exists():
            # Reuse an already verified immutable snapshot without duplicating weights.
            for existing in destination.parent.glob('*/' + local.name):
                if existing == local or existing.stat().st_size != record['bytes']:
                    continue
                with existing.open('rb') as stream:
                    matches = hashlib.file_digest(stream, 'sha256').hexdigest() == record['archive_sha256']
                if matches:
                    os.link(existing, local)
                    break
        from download_verified_file import download as verified_download
        verified_download('sapc2-training-runs',record['archive'].removeprefix('/runs/'),
                          local,record['archive_sha256'],record['bytes'])
        h = hashlib.sha256()
        with local.open('rb') as stream:
            for block in iter(lambda: stream.read(4*1024*1024), b''):
                h.update(block)
        if h.hexdigest() != record['archive_sha256']:
            raise RuntimeError(f'Download hash mismatch: {local}')
        with zipfile.ZipFile(local) as bundle:
            if set(bundle.namelist()) != set(record['member_sha256']) or bundle.testzip() is not None:
                raise RuntimeError(f'Corrupt/incomplete local package: {local}')
        print(json.dumps({'event': 'local_zip_verified', 'path': str(local)}), flush=True)
    # Downloads are independent; cap concurrency to avoid saturating memory/network.
    best_wer = min(result['selected'],key=lambda r:r['wer'])['step']
    best_cer = min(result['selected'],key=lambda r:r['cer'])['step']
    order = sorted(result['selected'],key=lambda r:(r['step'] not in (best_wer,best_cer),r['step']))
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(download, order))
    rows = ['# Moonshine submission candidates', '',
            'Complete Track 2 archives: full model weights, `model.py`, and `setup.sh`.', '',
            'Ranked by quick dual-reference Dev-500 metrics among saved checkpoints. '
            'These are not full-Dev CPU streaming scores or hosted leaderboard scores.', '',
            '| Step | WER (%) | CER (%) | Upload ZIP |',
            '| --- | ---: | ---: | --- |']
    for record in result['selected']:
        name = Path(record['archive']).name
        rows.append(f'| {record["step"]} | {100*record["wer"]:.4f} | '
                    f'{100*record["cer"]:.4f} | [{name}]({name}) |')
    rows += ['', 'Archive SHA-256 and every member hash are in [report.json](report.json).',
             'All archives passed CPU streaming contract tests on Modal. Exact competition-image '
             'verification is recorded separately in `competition_verification.json` when complete.',
             f'{len(result["unavailable_evaluations"])} historical evaluations lacked saved weights '
             'and could not enter this selection. Best-WER retention used a separate worker during training.', '']
    (destination/'README.md').write_text('\n'.join(rows))
    print(json.dumps(result, indent=2))
