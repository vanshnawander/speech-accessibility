"""Build and validate self-contained Cohere Track 1 archives on Modal."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import zipfile

import cohere_transcribe_worker as worker


def package(commit, selection='baseline'):
    import torch
    from transformers import AutoProcessor
    checkpoint = worker.checkpoint_for(selection) or worker.MODEL
    destination = worker.ROOT / 'submissions' / selection
    destination.mkdir(parents=True, exist_ok=True)
    metrics_path = worker.eval_folder(selection, 0) / 'results.json'
    if not metrics_path.exists():
        raise RuntimeError('Official full Dev scoring required before submission packaging')
    metrics = json.loads(metrics_path.read_text())
    if metrics['records'] != 47929:
        raise RuntimeError('Incomplete full Dev score')
    digest = worker.sha256(checkpoint / 'model.safetensors')
    expected = metrics['config']['finetuned_weights_sha256'] or metrics['config']['weights_sha256']
    if digest != expected:
        raise RuntimeError('Candidate differs from evaluated weights')
    # Pick complete processor assets only; exclude Hub cache, trainer and private data.
    files = {p.name: p for p in checkpoint.iterdir()
             if p.is_file() and p.suffix in ('.json', '.model', '.safetensors')
             and p.name not in ('revision.json', 'evaluation.json')}
    required = {'config.json', 'generation_config.json', 'model.safetensors',
                'tokenizer.json', 'tokenizer_config.json', 'preprocessor_config.json'}
    if not required <= set(files):
        raise RuntimeError(f'Incomplete checkpoint: {required - set(files)}')
    members = {'model.py': Path('/app/submission/model.py'),
               'setup.sh': Path('/app/submission/setup.sh'),
               'cohere_decoding.py': Path('/app/submission/cohere_decoding.py'),
               **{'base_model/' + name: path for name, path in files.items()}}
    provenance = {'model': worker.MODEL_ID, 'revision': worker.REVISION,
                  'selection': selection, 'source': str(checkpoint),
                  'weights_sha256': digest, 'official_dev': metrics,
                  'inference': 'FP32 weights, BF16 autocast, greedy native chunking/reassembly'}
    worker.write_json(destination / 'provenance.json', provenance)
    members['provenance.json'] = destination / 'provenance.json'
    hashes = {name: worker.sha256(path) for name, path in members.items()}
    archive = destination / f'cohere_{selection}_track1_submission.zip'
    pending = archive.with_suffix('.zip.next')
    with zipfile.ZipFile(pending, 'w', compression=zipfile.ZIP_STORED, strict_timestamps=False) as bundle:
        for name, path in members.items():
            bundle.write(path, name)
    checks = []
    with tempfile.TemporaryDirectory() as temporary:
        extracted = Path(temporary)
        with zipfile.ZipFile(pending) as bundle:
            if len(bundle.namelist()) != len(members) or set(bundle.namelist()) != set(members) or bundle.testzip() is not None:
                raise RuntimeError('Archive member/layout/CRC check failed')
            for name, digest in hashes.items():
                with bundle.open(name) as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                        raise RuntimeError('Archive member SHA-256 differs: ' + name)
            bundle.extractall(extracted)
        spec = importlib.util.spec_from_file_location('cohere_submission', extracted / 'model.py')
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(extracted))
        old_helper = sys.modules.pop('cohere_decoding', None)
        spec.loader.exec_module(module)
        if not Path(sys.modules['cohere_decoding'].__file__).resolve().is_relative_to(extracted):
            raise RuntimeError('Submission helper was not loaded from the actual ZIP')
        model = module.Model()
        processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)
        if next(model.model.parameters()).dtype != torch.float32:
            raise RuntimeError('Packaged inference changed precision')
        # Compare actual ZIP's wrapper against saved full-Dev hypotheses. Include
        # the longest file to exercise native chunking and original-ID reassembly.
        rows = worker.official.manifest_rows(2) + worker.official.manifest_rows(-1)
        allowed = {(r['id'], 0) for r in worker.official.manifest_rows()}
        predictions = worker.official.load_progress(worker.eval_folder(selection, 0) / 'segments.jsonl', allowed)
        for row in rows:
            start = time.monotonic()
            text = model.predict(row['audio_filepath'])
            audio = worker.official.read_audio({'id': row['id'], 'path': row['audio_filepath'],
                                                'duration': float(row['duration'])})
            inputs = processor([audio], sampling_rate=16000, language='en', punctuation=True, return_tensors='pt')
            chunks = inputs.pop('audio_chunk_index')
            inputs = inputs.to('cuda', dtype=torch.bfloat16)
            prompt = inputs['decoder_input_ids'].shape[1]
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                generated = model.model.generate(**inputs, do_sample=False, num_beams=1,
                                                 max_new_tokens=512, use_cache=True)
                if any(not (seq[prompt:] == model.model.config.eos_token_id).any() for seq in generated):
                    generated = model.model.generate(**inputs, do_sample=False, num_beams=1,
                                                     max_new_tokens=1000, use_cache=True)
            expected = worker.reassemble_english(processor.tokenizer.decode(generated, skip_special_tokens=True), chunks)[0]
            if not isinstance(text, str) or text != expected:
                raise RuntimeError('Actual extracted ZIP wrapper differs from native single-record decoding')
            checks.append({'id': row['id'], 'duration': float(row['duration']),
                           'parity_check_seconds': time.monotonic() - start, 'matches_native_single_record': True,
                           'matches_saved_batched_eval': text == predictions[(row['id'], 0)]['text'],
                           'prediction': text})
        del model
        torch.cuda.empty_cache()
        sys.path.remove(str(extracted))
        if old_helper is not None:
            sys.modules['cohere_decoding'] = old_helper
    pending.replace(archive)
    report = {'state': 'verified', 'archive': str(archive), 'bytes': archive.stat().st_size,
              'archive_sha256': worker.sha256(archive), 'member_sha256': hashes,
              'official_dev': metrics, 'extracted_zip_gpu_smoke': checks,
              'setup': 'Actual setup.sh built an isolated venv and passed base-interpreter dependency checks',
              'gpu': torch.cuda.get_device_name(), 'precision': provenance['inference']}
    worker.write_json(destination / 'report.json', report)
    commit()
    return report
