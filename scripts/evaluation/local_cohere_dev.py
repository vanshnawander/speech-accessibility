#!/usr/bin/env python3
"""Offline local Cohere baseline: stratified Dev-500 or all official Dev, with SCTK."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'training_deps'), str(ROOT / 'local_eval_deps'),
               str(ROOT / 'scripts'), str(ROOT / 'scripts/evaluation'),
               str(ROOT / 'submissions/track1/cohere_full')]
from _bootstrap import configure_local_imports
configure_local_imports()
from local_parakeet_full_dev import load_progress, read_rows, write_json
from quick_dev_eval import read_audio
from cohere_decoding import reassemble_english

BINS = [('short_1_3', 0, 3, 125), ('short_3_8', 3, 8, 125),
        ('long_8_20', 8, 20, 125), ('long_20_35', 20, 35, 75),
        ('long_over_35', 35, float('inf'), 50)]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def key(value):
    return hashlib.sha256(f'cohere-local-dev500-v1:{value}'.encode()).hexdigest()


def select(rows):
    """Round-robin speakers within duration strata; never select using text/errors."""
    chosen = []
    for name, low, high, count in BINS:
        by_speaker = {}
        for row in rows:
            if low < float(row['duration']) <= high:
                by_speaker.setdefault(row['speaker'], []).append(row)
        for recordings in by_speaker.values():
            recordings.sort(key=lambda row: key(row['id']), reverse=True)
        speakers = sorted(by_speaker, key=key)
        selected = []
        while len(selected) < count:
            before = len(selected)
            for speaker in speakers:
                if by_speaker[speaker]:
                    selected.append({**by_speaker[speaker].pop(), 'duration_group': name})
                    if len(selected) == count:
                        break
            if len(selected) == before:
                raise RuntimeError(f'Insufficient records for {name}')
        chosen.extend(selected)
    return chosen


def csv_write(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def duration_group(duration):
    return next(name for name, low, high, _ in BINS if low < duration <= high)


def prepare(out, full_dev=False):
    source = ROOT / 'local_parakeet_dev/Dev_full.csv'
    official = read_rows(source)
    if full_dev:
        if len(official) != 47929 or len({r['speaker'] for r in official}) != 124:
            raise RuntimeError('Expected the complete official Dev manifest')
        rows = [{**r, 'duration_group': duration_group(float(r['duration']))} for r in official]
    else:
        rows = select(official)
    path = out / 'sample.csv'
    if path.exists() and read_rows(path) != rows:
        raise RuntimeError('Existing sample differs from deterministic selection')
    csv_write(path, rows, list(rows[0]))
    for row in rows:
        if not Path(row['audio_filepath']).is_file():
            raise FileNotFoundError(row['audio_filepath'])
    report = {'records': len(rows), 'speakers': len({r['speaker'] for r in rows}),
              'source_sha256': sha(source), 'sample_sha256': sha(path),
              'audio_hours': sum(float(r['duration']) for r in rows) / 3600,
              'duration_min': min(float(r['duration']) for r in rows),
              'duration_max': max(float(r['duration']) for r in rows),
              'groups': {name: sum(r['duration_group'] == name for r in rows) for name, *_ in BINS},
              'selection': ('All official Dev recordings, preserving source order; no filtering' if full_dev else
                            'Deterministic speaker round-robin within duration strata; 250 <=8s / 250 >8s; no text/error filtering'),
              'representative_full_dev_estimate': full_dev}
    write_json(out / 'sample_report.json', report)
    return rows


def infer(out, model_path, rows, limit):
    import torch
    import transformers
    from transformers import AutoProcessor, CohereAsrForConditionalGeneration
    torch.set_num_threads(4)
    done = load_progress(out / 'predictions.jsonl', {r['id'] for r in rows})
    identity = {'model': str(model_path), 'weights_sha256': sha(model_path / 'model.safetensors'),
                'config_sha256': sha(model_path / 'config.json'),
                'tokenizer_sha256': sha(model_path / 'tokenizer.json'),
                'preprocessor_sha256': sha(model_path / 'preprocessor_config.json'),
                'sample_sha256': sha(out / 'sample.csv'), 'dtype': 'bfloat16',
                'torch': torch.__version__, 'transformers': transformers.__version__,
                'gpu': torch.cuda.get_device_name(), 'chunk_batch_size': 1,
                'language': 'en', 'punctuation': True, 'greedy': True,
                'max_new_tokens': 512, 'retry_max_new_tokens': 1000,
                'seed': 'First 32 bits of salted SHA256 of recording ID',
                'worker_sha256': sha(__file__)}
    config = out / 'evaluation_config.json'
    if config.exists() and json.loads(config.read_text()) != identity:
        raise RuntimeError('Evaluation settings changed; use a new output directory')
    write_json(config, identity)
    pending = [row for row in rows if row['id'] not in done]
    if not pending:
        return
    print('Loading offline BF16 checkpoint:', json.dumps(identity), flush=True)
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    model = CohereAsrForConditionalGeneration.from_pretrained(
        str(model_path), local_files_only=True, dtype=torch.bfloat16,
        device_map='cuda').eval()
    torch.cuda.reset_peak_memory_stats()
    started, processed = time.monotonic(), 0
    with (out / 'predictions.jsonl').open('a', encoding='utf-8') as stream:
        for row in pending[:limit or None]:
            begin = time.monotonic()
            torch.manual_seed(int(key(row['id'])[:8], 16))
            inputs = processor([read_audio(row['audio_filepath'])], sampling_rate=16000,
                               language='en', punctuation=True, return_tensors='pt')
            chunks = inputs.pop('audio_chunk_index')
            texts, capped, lengths = [], False, []
            with torch.inference_mode():
                for index in range(len(chunks)):
                    chunk = {k: v[index:index+1].to('cuda', dtype=torch.bfloat16)
                             if v.is_floating_point() else v[index:index+1].to('cuda')
                             for k, v in inputs.items()}
                    prompt = chunk['decoder_input_ids'].shape[1]
                    output = model.generate(**chunk, do_sample=False, num_beams=1,
                                            max_new_tokens=512, use_cache=True)
                    if not (output[0, prompt:] == model.config.eos_token_id).any():
                        output = model.generate(**chunk, do_sample=False, num_beams=1,
                                                max_new_tokens=1000, use_cache=True)
                    capped |= not bool((output[0, prompt:] == model.config.eos_token_id).any())
                    lengths.append(output.shape[1] - prompt)
                    texts.append(processor.tokenizer.decode(output[0], skip_special_tokens=True))
                    del output, chunk
            torch.cuda.synchronize()
            record = {'id': row['id'], 'raw_hypos': reassemble_english(texts, chunks)[0],
                      'duration': float(row['duration']), 'duration_group': row['duration_group'],
                      'chunks': len(chunks), 'generation_capped': capped, 'generated_lengths': lengths,
                      'elapsed_seconds': time.monotonic() - begin,
                      'peak_gpu_gb': torch.cuda.max_memory_allocated() / 1e9}
            stream.write(json.dumps(record) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
            processed += 1
            done[row['id']] = record
            elapsed = time.monotonic() - started
            progress = {'completed': len(done), 'total': len(rows),
                        'session_seconds': round(elapsed, 1),
                        'eta_minutes': round((len(rows) - len(done)) * elapsed / processed / 60, 1),
                        'last': record}
            write_json(out / 'progress.json', progress)
            if processed <= 3 or processed % 10 == 0 or len(done) == len(rows):
                print(json.dumps(progress), flush=True)


def official_score(out, rows, predictions, label):
    work = out / 'scores' / label
    work.mkdir(parents=True, exist_ok=True)
    csv_write(work / 'manifest.csv', rows, list(rows[0]))
    csv_write(work / 'predictions.csv', [{'id': r['id'], 'raw_hypos': predictions[r['id']]}
                                        for r in rows], ['id', 'raw_hypos'])
    for number, column in ((1, 'norm_text_with_disfluency'), (2, 'norm_text_without_disfluency')):
        (work / f'ref{number}.sample.norm.trn').write_text(''.join(
            f"{r[column]} (utt{i:06d})\n" for i, r in enumerate(rows, 1)), encoding='utf-8')
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    environment['PATH'] = str(ROOT / 'external/SCTK/bin') + os.pathsep + environment.get('PATH', '')
    environment['PYTHONPATH'] = os.pathsep.join(map(str, [ROOT / 'training_deps', ROOT / 'local_eval_deps']))
    subprocess.run([sys.executable, str(ROOT / 'SAPC-template/utils/evaluate.py'),
                    '--split', 'sample', '--hyp-csv', str(work / 'predictions.csv'),
                    '--manifest-csv', str(work / 'manifest.csv'), '--ref-dir', str(work),
                    '--eval-dir', str(work / 'sclite'), '--out-json', str(work / 'metrics.json')],
                   env=environment, check=True)
    metrics = json.loads((work / 'metrics.json').read_text())
    if metrics['n_utts'] != len(rows):
        raise RuntimeError('Incomplete scoring')
    return metrics


def score(out, rows):
    done = load_progress(out / 'predictions.jsonl', {r['id'] for r in rows})
    if len(done) != len(rows):
        raise RuntimeError(f'Require every prediction: {len(done)}/{len(rows)}')
    models = {'cohere_base_bf16': {uid: p['raw_hypos'] for uid, p in done.items()}}
    comparison = ROOT / 'artifacts/parakeet_full_dev_step004600/predictions.csv'
    if comparison.exists():
        saved = {r['id']: r['raw_hypos'] for r in read_rows(comparison)}
        if all(r['id'] in saved for r in rows):
            models['parakeet_lora_step4600_saved_batch32'] = saved
    results = {}
    for name, predictions in models.items():
        short = [r for r in rows if float(r['duration']) <= 8]
        long = [r for r in rows if float(r['duration']) > 8]
        groups = {f'all_{len(rows)}': rows, f'short_{len(short)}': short,
                  f'long_{len(long)}': long,
                  **{group: [r for r in rows if r['duration_group'] == group] for group, *_ in BINS}}
        results[name] = {group: official_score(out, selected, predictions, name + '/' + group)
                         for group, selected in groups.items()}
    report = {'sample': json.loads((out / 'sample_report.json').read_text()), 'scores': results,
              'generation_capped_records': sum(p['generation_capped'] for p in done.values()),
              'generation_capped_ids': [p['id'] for p in done.values() if p['generation_capped']],
              'empty_outputs': sum(not p['raw_hypos'].strip() for p in done.values()),
              'peak_gpu_gb': max(p['peak_gpu_gb'] for p in done.values()),
              'inference_seconds': sum(p['elapsed_seconds'] for p in done.values()),
              'scoring': 'Official normalization + SCTK SGML/UNK + clipped min-two-reference WER/CER',
              'comparison_limit': 'Saved Parakeet batch-32 BF16 outputs, Cohere native chunk batch 1; same recording IDs and scorer'}
    write_json(out / 'results.json', report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'infer', 'score', 'run'])
    parser.add_argument('--model', type=Path, default=ROOT / 'cohere-transcribe')
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/cohere_local_dev500')
    parser.add_argument('--limit', type=int, default=0, help='Decode at most this many new clips for a smoke test')
    parser.add_argument('--full-dev', action='store_true', help='Evaluate all 47,929 official Dev recordings')
    args = parser.parse_args()
    if args.full_dev and args.output == ROOT / 'artifacts/cohere_local_dev500':
        args.output = ROOT / 'artifacts/cohere_local_full_dev'
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = prepare(args.output, args.full_dev)
        if args.action in ('infer', 'run'):
            infer(args.output, args.model.resolve(), rows, args.limit)
        if args.action in ('score', 'run'):
            score(args.output, rows)


if __name__ == '__main__':
    main()
