#!/usr/bin/env python3
"""Prepare official Dev, resume local Parakeet decoding, and score accuracy and token timing.

The CLI separates prepare/check, GPU infer, and CPU score actions. The run action
sequences inference and scoring after the full Dev and model identity checks.
"""
from __future__ import annotations

# Local workflows live in purpose-specific folders; Modal uploads helpers flat under /app.
import sys as _sys
from pathlib import Path as _Path

_source_root = _Path(__file__).resolve().parent.parent
if (_source_root / "_bootstrap.py").is_file() and _source_root.name == "scripts":
    _sys.path.insert(0, str(_source_root))
    from _bootstrap import configure_local_imports as _configure_local_imports
    _PROJECT_ROOT = _configure_local_imports()
else:
    _PROJECT_ROOT = _Path(__file__).resolve().parent

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import wave

ROOT = _PROJECT_ROOT
WORK = ROOT / 'local_parakeet_dev'
# Staged packages match Modal and leave the shared fi-bench env untouched.
sys.path[:0] = [str(ROOT/'training_deps'), str(ROOT/'local_eval_deps'), str(ROOT/'SAPC-template/utils')]
from download_parakeet_best import sha256


def write_json(path, data):
    """Atomically replace a JSON report, rejecting NaN and infinite numeric values."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix+'.next')
    pending.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    pending.replace(path)


def read_rows(path):
    """Read a CSV manifest and require nonempty rows with unique recording IDs."""
    with Path(path).open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise RuntimeError('Manifest must be nonempty with unique IDs')
    return rows


def prepare(data_root, expected_records, expected_speakers, source_manifest=None):
    """Match local WAVs to official Dev IDs and references, validate audio, and write ordered manifests and TRN files."""
    data_root = Path(data_root).resolve()
    candidates = []
    speakers = sorted(data_root.glob('*.json'))
    if len(speakers) != expected_speakers:
        raise RuntimeError(f'Expected {expected_speakers} speakers, got {len(speakers)}')
    for metadata in speakers:
        data = json.loads(metadata.read_text())
        for item in data['Files']:
            name = Path(str(item['Filename'])).name
            text = (item.get('Prompt') or {}).get('Transcript')
            if not name.lower().endswith('.wav') or not isinstance(text, str) or not text.strip():
                raise RuntimeError(f'Missing audio filename/reference: {metadata}: {name}')
            text = re.sub(r'^#dis\s*\n', '', text, count=1).replace('\n', '')
            # Local WAV filenames retain the resampling suffix; official IDs do not.
            candidates.append({'id':Path(name).stem.removesuffix('_16kHz'), 'speaker':metadata.stem,
                               'etiology':str(data.get('Etiology') or ''),
                               'audio_filepath':str(data_root/metadata.stem/name), 'text':text})
    if len({r['id'] for r in candidates}) != len(candidates):
        raise RuntimeError('Duplicate local recording IDs')
    local = {row['id']:row for row in candidates}
    source_manifest = Path(source_manifest or WORK/'Dev_official_source.csv').resolve()
    official = read_rows(source_manifest)
    official_ids = {row['id'] for row in official}
    if len(official) != expected_records or len({r['speaker'] for r in official}) != expected_speakers:
        raise RuntimeError('Official Dev manifest has an unexpected recording/speaker count')
    metadata_differences = []
    selected = []
    for row in official:
        if row['id'] not in local or row['speaker'] != local[row['id']]['speaker']:
            raise RuntimeError(f"Official Dev audio is missing/mismatched: {row['id']}")
        if row['text'] != local[row['id']]['text']:
            metadata_differences.append(row['id'])
        selected.append({**local[row['id']], 'text':row['text'], 'etiology':row['etiology'],
                         'source_duration':row['duration'],
                         'norm_text_with_disfluency':row['norm_text_with_disfluency'],
                         'norm_text_without_disfluency':row['norm_text_without_disfluency']})
    extras = [row for row in candidates if row['id'] not in official_ids]

    def inspect(row):
        """Validate a local WAV and attach exact duration and file identity for the prepared Dev manifest."""
        path = Path(row['audio_filepath'])
        with wave.open(str(path), 'rb') as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth(), audio.getcomptype()) != (16000, 1, 2, 'NONE'):
                raise RuntimeError(f'Expected 16 kHz mono PCM16 WAV: {path}')
            frames = audio.getnframes()
        stat = path.stat()
        if frames < 1 or stat.st_size < frames*2:
            raise RuntimeError(f'Empty/truncated audio: {path}')
        if abs(frames/16000-float(row['source_duration'])) > .02:
            raise RuntimeError(f'Local WAV duration differs from official Dev: {path}')
        return {**row, 'duration':frames/16000, 'frames':frames,
                'audio_size':stat.st_size, 'audio_mtime_ns':stat.st_mtime_ns}

    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(inspect, selected))
    WORK.mkdir(parents=True, exist_ok=True)
    manifest = WORK/'Dev_full.csv'
    pending = manifest.with_suffix('.next.csv')
    refs = [WORK/f'ref{i}.Dev-full.norm.trn' for i in (1, 2)]
    with pending.open('w', newline='', encoding='utf-8') as stream, \
            refs[0].with_suffix('.next.trn').open('w', encoding='utf-8') as ref1, \
            refs[1].with_suffix('.next.trn').open('w', encoding='utf-8') as ref2:
        writer = None
        for index, row in enumerate(rows, 1):
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            ref1.write(f"{row['norm_text_with_disfluency']} (utt{index:06d})\n")
            ref2.write(f"{row['norm_text_without_disfluency']} (utt{index:06d})\n")
    pending.replace(manifest)
    for path in refs:
        path.with_suffix('.next.trn').replace(path)
    if extras:
        with (WORK/'local_only_recordings.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(extras[0]))
            writer.writeheader()
            writer.writerows(extras)
    write_json(WORK/'reference_metadata_differences.json', metadata_differences)
    result = {'records':len(rows), 'speakers':len(speakers),
              'audio_hours':sum(r['duration'] for r in rows)/3600,
              'min_duration':min(r['duration'] for r in rows),
              'max_duration':max(r['duration'] for r in rows), 'data_root':str(data_root),
              'duration_or_transcript_filter':None, 'manifest_sha256':sha256(manifest),
              'source_manifest':str(source_manifest), 'source_manifest_sha256':sha256(source_manifest),
              'local_recordings':len(local), 'local_recordings_outside_official_dev':len(extras),
              'metadata_reference_differences':len(metadata_differences),
              'metadata_difference_details':'reference_metadata_differences.json',
              'reference_source':'official provided normalized references, preserving their order',
              'reference_sha256':{p.name:sha256(p) for p in refs}}
    write_json(WORK/'manifest_summary.json', result)
    print(json.dumps(result, indent=2))


def load_snapshot(path=None):
    """Load a downloaded adapter snapshot and verify its base-model and adapter file identities."""
    if path is None:
        path = json.loads((WORK/'snapshot_path.json').read_text())['snapshot']
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    data['adapter_directory'] = str(path.parent/'adapter')
    return path, data


def preflight(args):
    """Validate the full Dev manifest and model snapshot before returning rows and reproducible evaluation identity."""
    manifest = Path(args.manifest).resolve()
    data = json.loads((manifest.parent/'manifest_summary.json').read_text())
    rows = read_rows(manifest)
    if len(rows) != data['records'] or sha256(manifest) != data['manifest_sha256']:
        raise RuntimeError('Prepared full Dev manifest changed')
    if sha256(data['source_manifest']) != data['source_manifest_sha256']:
        raise RuntimeError('Official source manifest changed')
    for name, expected in data['reference_sha256'].items():
        if sha256(manifest.parent/name) != expected:
            raise RuntimeError(f'Normalized reference changed: {name}')
    for row in rows:
        stat = Path(row['audio_filepath']).stat()
        if (stat.st_size, stat.st_mtime_ns) != (int(row['audio_size']), int(row['audio_mtime_ns'])):
            raise RuntimeError(f"Audio changed since preparation: {row['id']}")
    snapshot_path, snapshot = load_snapshot(args.snapshot)
    base, adapter = Path(args.base or snapshot['base_directory']).resolve(), Path(snapshot['adapter_directory'])
    for directory, hashes in ((base, snapshot['base_sha256']), (adapter, snapshot['adapter_sha256'])):
        for name, expected in hashes.items():
            if sha256(directory/name) != expected:
                raise RuntimeError(f'Checkpoint hash mismatch: {directory/name}')
    expected = {'torch':'2.9.1', 'transformers':'5.16.1', 'tokenizers':'0.23.2',
                'safetensors':'0.8.0', 'peft':'0.20.0', 'torchmetrics':'1.8.2'}
    versions = {name:importlib.metadata.version(name) for name in expected}
    if any(versions[name].split('+')[0] != version for name, version in expected.items()):
        raise RuntimeError(f'Unexpected evaluation dependencies: {versions}')
    sclite = ROOT/'external/SCTK/bin/sclite'
    if not sclite.is_file() or not os.access(sclite, os.X_OK):
        raise RuntimeError('Local sclite is missing')
    identity = {'snapshot':str(snapshot_path), 'adapter_step':snapshot['step'],
                'adapter_sha256':snapshot['adapter_sha256'], 'base_sha256':snapshot['base_sha256'],
                'manifest_sha256':data['manifest_sha256'], 'records':len(rows), 'versions':versions,
                'precision':'bfloat16', 'batch_size':1, 'device':args.device, 'warmup_count':args.warmup,
                'decoding':'greedy TDT; default encoder-derived length; no user token cap',
                'timing_protocol':'offline full-clip request with per-token text observer v1',
                'implementation_sha256':sha256(Path(__file__)),
                'scoring_sha256':{name:sha256(ROOT/'SAPC-template/utils'/name) for name in
                    ('evaluate.py','compute_metrics.py','normalize_hyp.py','metrics/wer.py','metrics/cer.py',
                     'normalizer/text_normalizer_hf.py')}}
    return rows, base, adapter, identity


class TextTimingObserver:
    """GenerationMixin streamer: token.cpu() waits for GPU token computation.

    The initial decoder prompt and blank/special tokens do not start TTFT.
    Prefix decoding overhead is included in the observed wall-clock latency.
    """
    def __init__(self, decode, start, skip_ids, clock=time.perf_counter):
        """Initialize token timing with a decoder, monotonic start, and IDs to skip from visible text."""
        self.decode, self.start, self.skip_ids, self.clock = decode, start, set(skip_ids), clock
        self.prompt, self.ended = True, False
        self.ids, self.text = [], ''
        self.first_text = self.first_token = self.last_token = None

    def put(self, value):
        """Observe emitted token IDs, excluding prompt tokens, and timestamp the first nonempty decoded text."""
        if self.prompt:
            self.prompt = False
            return
        for token in value.reshape(-1).tolist():
            if token in self.skip_ids:
                continue
            self.ids.append(token)
            now = self.clock()-self.start
            if self.first_token is None:
                self.first_token = now
            self.last_token = now
            text = self.decode(self.ids).strip()
            if text:
                if self.first_text is None:
                    self.first_text = self.clock()-self.start
                self.text = text

    def end(self):
        """Mark completion of token streaming without creating a fabricated visible-token timestamp."""
        self.ended = True


def load_progress(path, expected_ids):
    """Recover an interrupted final line; reject duplicate/foreign IDs."""
    if not path.exists():
        return {}
    data = path.read_bytes()
    records, offset = {}, 0
    lines = data.splitlines(keepends=True)
    for index, line in enumerate(lines):
        try:
            record = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if index != len(lines)-1 or line.endswith(b'\n'):
                raise RuntimeError('Corrupt prediction log before final incomplete line')
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            path.with_name(f'interrupted_tail_{stamp}.bin').write_bytes(line)
            with path.open('r+b') as stream:
                stream.truncate(offset)
            break
        uid = record['id']
        if uid not in expected_ids or uid in records or not isinstance(record['raw_hypos'], str):
            raise RuntimeError(f'Duplicate, unknown, or invalid prediction: {uid}')
        records[uid] = record
        offset += len(line)
    if records and data and not data.endswith(b'\n') and offset == len(data):
        with path.open('ab') as stream:
            stream.write(b'\n')
    return records


def infer(args):
    """Decode or resume full Dev on the local GPU, persisting each prediction and token/text timing observation."""
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import ParakeetForTDT, ParakeetFeatureExtractor, ParakeetTokenizer, ParakeetProcessor
    rows, base, adapter, identity = preflight(args)
    torch.cuda.set_device(args.device)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('Evaluation requires a CUDA GPU with BF16 support')
    torch.set_num_threads(8)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    identity.update({'gpu':torch.cuda.get_device_name(), 'seed':42, 'tf32':False,
                     'sctk_commit':subprocess.check_output(['git','-C',str(ROOT/'external/SCTK'),'rev-parse','HEAD'], text=True).strip()})
    config_path, progress_path = out/'evaluation_config.json', out/'predictions.jsonl'
    if config_path.exists():
        if json.loads(config_path.read_text()) != identity:
            raise RuntimeError('Existing predictions have different weights/data/settings; choose a new output directory')
    elif progress_path.exists():
        raise RuntimeError('Prediction log exists without evaluation identity')
    else:
        write_json(config_path, identity)
    done = load_progress(progress_path, {r['id'] for r in rows})
    if len(done) == len(rows):
        print('All recordings decoded; use score to calculate metrics.')
        return
    model = ParakeetForTDT.from_pretrained(str(base), local_files_only=True, dtype=torch.bfloat16).to(args.device)
    model.generation_config.decoder_start_token_id = model.config.blank_token_id
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False).eval()
    processor = ParakeetProcessor(feature_extractor=ParakeetFeatureExtractor(feature_size=128),
                                 tokenizer=ParakeetTokenizer.from_pretrained(str(base), local_files_only=True))
    suppress = list(range(model.config.vocab_size, model.config.vocab_size+len(model.config.durations)))
    skip = set(processor.tokenizer.all_special_ids) | {model.config.blank_token_id} | set(suppress)
    # Synthetic warmups run only when inference is explicitly requested.
    with torch.inference_mode():
        for _ in range(args.warmup):
            inputs = processor(np.zeros(16000, dtype=np.float32), sampling_rate=16000, return_tensors='pt')
            model.generate(**inputs.to(args.device).to(dtype=torch.bfloat16), suppress_tokens=suppress)
    torch.cuda.synchronize(args.device)
    started, initial_count = time.perf_counter(), len(done)
    with progress_path.open('a', encoding='utf-8') as stream, torch.inference_mode():
        for row in rows:
            if row['id'] in done:
                continue
            torch.cuda.synchronize(args.device)
            torch.cuda.reset_peak_memory_stats(args.device)
            request_start = time.perf_counter()
            with wave.open(row['audio_filepath'], 'rb') as audio:
                samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype='<i2').astype(np.float32)/32768
            if len(samples) != int(row['frames']):
                raise RuntimeError(f"Unexpected audio frame count: {row['id']}")
            inputs = processor(samples, sampling_rate=16000, return_tensors='pt').to(args.device).to(dtype=torch.bfloat16)
            observer = TextTimingObserver(lambda ids:processor.decode(ids, skip_special_tokens=True), request_start, skip)
            generated = model.generate(**inputs, suppress_tokens=suppress, streamer=observer)
            torch.cuda.synchronize(args.device)
            text = processor.decode(generated.sequences[0], skip_special_tokens=True).strip()
            final_time = time.perf_counter()-request_start
            if not observer.ended or text != observer.text:
                raise RuntimeError(f"Streamer/final text disagree: {row['id']}")
            duration = float(row['duration'])
            record = {'id':row['id'], 'raw_hypos':text, 'duration':duration,
                      'ttft_sec':observer.first_text, 'ttlt_sec':final_time,
                      'first_token_sec':observer.first_token, 'last_token_sec':observer.last_token,
                      'buffered_ttft_from_audio_start_sec':None if observer.first_text is None else duration+observer.first_text,
                      'rtf':final_time/duration, 'peak_gpu_gb':torch.cuda.max_memory_allocated(args.device)/1e9}
            stream.write(json.dumps(record, allow_nan=False)+'\n')
            stream.flush()
            if (len(done)+1) % 100 == 0:
                os.fsync(stream.fileno())
            done[row['id']] = record
            if len(done) % 25 == 0 or len(done) == len(rows):
                remaining = (time.perf_counter()-started)/(len(done)-initial_count)*(len(rows)-len(done))
                print(json.dumps({'completed':len(done), 'total':len(rows), 'eta_hours':remaining/3600,
                                  'last_ttft_sec':observer.first_text, 'last_ttlt_sec':final_time}), flush=True)


def summary(values):
    """Summarize finite timing observations with mean and percentiles, excluding undefined measurements."""
    values = sorted(value for value in values if value is not None)
    if not values:
        return {'count':0, 'mean':None, 'p50':None, 'p90':None, 'p95':None, 'p99':None}
    def quantile(q):
        """Interpolate the requested percentile among sorted, defined timing observations."""
        pos = (len(values)-1)*q
        low, high = math.floor(pos), math.ceil(pos)
        return values[low] if low == high else values[low]*(high-pos)+values[high]*(pos-low)
    return {'count':len(values), 'mean':sum(values)/len(values),
            **{f'p{int(q*100)}':quantile(q) for q in (.5, .9, .95, .99)}}


def score(args):
    """Require complete predictions, run official SCTK WER/CER, and aggregate saved local decoding timings."""
    rows, _, _, identity = preflight(args)
    out = Path(args.output)
    config = json.loads((out/'evaluation_config.json').read_text())
    if any(config.get(key) != value for key, value in identity.items()):
        raise RuntimeError('Evaluation identity changed since decoding')
    done = load_progress(out/'predictions.jsonl', {r['id'] for r in rows})
    if len(done) != len(rows):
        raise RuntimeError(f'Full Dev scoring requires every prediction: {len(done)}/{len(rows)}')
    predictions = out/'predictions.csv'
    with predictions.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['id', 'raw_hypos'])
        writer.writeheader()
        writer.writerows({'id':r['id'], 'raw_hypos':done[r['id']]['raw_hypos']} for r in rows)
    environment = dict(os.environ)
    environment['CUDA_VISIBLE_DEVICES'] = ''  # Scoring is CPU only.
    environment['PYTHONPATH'] = os.pathsep.join([str(ROOT/'training_deps'), str(ROOT/'local_eval_deps')])
    environment['PATH'] = str(ROOT/'external/SCTK/bin')+os.pathsep+environment.get('PATH','')
    subprocess.run([sys.executable,str(ROOT/'SAPC-template/utils/evaluate.py'),
                    '--split','Dev-full','--hyp-csv',str(predictions),
                    '--manifest-csv',str(Path(args.manifest).resolve()),
                    '--ref-dir',str(Path(args.manifest).resolve().parent),
                    '--eval-dir',str(out/'sclite'),'--out-json',str(out/'wer_cer.json')], check=True, env=environment)
    accuracy = json.loads((out/'wer_cer.json').read_text())
    if accuracy['n_utts'] != len(rows):
        raise RuntimeError('Scoring returned an incomplete utterance count')
    latency = {'protocol':'offline whole-clip GPU with observable text during greedy decoding',
               'records':len(rows), 'empty_outputs':sum(not r['raw_hypos'].strip() for r in done.values()),
               'ttft_definition':'first nonempty decoded text observed minus full-WAV request start; includes reading, preprocessing and encoder',
               'ttlt_definition':'final text returned minus full-WAV request start (audio fully available at start)',
               'buffered_ttft_definition':'audio duration + offline TTFT; calculated buffering latency, not measured streaming playback',
               'competition_streaming_latency':False,
               'instrumentation':'per-token cumulative prefix decoding; CPU observation overhead included',
               'warmup_excluded':True,
               **{name:summary(r[name] for r in done.values()) for name in
                  ('ttft_sec','ttlt_sec','first_token_sec','last_token_sec','buffered_ttft_from_audio_start_sec','rtf')},
               'aggregate_rtf':sum(r['ttlt_sec'] for r in done.values())/sum(r['duration'] for r in done.values()),
               'peak_gpu_gb':max(r['peak_gpu_gb'] for r in done.values())}
    write_json(out/'latency.json', latency)
    write_json(out/'results.json', {'accuracy':accuracy, 'latency':latency, 'evaluation_config':config})
    print(json.dumps({'accuracy':accuracy, 'latency':latency}, indent=2))


def main():
    """Dispatch prepare, check, infer, score, or run actions; decoding starts only for infer and run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare','check','infer','score','run'])
    parser.add_argument('--data-root', default=str(ROOT/'dev'))
    parser.add_argument('--source-manifest', default=str(WORK/'Dev_official_source.csv'))
    parser.add_argument('--expected-records', type=int, default=47929)
    parser.add_argument('--expected-speakers', type=int, default=124)
    parser.add_argument('--manifest', default=str(WORK/'Dev_full.csv'))
    parser.add_argument('--snapshot')
    parser.add_argument('--base')
    parser.add_argument('--output')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--warmup', type=int, default=2)
    args = parser.parse_args()
    if args.warmup < 0 or not args.device.startswith('cuda:'):
        parser.error('Choose a CUDA device and nonnegative warmup count')
    if args.action == 'prepare':
        prepare(args.data_root, args.expected_records, args.expected_speakers, args.source_manifest)
        return
    _, snapshot = load_snapshot(args.snapshot)
    args.output = args.output or str(WORK/f"step_{snapshot['step']:06d}")
    if args.action == 'check':
        _, _, _, identity = preflight(args)
        print(json.dumps({'ready':True, 'gpu_initialized':False, **identity}, indent=2))
    else:
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        with (output/'evaluation.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Another process is using this evaluation output directory') from None
            if args.action in ('infer', 'run'):
                infer(args)
            if args.action in ('score', 'run'):
                score(args)


if __name__ == '__main__':
    main()
