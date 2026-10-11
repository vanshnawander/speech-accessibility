"""Resumable full Dev decoding and official scoring inside Modal."""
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

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import wave

SOURCE = Path('/source/SAPC2-train-dev/manifest/Dev.csv')
BASE = Path('/models/parakeet-ultra')
RUN = Path('/runs/main/finetuning_runs/lora_l40s_b32_parallel')
OUT = Path('/runs/evaluations/parakeet_ultra_step004600_full_dev_v1')
EXPECTED_RECORDS = 47929
SOURCE_SHA256 = 'c61a993372b6195099c56fab7d9c5ffc4f72dd23caeb266740b51eb081fa4b96'


def digest(path):
    """Return a file SHA-256 digest using bounded reads."""
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    """Atomically publish a finite JSON status or configuration record."""
    pending = path.with_suffix(path.suffix+'.next')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    pending.replace(path)


def manifest_rows():
    """Verify the audited official Dev CSV hash and return rows with unique recording IDs."""
    if digest(SOURCE) != SOURCE_SHA256:
        raise RuntimeError('Official Dev manifest differs from the audited source')
    with SOURCE.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != EXPECTED_RECORDS or len({r['id'] for r in rows}) != EXPECTED_RECORDS:
        raise RuntimeError('Full Dev must have 47,929 unique IDs')
    if len({r['speaker'] for r in rows}) != 124:
        raise RuntimeError('Dev speaker count changed')
    for row in rows:
        parts = Path(row['audio_filepath']).parts
        if len(parts) != 4 or parts[:3] != ('processed','Dev',row['speaker']) or not parts[3].endswith('.wav'):
            raise RuntimeError(f"Unexpected audio path: {row['audio_filepath']}")
        row['audio_filepath'] = str(Path('/prepared').joinpath(*parts))
        duration = float(row['duration'])
        if not math.isfinite(duration) or duration <= 0:
            raise RuntimeError(f"Invalid audio duration: {row['id']}")
    return rows


def batches(rows, batch_size=32, padded_audio_seconds=320):
    """Bound padding memory and group similar lengths without dropping rows."""
    if batch_size < 1 or padded_audio_seconds <= 0:
        raise ValueError('Invalid batch limits')
    batch = []
    for row in sorted(rows, key=lambda r:(float(r['duration']),r['id'])):
        if batch and (len(batch) >= batch_size or (len(batch)+1)*float(row['duration']) > padded_audio_seconds):
            yield batch
            batch = []
        batch.append(row)
    if batch:
        yield batch


def load_predictions(path, allowed_ids):
    """Recover an interrupted JSONL tail and load unique predictions belonging to the allowed Dev IDs."""
    if not path.exists():
        return {}
    records, offset = {}, 0
    lines = path.read_bytes().splitlines(keepends=True)
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if i != len(lines)-1 or line.endswith(b'\n'):
                raise RuntimeError('Prediction log is corrupt')
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            path.with_name(f'interrupted_tail_{stamp}.bin').write_bytes(line)
            with path.open('r+b') as stream:
                stream.truncate(offset)
            break
        if row['id'] not in allowed_ids or row['id'] in records or not isinstance(row['raw_hypos'], str):
            raise RuntimeError('Duplicate, invalid or unknown prediction')
        records[row['id']] = row
        offset += len(line)
    if lines and offset == sum(map(len,lines)) and not lines[-1].endswith(b'\n'):
        with path.open('ab') as stream:
            stream.write(b'\n')
    return records


def decode_full_dev(commit, batch_size=32):
    """Load the pinned Parakeet adapter, resume L40S full Dev decoding, and periodically commit predictions."""
    import numpy as np
    import torch
    import transformers
    from peft import PeftModel
    from transformers import ParakeetForTDT, ParakeetFeatureExtractor, ParakeetTokenizer, ParakeetProcessor
    rows = manifest_rows()
    snapshot = json.loads(Path('/app/parakeet_snapshot.json').read_text())
    adapter = RUN/'best_adapter'
    for root, hashes in ((BASE,snapshot['base_sha256']), (adapter,snapshot['adapter_sha256'])):
        for name, expected in hashes.items():
            if digest(root/name) != expected:
                raise RuntimeError(f'Base/step-4600 adapter hash mismatch: {root/name}')
    config = {'adapter_step':4600, 'adapter_sha256':snapshot['adapter_sha256'],
              'base_sha256':snapshot['base_sha256'], 'manifest_sha256':SOURCE_SHA256,
              'records':EXPECTED_RECORDS, 'batch_size':batch_size, 'padded_audio_seconds':320,
              'precision':'bfloat16', 'transformers':transformers.__version__,
              'gpu':torch.cuda.get_device_name(), 'worker_sha256':digest(Path(__file__)),
              'decoding':'greedy TDT, no user token cap, encoder-derived stopping'}
    if 'L40S' not in config['gpu']:
        raise RuntimeError(f"Expected L40S, got {config['gpu']}")
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'config.json').exists():
        if json.loads((OUT/'config.json').read_text()) != config:
            if (OUT/'predictions.jsonl').exists() and (OUT/'predictions.jsonl').stat().st_size:
                raise RuntimeError('Resume configuration differs from the saved run')
            write_json(OUT/'config.json', config)
    else:
        write_json(OUT/'config.json', config)
    done = load_predictions(OUT/'predictions.jsonl', {r['id'] for r in rows})
    print(json.dumps({'event':'gpu_ready', **config, 'already_decoded':len(done)}), flush=True)
    if len(done) == len(rows):
        return {'decoded':len(done), 'output':str(OUT)}
    torch.set_num_threads(12)
    torch.manual_seed(42)
    model = ParakeetForTDT.from_pretrained(str(BASE), local_files_only=True, dtype=torch.bfloat16).to('cuda')
    model.generation_config.decoder_start_token_id = model.config.blank_token_id
    model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False).eval()
    processor = ParakeetProcessor(feature_extractor=ParakeetFeatureExtractor(feature_size=128),
                                 tokenizer=ParakeetTokenizer.from_pretrained(str(BASE), local_files_only=True))
    suppress = list(range(model.config.vocab_size, model.config.vocab_size+len(model.config.durations)))

    def read_audio(row):
        """Read and validate a prepared mono 16 kHz waveform for Parakeet inference."""
        with wave.open(row['audio_filepath'], 'rb') as stream:
            if (stream.getframerate(),stream.getnchannels(),stream.getsampwidth()) != (16000,1,2):
                raise RuntimeError(f"Invalid WAV format: {row['id']}")
            frames = stream.getnframes()
            samples = np.frombuffer(stream.readframes(frames), dtype='<i2')
        if len(samples) != frames or abs(frames/16000-float(row['duration'])) > .02:
            raise RuntimeError(f"Truncated/wrong-duration WAV: {row['id']}")
        return samples.astype(np.float32)/32768

    def predict(audio):
        """Decode one waveform with the configured token suppression and return its text."""
        inputs = processor(audio, sampling_rate=16000, padding=True, return_tensors='pt').to('cuda').to(dtype=torch.bfloat16)
        with torch.inference_mode():
            generated = model.generate(**inputs, suppress_tokens=suppress)
            # EncoderExhaustedCriteria marks each clip finished independently,
            # but GenerationMixin continues generating for it until the longest
            # clip finishes. Trim these extra tokens using TDT frame durations.
            lengths = model.get_base_model().encoder._get_subsampling_output_length(
                inputs['attention_mask'].sum(-1))
            frame_starts = generated.durations.cumsum(-1)-generated.durations
            valid = frame_starts < lengths[:,None]
        texts = [processor.decode(ids[mask],skip_special_tokens=True).strip()
                 for ids,mask in zip(generated.sequences,valid)]
        if len(texts) != len(audio):
            raise RuntimeError('Incorrect number of batch predictions')
        return texts

    # Check actual batched decoding against single-recording decoding before
    # committing bulk predictions. This audit also warms up the CUDA kernels.
    ordered = sorted(rows, key=lambda r:float(r['duration']))
    audit_rows = [ordered[round((len(ordered)-1)*q)] for q in (.05,.15,.25,.4,.5,.65,.75,.9)]
    audio = [read_audio(row) for row in audit_rows]
    batched, singles = predict(audio), [predict([sample])[0] for sample in audio]
    audit = {'records':len(audio), 'matches':sum(a==b for a,b in zip(batched,singles)),
             'comparisons':[{'id':row['id'],'batch':a,'single':b} for row,a,b in zip(audit_rows,batched,singles)]}
    write_json(OUT/'batch_audit.json', audit)
    commit()
    print(json.dumps({'event':'batch_audit', **audit}), flush=True)
    # BF16 batch geometry can change a greedy token near a decision boundary.
    # Save the paired output so the scoring protocol remains transparent.

    pending = [row for row in rows if row['id'] not in done]
    started, initial_count, saved_count = time.monotonic(), len(done), len(done)
    with ThreadPoolExecutor(max_workers=12) as readers, (OUT/'predictions.jsonl').open('a') as stream:
        for batch in batches(pending, batch_size):
            started_batch = time.monotonic()
            texts = predict(list(readers.map(read_audio,batch)))
            elapsed_batch = time.monotonic()-started_batch
            for row,text in zip(batch,texts):
                record = {'id':row['id'],'raw_hypos':text,'duration':float(row['duration']),
                          'batch_records':len(batch),'batch_seconds':elapsed_batch}
                stream.write(json.dumps(record,allow_nan=False)+'\n')
                done[row['id']] = record
            stream.flush()
            if len(done)-saved_count >= 512 or len(done) == len(rows):
                elapsed = time.monotonic()-started
                remaining = elapsed/(len(done)-initial_count)*(len(rows)-len(done))
                status = {'state':'decoding','completed':len(done),'total':len(rows),
                          'elapsed_seconds':elapsed,'eta_seconds':round(remaining),
                          'estimated_finish_utc':(datetime.now(timezone.utc)+timedelta(seconds=remaining)).isoformat(),
                          'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9,
                          'updated_utc':datetime.now(timezone.utc).isoformat()}
                write_json(OUT/'status.json',status)
                os.fsync(stream.fileno())
                commit()
                saved_count = len(done)
                print(json.dumps(status),flush=True)
    result = {'decoded':len(done),'output':str(OUT),'decoding_seconds':time.monotonic()-started,
              'peak_gpu_gb':torch.cuda.max_memory_allocated()/1e9}
    write_json(OUT/'decode_result.json',result)
    commit()
    return result


def score_full_dev(commit):
    """Score the complete ordered Dev prediction set with official SCTK and commit the result."""
    rows = manifest_rows()
    done = load_predictions(OUT/'predictions.jsonl', {r['id'] for r in rows})
    if len(done) != len(rows):
        raise RuntimeError(f'Incomplete full Dev decoding: {len(done)}/{len(rows)}')
    with (OUT/'predictions.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=['id','raw_hypos'])
        writer.writeheader()
        writer.writerows({'id':r['id'],'raw_hypos':done[r['id']]['raw_hypos']} for r in rows)
    for i,column in ((1,'norm_text_with_disfluency'),(2,'norm_text_without_disfluency')):
        with (OUT/f'ref{i}.Dev-full.norm.trn').open('w') as stream:
            for index,row in enumerate(rows,1):
                stream.write(f"{row[column]} (utt{index:06d})\n")
    write_json(OUT/'status.json',{'state':'scoring','completed':len(done),'total':len(rows)})
    commit()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    env['PATH'] = '/opt/SCTK/bin:'+env.get('PATH','')
    subprocess.run([sys.executable,'/app/SAPC-template/utils/evaluate.py',
                    '--split','Dev-full','--hyp-csv',str(OUT/'predictions.csv'),
                    '--manifest-csv',str(SOURCE),'--ref-dir',str(OUT),
                    '--eval-dir',str(OUT/'sclite'),'--out-json',str(OUT/'wer_cer.json')],
                   check=True,env=env)
    metrics = json.loads((OUT/'wer_cer.json').read_text())
    if metrics['n_utts'] != EXPECTED_RECORDS or not all(math.isfinite(metrics[k]) for k in ('wer','cer')):
        raise RuntimeError('Full Dev score count/values are invalid')
    result = {**metrics,'adapter_step':4600,'speakers':124,
              'audio_hours':sum(float(r['duration']) for r in rows)/3600,
              'scoring':'competition normalization + sclite + SGML/UNK + clipped min-two-reference WER/CER',
              'config':json.loads((OUT/'config.json').read_text()),
              'completed_utc':datetime.now(timezone.utc).isoformat()}
    write_json(OUT/'results.json',result)
    write_json(OUT/'status.json',{'state':'complete',**metrics,'adapter_step':4600})
    commit()
    print(json.dumps(result,indent=2),flush=True)
    return result
