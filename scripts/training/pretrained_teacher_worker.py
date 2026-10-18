"""Cohere sequence labels with bounded concurrent CPU preparation."""
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
import shutil
import time

import torch

from compact_ctc_worker import GPUUtilization, TEACHER_SHA, read_rows, sha, teacher_prepare, write_json


def decode(model, processor, inputs, chunks, count, native_batch):
    from cohere_lora_worker import to_gpu, reassemble_english
    prompt = inputs['decoder_input_ids'].shape[1]
    texts, capped = [''] * len(chunks), [False] * len(chunks)
    def generate(start, end):
        group = None
        try:
            group = to_gpu({k: v[start:end] for k, v in inputs.items()})
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                output = model.generate(**group, do_sample=False, num_beams=1, max_new_tokens=512, use_cache=True)
            sequences = output.cpu().tolist()
            del output, group
            group = None
        except torch.cuda.OutOfMemoryError:
            del group; gc.collect(); torch.cuda.empty_cache()
            if end - start == 1:
                raise
            middle = (start + end) // 2
            generate(start, middle); generate(middle, end)
            return
        for index, sequence in enumerate(sequences, start):
            if model.config.eos_token_id not in sequence[prompt:]:
                one = to_gpu({k: v[index:index+1] for k, v in inputs.items()})
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    retry = model.generate(**one, do_sample=False, num_beams=1, max_new_tokens=1000, use_cache=True)
                sequence = retry[0].cpu().tolist()
                del one, retry
            capped[index] = model.config.eos_token_id not in sequence[prompt:]
            texts[index] = processor.tokenizer.decode(sequence, skip_special_tokens=True)
    for start in range(0, len(chunks), native_batch):
        generate(start, min(start + native_batch, len(chunks)))
    merged = reassemble_english(texts, chunks)
    if len(merged) != count:
        raise ValueError('Teacher reassembly omitted recordings')
    flags = [any(capped[i] for i, (sample, _) in enumerate(chunks) if sample == index) for index in range(count)]
    return merged, flags


def run(data, output, checkpoint, commit=lambda: None, seconds=3150):
    from transformers import AutoProcessor, CohereAsrForConditionalGeneration
    data, output, checkpoint = Path(data), Path(output), Path(checkpoint)
    torch.set_num_threads(2)
    identity = {'weights_sha256': sha(checkpoint / 'model.safetensors'), 'train_sha256': sha(data),
                'worker_sha256': sha(__file__), 'policy': '256 records/2048 padded seconds; 4 CPU batches ahead; 32 readers; 128 short or 32 long native chunks'}
    if identity['weights_sha256'] != TEACHER_SHA:
        raise ValueError('Unexpected teacher weights')
    marker = output / 'identity.json'
    previous = json.loads(marker.read_text())
    path = output / 'predictions.jsonl'
    if previous != identity:
        if (output / 'prefetch_handoff.json').exists() or previous['weights_sha256'] != TEACHER_SHA or previous['train_sha256'] != sha(data):
            raise ValueError('Unapproved teacher identity change')
        shutil.copy2(path, output / 'predictions_before_prefetch.jsonl')
        content = path.read_bytes()
        complete = content[:content.rfind(b'\n')+1]
        path.write_bytes(complete)
        write_json(output / 'prefetch_handoff.json', {'old_identity': previous, 'new_identity': identity,
                   'retained_sha256': sha(path), 'discarded_incomplete_tail_bytes': len(content)-len(complete),
                   'reason': 'Stopped old allocation after measured CPU preparation bottleneck; no student training started'})
        write_json(marker, identity)
    all_rows = read_rows(data)
    done = {r['id']: r for r in read_rows(path)}
    if set(done) - {r['id'] for r in all_rows}:
        raise ValueError('Foreign teacher IDs')
    pending = sorted((r for r in all_rows if r['id'] not in done), key=lambda r: (r['duration'], r['id']))
    batches, batch = [], []
    for row in pending:
        if batch and (len(batch) >= 256 or (len(batch)+1) * row['duration'] > 2048):
            batches.append(batch); batch = []
        batch.append(row)
    if batch:
        batches.append(batch)
    processor = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True)
    model = CohereAsrForConditionalGeneration.from_pretrained(str(checkpoint), local_files_only=True,
                dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
    started = time.monotonic()
    telemetry = []
    with ThreadPoolExecutor(32) as readers, ThreadPoolExecutor(4) as prefetch, path.open('a') as stream, GPUUtilization() as utilization:
        futures = {i: prefetch.submit(teacher_prepare, processor, batches[i], readers) for i in range(min(4, len(batches)))}
        for index, batch in enumerate(batches):
            start = time.monotonic()
            inputs, chunks = futures.pop(index).result()
            wait = time.monotonic() - start
            if index + 4 < len(batches):
                futures[index+4] = prefetch.submit(teacher_prepare, processor, batches[index+4], readers)
            start = time.monotonic()
            texts, caps = decode(model, processor, inputs, chunks, len(batch), 128 if batch[-1]['duration'] < 8 else 32)
            elapsed = time.monotonic() - start
            for row, text, capped in zip(batch, texts, caps):
                value = {'id': row['id'], 'text': text, 'generation_capped': capped}
                stream.write(json.dumps(value) + '\n'); done[row['id']] = value
            stream.flush()
            event = {'batch_records': len(batch), 'data_wait_seconds': wait, 'decode_seconds': elapsed,
                     'audio_seconds_per_compute_second': sum(r['duration'] for r in batch) / elapsed,
                     'peak_allocated_gb': torch.cuda.max_memory_allocated() / 1e9, **utilization.summary()}
            telemetry.append(event)
            report = {'completed': len(done), 'required': len(all_rows), 'elapsed_seconds': time.monotonic()-started, 'last_batch': event}
            write_json(output / 'live.json', report); commit()
            if index % 10 == 0:
                print(json.dumps(report), flush=True)
            if time.monotonic()-started >= seconds:
                for future in futures.values():
                    future.cancel()
                break
    report = {'completed': len(done), 'required': len(all_rows), 'complete': len(done) == len(all_rows),
              'prediction_sha256': sha(path), 'identity': identity, 'batches': telemetry}
    write_json(output / 'progress.json', report); commit()
    return report
