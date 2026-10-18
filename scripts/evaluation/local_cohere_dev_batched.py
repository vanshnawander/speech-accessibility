#!/usr/bin/env python3
"""Memory-bounded local Cohere full Dev inference, with durable batch predictions."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import time

import local_cohere_dev as base


def batches(rows, max_items=16, padded_seconds=120):
    pending = []
    for row in sorted(rows, key=lambda r: (float(r['duration']), r['id'])):
        if pending and (len(pending) >= max_items or
                        float(row['duration']) * (len(pending) + 1) > padded_seconds):
            yield pending
            pending = []
        pending.append(row)
    if pending:
        yield pending


def transcribe(model, processor, rows, readers, chunk_batch_size):
    import torch
    begin = time.monotonic()
    audio = list(readers.map(base.read_audio, [r['audio_filepath'] for r in rows]))
    inputs = processor(audio, sampling_rate=16000, language='en', punctuation=True, return_tensors='pt')
    chunks = inputs.pop('audio_chunk_index')
    prompt = inputs['decoder_input_ids'].shape[1]
    texts, caps, lengths = [''] * len(chunks), [False] * len(chunks), [0] * len(chunks)
    oom_fallbacks = 0

    def decode_range(start, end):
        nonlocal oom_fallbacks
        chunk = None
        try:
            chunk = {k: v[start:end].to('cuda', dtype=torch.bfloat16)
                     if v.is_floating_point() else v[start:end].to('cuda')
                     for k, v in inputs.items()}
            output = model.generate(**chunk, do_sample=False, num_beams=1,
                                    max_new_tokens=512, use_cache=True)
            outputs = output.cpu().tolist()
            del output, chunk
            chunk = None
        except torch.cuda.OutOfMemoryError:
            del chunk
            torch.cuda.empty_cache()
            if end - start == 1:
                raise
            oom_fallbacks += 1
            middle = (start + end) // 2
            decode_range(start, middle)
            decode_range(middle, end)
            return
        for index, sequence in enumerate(outputs, start):
            if model.config.eos_token_id not in sequence[prompt:]:
                single = {k: v[index:index + 1].to('cuda', dtype=torch.bfloat16)
                          if v.is_floating_point() else v[index:index + 1].to('cuda')
                          for k, v in inputs.items()}
                retry = model.generate(**single, do_sample=False, num_beams=1,
                                       max_new_tokens=1000, use_cache=True)
                sequence = retry[0].cpu().tolist()
                del single, retry
            caps[index] = model.config.eos_token_id not in sequence[prompt:]
            lengths[index] = (sequence[prompt:].index(model.config.eos_token_id) + 1
                              if not caps[index] else len(sequence) - prompt)
            texts[index] = processor.tokenizer.decode(sequence, skip_special_tokens=True)

    with torch.inference_mode():
        for start in range(0, len(chunks), chunk_batch_size):
            decode_range(start, min(start + chunk_batch_size, len(chunks)))
    torch.cuda.synchronize()
    merged = base.reassemble_english(texts, chunks)
    if len(merged) != len(rows):
        raise RuntimeError('Native chunk reassembly omitted recordings')
    elapsed = time.monotonic() - begin
    records = []
    for index, row in enumerate(rows):
        positions = [i for i, (sample, _) in enumerate(chunks) if sample == index]
        records.append({'id': row['id'], 'raw_hypos': merged[index],
                        'duration': float(row['duration']), 'duration_group': row['duration_group'],
                        'chunks': len(positions), 'generation_capped': any(caps[i] for i in positions),
                        'generated_lengths': [lengths[i] for i in positions],
                        'elapsed_seconds': elapsed / len(rows), 'batch_seconds': elapsed,
                        'batch_records': len(rows), 'oom_fallbacks': oom_fallbacks,
                        'peak_gpu_gb': torch.cuda.max_memory_allocated() / 1e9})
    return records


def main():
    import torch
    import transformers
    from transformers import AutoProcessor, CohereAsrForConditionalGeneration
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['benchmark', 'run', 'score'])
    parser.add_argument('--output', type=Path, default=base.ROOT / 'artifacts/cohere_local_full_dev_batched')
    parser.add_argument('--chunk-batch-size', type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = base.prepare(args.output, full_dev=True)
        if args.action == 'score':
            base.score(args.output, rows)
            return
        done = base.load_progress(args.output / 'predictions.jsonl', {r['id'] for r in rows})
        folder = base.ROOT / 'cohere-transcribe'
        identity = {'model': str(folder), 'weights_sha256': base.sha(folder / 'model.safetensors'),
                    'config_sha256': base.sha(folder / 'config.json'),
                    'preprocessor_sha256': base.sha(folder / 'preprocessor_config.json'),
                    'tokenizer_sha256': base.sha(folder / 'tokenizer.json'),
                    'sample_sha256': base.sha(args.output / 'sample.csv'), 'dtype': 'bfloat16',
                    'torch': torch.__version__, 'transformers': transformers.__version__,
                    'gpu': torch.cuda.get_device_name(), 'chunk_batch_size': args.chunk_batch_size,
                    'max_record_batch_size': 16, 'padded_audio_seconds': 120,
                    'decoding': 'English, punctuation, native chunks, greedy, 512 new tokens; unfinished chunks alone retry 1000',
                    'oom_behavior': 'Bisect native chunk batch, retaining every recording; fail if one chunk does not fit',
                    'timing': 'Amortized batch elapsed time per recording; not individual request latency',
                    'worker_sha256': base.sha(__file__), 'helper_sha256': base.sha(base.__file__)}
        config = args.output / 'evaluation_config.json'
        if config.exists() and json.loads(config.read_text()) != identity:
            raise RuntimeError('Evaluation identity changed')
        base.write_json(config, identity)
        torch.set_num_threads(4)
        processor = AutoProcessor.from_pretrained(str(folder), local_files_only=True)
        model = CohereAsrForConditionalGeneration.from_pretrained(
            str(folder), local_files_only=True, dtype=torch.bfloat16, device_map='cuda').eval()
        with ThreadPoolExecutor(max_workers=4) as readers:
            if args.action == 'benchmark':
                cases = {'short': sorted(rows, key=lambda r: float(r['duration']))[100:116],
                         'longest': sorted(rows, key=lambda r: float(r['duration']), reverse=True)[:8]}
                result = {}
                for name, subset in cases.items():
                    torch.cuda.reset_peak_memory_stats()
                    single = []
                    for row in subset:
                        single.extend(transcribe(model, processor, [row], readers, 1))
                    baseline_seconds = sum(r['elapsed_seconds'] for r in single)
                    torch.cuda.reset_peak_memory_stats()
                    together = transcribe(model, processor, subset, readers, args.chunk_batch_size)
                    batch_seconds = sum(r['elapsed_seconds'] for r in together)
                    result[name] = {'records': len(subset), 'single_seconds': baseline_seconds,
                                    'batch_seconds': batch_seconds, 'speedup': baseline_seconds / batch_seconds,
                                    'peak_gpu_gb': max(r['peak_gpu_gb'] for r in together),
                                    'oom_fallbacks': together[0]['oom_fallbacks'],
                                    'identical_transcripts': sum(a['raw_hypos'] == b['raw_hypos'] for a, b in zip(single, together)),
                                    'single': single, 'batch': together}
                    base.write_json(args.output / 'batch_benchmark.json', result)
                    print(json.dumps({name: {k: v for k, v in result[name].items() if k not in ('single', 'batch')}}), flush=True)
                return
            torch.cuda.reset_peak_memory_stats()
            start, session_count = time.monotonic(), 0
            with (args.output / 'predictions.jsonl').open('a', encoding='utf-8') as stream:
                for group in batches([r for r in rows if r['id'] not in done]):
                    records = transcribe(model, processor, group, readers, args.chunk_batch_size)
                    for record in records:
                        stream.write(json.dumps(record) + '\n')
                        done[record['id']] = record
                    stream.flush()
                    os.fsync(stream.fileno())
                    session_count += len(records)
                    elapsed = time.monotonic() - start
                    progress = {'completed': len(done), 'total': len(rows), 'session_seconds': round(elapsed, 1),
                                'eta_minutes': round((len(rows) - len(done)) * elapsed / session_count / 60, 1),
                                'last_batch_records': len(group), 'last_batch_seconds': records[0]['batch_seconds'],
                                'peak_gpu_gb': records[0]['peak_gpu_gb']}
                    base.write_json(args.output / 'progress.json', progress)
                    if session_count <= 32 or len(done) % 256 < len(group) or len(done) == len(rows):
                        print(json.dumps(progress), flush=True)
        del model
        torch.cuda.empty_cache()
        base.score(args.output, rows)


if __name__ == '__main__':
    main()
