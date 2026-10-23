"""Transcribe Dev with a Moonshine checkpoint and score it.

    python -m moonshine.evaluate --checkpoint checkpoints/moonshine_tiny_step_0008541 --limit 1000

--limit 1000 selects the same Dev subset as every historical "Dev-1000" number; --limit 0 is full Dev.
Results go to runs/evaluations/<checkpoint>_<subset>_beam<N>/:
  predictions.csv  id, raw_hypos   (input for SAPC-template/evaluate.sh to get official SCTK numbers)
  segments.jsonl   per recording: text and whether generation hit the token cap
  results.json     quick WER/CER (see text.best_reference_errors)
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from .data import (MIN_SAMPLES, SAMPLE_RATE, SAPC_DIR, decoding_windows, load_dev_rows,
                   load_processor, read_audio, resolve, write_json)
from .text import best_reference_errors, normalize_hypothesis


def autocast_context():
    """BF16 autocast on GPU; full FP32 on CPU."""
    if torch.cuda.is_available():
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return torch.autocast('cpu', enabled=False)


def group_into_batches(windows, max_items, max_padded_seconds):
    """Batch windows sorted by duration, bounding count and padded audio length."""
    batches, current = [], []
    for window in windows:
        padded_if_added = (len(current) + 1) * window['duration']  # sorted, so this window is the longest
        if current and (len(current) >= max_items or padded_if_added > max_padded_seconds):
            batches.append(current)
            current = []
        current.append(window)
    if current:
        batches.append(current)
    return batches


# Generation budget per window. Fluent speech is at most ~4 tokens per second.
TOKENS_BASE = 32
TOKENS_PER_SECOND = 12


@torch.inference_mode()
def transcribe(model, processor, rows, beams=1, max_items=256, max_padded_seconds=2048,
               audio_readers=None, log_every=0, window_seconds=200):
    """Transcribe recordings. Returns (texts, capped) with one entry per row.

    Long recordings are cut into 20 s windows, decoded independently, and the window
    texts are joined in order. Each batch may generate at most
    TOKENS_BASE + TOKENS_PER_SECOND x (longest window in seconds) tokens: about 3x what real
    speech needs, so real transcripts are never cut, while a broken model (e.g. a freshly
    cut student) stops early instead of running to hundreds of tokens per window.
    `capped` is True if any window hit that limit (the text is kept regardless).
    """
    device = next(model.parameters()).device
    model.eval()
    eos = model.config.eos_token_id

    windows = []
    for row_index, row in enumerate(rows):
        for window in decoding_windows(row, int(window_seconds * SAMPLE_RATE)):
            windows.append({**window, 'row_index': row_index})
    windows.sort(key=lambda window: window['duration'])
    batches = group_into_batches(windows, max(1, max_items // beams), max_padded_seconds)

    window_texts = [[] for _ in rows]  # per row: (offset, text)
    capped = [False] * len(rows)
    own_readers = audio_readers is None
    audio_readers = audio_readers or ThreadPoolExecutor(32)
    started, done = time.monotonic(), 0
    try:
        for batch in batches:
            audio = [np.pad(a, (0, max(0, MIN_SAMPLES - len(a)))) for a in audio_readers.map(read_audio, batch)]
            inputs = processor(audio, sampling_rate=SAMPLE_RATE, padding=True,
                               return_attention_mask=True, return_tensors='pt').to(device)
            limit = int(TOKENS_BASE + TOKENS_PER_SECOND * max(window['duration'] for window in batch))
            with autocast_context():
                outputs = model.generate(**inputs, max_new_tokens=limit, do_sample=False, num_beams=beams,
                                         length_penalty=1.0, use_cache=True).cpu().tolist()
                for i, tokens in enumerate(outputs):
                    window = batch[i]
                    text = processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
                    window_texts[window['row_index']].append((window['offset_samples'], text))
                    capped[window['row_index']] |= eos not in tokens[1:]
            done += len(batch)
            if log_every and (done // log_every > (done - len(batch)) // log_every or done == len(windows)):
                print(json.dumps({'event': 'transcribe', 'windows_done': done, 'windows': len(windows),
                                  'seconds': round(time.monotonic() - started, 1)}), flush=True)
    finally:
        if own_readers:
            audio_readers.shutdown()

    texts = [' '.join(text for _, text in sorted(parts) if text).strip() for parts in window_texts]
    return texts, capped


def quick_score(rows, texts):
    if len(rows) != len(texts):
        raise ValueError(f'{len(rows)} recordings but {len(texts)} transcripts')
    word_errors = word_total = char_errors = char_total = 0.0
    for row, text in zip(rows, texts):
        hypothesis = normalize_hypothesis(text)
        errors, length = best_reference_errors(hypothesis, row['refs'])
        word_errors += errors
        word_total += length
        errors, length = best_reference_errors(hypothesis, row['refs'], characters=True)
        char_errors += errors
        char_total += length
    return {'recordings': len(rows),
            'wer': word_errors / max(1, word_total),
            'cer': char_errors / max(1, char_total),
            'empty_outputs': sum(not text.strip() for text in texts),
            'scoring': 'quick (competition normalization, best of two refs); not SCTK'}


def write_outputs(folder, rows, texts, capped):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'raw_hypos'])
        for row, text in zip(rows, texts):
            writer.writerow([row['id'], text])
    with (folder / 'segments.jsonl').open('w') as stream:
        for row, text, was_capped in zip(rows, texts, capped):
            stream.write(json.dumps({'id': row['id'], 'text': text, 'generation_capped': was_capped}) + '\n')


def evaluate_on_dev(model, processor, manifest, out_dir, limit=0, beams=1, max_items=256,
                    max_padded_seconds=2048, audio_readers=None, log_every=0, window_seconds=200, transcribe=None):
    """Transcribe a Dev subset, write the outputs, and return the quick scores.

    transcribe: the model family's transcription function (default: Moonshine's above).
    """
    rows = load_dev_rows(manifest, limit)
    started = time.monotonic()
    transcribe_function = transcribe or globals()['transcribe']
    texts, capped = transcribe_function(model, processor, rows, beams, max_items, max_padded_seconds,
                                        audio_readers, log_every, window_seconds)
    result = {**quick_score(rows, texts), 'beams': beams, 'limit': limit, 'window_seconds': window_seconds,
              'capped_outputs': sum(capped), 'seconds': time.monotonic() - started}
    write_outputs(out_dir, rows, texts, capped)
    write_json(Path(out_dir) / 'results.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path('manifests/dev.jsonl'))
    parser.add_argument('--limit', type=int, default=1000, help='0 = full Dev (47,929 recordings)')
    parser.add_argument('--beams', type=int, default=1)
    parser.add_argument('--max-items', type=int, default=256, help='windows per batch (divided by beams)')
    parser.add_argument('--max-padded-seconds', type=float, default=2048, help='padded audio seconds per batch')
    parser.add_argument('--window-seconds', type=float, default=200,
                        help='decode in windows of this length; the default 200 s keeps every recording whole, '
                             'matching training (20 s windows measured 1.4 WER points worse)')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--family', default='moonshine', choices=('moonshine', 'cohere'))
    args = parser.parse_args()

    from .families import by_name
    family = by_name(args.family)
    checkpoint = resolve(args.checkpoint)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = family.load(checkpoint).to(device)
    # Without this, generate() warns that max_new_tokens overrides the saved max_length.
    model.generation_config.max_length = None

    subset = 'full' if not args.limit else f'dev{args.limit}'
    out = resolve(args.out) if args.out else SAPC_DIR / 'runs/evaluations' / f'{checkpoint.name}_{subset}_beam{args.beams}'
    result = evaluate_on_dev(model, family.load_processor(checkpoint), resolve(args.manifest), out, args.limit,
                             args.beams, args.max_items, args.max_padded_seconds, log_every=1000,
                             window_seconds=args.window_seconds, transcribe=family.transcribe)
    print(json.dumps({**result, 'checkpoint': str(checkpoint), 'out': str(out)}, indent=2))


if __name__ == '__main__':
    main()
