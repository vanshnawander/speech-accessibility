"""Official sample accuracy and paced latency for the trained CPU CTC package."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path('/runs/experiments/compact_ctc_20261016_v1/pretrained_medium')


def evaluate(commit=lambda: None):
    from nemo.collections.asr.models import EncDecCTCModelBPE
    import glm_asr_nano_dev_worker as official
    from compact_ctc_worker import sha, write_json
    from pretrained_ctc_stream import StreamingCTC
    from track2_decode import read_wave, run_streaming_decode
    def read_audio(row):
        return torch.from_numpy(read_wave(row['audio_filepath']))
    from compute_latency import compute_latency_from_partial_json
    if torch.cuda.is_available():
        raise RuntimeError('Evaluation must run on CPU')
    out = ROOT / 'evaluation'
    out.mkdir(exist_ok=True)
    checkpoint = ROOT / 'training/selected.nemo'
    export = json.loads((ROOT / 'training/export.json').read_text())
    if sha(checkpoint) != export['selected_sha256']:
        raise ValueError('Exported checkpoint hash mismatch')
    best = json.loads((ROOT / 'training/best.json').read_text())
    contexts = best['quick_dev']
    # Prefer zero added attention lookahead when accuracy is within one point.
    context = 0 if contexts['0']['wer'] <= contexts['1']['wer'] + .01 else 1
    model = EncDecCTCModelBPE.restore_from(str(checkpoint), map_location=torch.device('cpu')).eval()
    runtime = StreamingCTC(model, context)
    selection_ids = {r['id'] for r in official.manifest_rows(500)}
    rows = [r for r in official.manifest_rows(1500) if r['id'] not in selection_ids]
    if len(rows) != 1000:
        raise ValueError('Expected disjoint Dev1000 measurement sample')
    samples = [read_audio(row).numpy()[:160000] for row in rows[:5]]
    timings = []
    for threads in (1, 2, 4):
        torch.set_num_threads(threads)
        chunks, ends = [], []
        audio_seconds = sum(len(w) / 16000 for w in samples)
        for repeat in range(2):
            for wave in samples:
                runtime.reset()
                for pos in range(0, len(wave), 1600):
                    start = time.perf_counter()
                    runtime.accept_chunk(wave[pos:pos+1600])
                    if repeat:
                        chunks.append((time.perf_counter() - start) * 1000)
                start = time.perf_counter()
                runtime.input_finished()
                if repeat:
                    ends.append((time.perf_counter() - start) * 1000)
        timings.append({'threads': threads, 'chunk_ms': dict(zip(('50', '95', '99'), np.percentile(chunks, [50, 95, 99]).tolist())),
                        'deadline_misses': sum(t > 100 for t in chunks), 'chunks': len(chunks),
                        'rtf': (sum(chunks) + sum(ends)) / 1000 / audio_seconds})
    timing = min(timings, key=lambda r: r['chunk_ms']['95'])
    torch.set_num_threads(timing['threads'])
    write_json(out / 'cpu_benchmark.json', timings)
    package = out / 'submission'
    package.mkdir(exist_ok=True)
    shutil.copy2(checkpoint, package / 'model.nemo')
    shutil.copy2('/app/pretrained_ctc_stream.py', package / 'pretrained_ctc_stream.py')
    shutil.copy2('/app/pretrained_submission_model.py', package / 'model.py')
    shutil.copy2('/app/pretrained_setup.sh', package / 'setup.sh')
    shutil.copy2('/app/pretrained_README.md', package / 'README.md')
    write_json(package / 'runtime.json', {'threads': timing['threads'], 'right_context': context,
               'weights_sha256': sha(checkpoint), 'quantized': False})
    # Decode through the exact package API, including its device/thread settings.
    import importlib.util
    spec = importlib.util.spec_from_file_location('trained_ctc_submission', package / 'model.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    del model, runtime
    runtime = module.Model()
    if torch.get_num_threads() != timing['threads']:
        raise ValueError('Packaged CPU thread setting differs from benchmark')
    predictions, chunks, final_times = [], [], []
    begin = time.monotonic()
    for index, row in enumerate(rows):
        wave = read_audio(row).numpy()
        runtime.reset()
        for pos in range(0, len(wave), 1600):
            start = time.perf_counter()
            runtime.accept_chunk(wave[pos:pos+1600])
            chunks.append((time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        predictions.append(runtime.input_finished())
        final_times.append(time.perf_counter() - start)
        if (index + 1) % 100 == 0:
            print(json.dumps({'cpu_evaluated': index + 1, 'seconds': time.monotonic() - begin}), flush=True)
    with (out / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(['id', 'raw_hypos'])
        writer.writerows((r['id'], p) for r, p in zip(rows, predictions))
    with (out / 'manifest.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    split = 'Dev-ctc-independent-1000'
    for number, column in ((1, 'norm_text_with_disfluency'), (2, 'norm_text_without_disfluency')):
        (out / f'ref{number}.{split}.norm.trn').write_text(''.join(
            f"{r[column]} (utt{i:06d})\n" for i, r in enumerate(rows, 1)))
    environment = dict(os.environ, PATH='/opt/SCTK/bin:' + os.environ.get('PATH', ''))
    subprocess.run([sys.executable, '/app/SAPC-template/utils/evaluate.py', '--split', split,
                    '--hyp-csv', str(out / 'predictions.csv'), '--manifest-csv', str(out / 'manifest.csv'),
                    '--ref-dir', str(out), '--eval-dir', str(out / 'sclite'),
                    '--out-json', str(out / 'metrics.json')], env=environment, check=True)
    report = {'accuracy': json.loads((out / 'metrics.json').read_text()),
              'selection': 'Dev500 selected checkpoint/context; this Dev1000 has no overlapping recording IDs',
              'weights_sha256': sha(checkpoint), 'context': [70, context], 'cpu_threads': timing['threads'],
              'cpu': {'chunk_ms': dict(zip(('50', '95', '99'), np.percentile(chunks, [50, 95, 99]).tolist())),
                      'deadline_misses': sum(t > 100 for t in chunks), 'chunks': len(chunks),
                      'rtf': (sum(chunks) / 1000 + sum(final_times)) / sum(float(r['duration']) for r in rows)},
              'empty_predictions': sum(not p for p in predictions),
              'scope': 'CPU streaming, 100ms audio arrivals, sample accuracy; not full Dev'}
    write_json(out / 'report.json', report); commit()
    streaming = Path('/source/SAPC2-train-dev/manifest/Dev_streaming.csv')
    with streaming.open() as stream:
        entries = [(r['id'], str(Path('/prepared') / r['audio_filepath'])) for r in csv.DictReader(stream)]
    if len(entries) != 123:
        raise ValueError('Streaming manifest changed')
    partials = run_streaming_decode(runtime, entries, 1600, .1)
    write_json(out / 'partials.json', partials)
    report['latency_dev123'] = compute_latency_from_partial_json(str(out / 'partials.json'), str(streaming))
    archive = shutil.make_archive(str(out / 'submission_track2'), 'zip', package)
    report.update({'submission_zip': archive, 'submission_sha256': sha(archive)})
    write_json(out / 'report.json', report); commit()
    return report
