"""Freeze the manuscript evidence from saved predictions and run logs, without model inference.

Run from the repository root with the fi-bench Python:

    python -B workshop-draft/evidence/collect_updates.py

Every prediction file is rescored with the current quick scorer; run logs (events.jsonl) supply
the in-run Dev-1000 curves; the challenge's latency outputs supply the streaming timings. Results
whose files are absent are skipped with a message, so the manuscript can be built before they land.
No SAPC artifact is written. The ledger goes to workshop-draft/evidence/updates.json.
"""
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
sys.path.insert(0, str(ROOT / 'SAPC'))
from moonshine.evaluate import quick_score

LADDER = [  # run, cut report folder, teacher used for token-level distillation
    ('m24', 'm24_cut_from_tiny', 'Tiny'), ('m15s2', 'm15s2_cut_from_m24', None),
    ('m10s', 'm10s_cut_from_m15s2', 'm15s2'), ('m7g', 'm7g_cut_from_m10s', 'm15s2'),
    ('m5g', 'm5g_cut_from_m7g', 'm15s2'), ('m3g', 'm3g_cut_from_m5g', 'm15s2'),
    ('m2s', 'm2s_cut_from_m3g', 'm15s2')]
# Full-Dev evaluations of the compact autoregressive models: evaluation name -> (label, run folder, parameter rung).
FULL_DEV_STUDENTS = {
    'tiny_rl_v2_s400': ('Tiny SFT+RL v2 / 400', 'SAPC/runs/rl_tiny_v2_sum', 'tiny'),
    'm24': ('m24, 1 epoch', 'SAPC/runs/from_modal/m24', 'm24'),
    'm24_rl2': ('m24, 2 epochs + RL', 'SAPC/runs/from_modal/m24_rl2', 'm24'),
    'm15s2': ('m15s2, 2 epochs', 'SAPC/runs/from_modal/m15s2', 'm15s2'),
    'm15s2_rl2': ('m15s2, 3 epochs + RL', 'SAPC/runs/from_modal/m15s2_rl2', 'm15s2'),
    'm10s': ('m10s, 2 epochs', 'SAPC/runs/from_modal/m10s', 'm10s'),
    'm7g': ('m7g, 1 epoch', 'SAPC/runs/from_modal/m7g', 'm7g'),
    'm7g_e2': ('m7g, 2 epochs', 'SAPC/runs/ladder_local/m7g_e2', 'm7g'),
    'm5g': ('m5g, 1 epoch', 'SAPC/runs/from_modal/m5g', 'm5g'),
    'm5g_e2': ('m5g, 2 epochs', 'SAPC/runs/ladder_local/m5g_e2', 'm5g'),
    'm3g': ('m3g, 1 epoch', 'SAPC/runs/from_modal/m3g', 'm3g'),
    'm2s': ('m2s, 1 epoch', 'SAPC/runs/from_modal/m2s', 'm2s'),
}
# Training runs that continued a rung after its first evaluation (second/third epochs and RL).
LATER_RUNS = {
    'm24_e2': 'SAPC/runs/from_modal/m24_e2', 'm24_rl2': 'SAPC/runs/from_modal/m24_rl2',
    'm15s2_e3': 'SAPC/runs/from_modal/m15s2_e3', 'm15s2_rl2': 'SAPC/runs/from_modal/m15s2_rl2',
    'm7g_e2': 'SAPC/runs/ladder_local/m7g_e2', 'm5g_e2': 'SAPC/runs/ladder_local/m5g_e2',
    'm3g_e2': 'SAPC/runs/ladder_local/m3g_e2', 'tiny_rl_v2c2': 'SAPC/runs/from_modal/tiny_rl_v2c2',
}
# CPU packages measured with the challenge's local decoder: name -> (label, submission folder, parameter rung).
PACKAGES = {
    'tiny_rl_step4446': ('Tiny SFT+RL', 'SAPC/runs/submissions/tiny_rl_step4446', 'tiny'),
    'm24_rl2': ('m24, 2 epochs + RL', 'SAPC/runs/submissions/m24_rl2_track2', 'm24'),
    'm15s2_rl2': ('m15s2, 3 epochs + RL', 'SAPC/runs/submissions/m15s2_rl2_track2', 'm15s2'),
}
COHERE_RUNS = ('cohere_sft_v1', 'cohere_sft_v2', 'cohere_rl_v2', 'cohere_rl_v3', 'cohere_rl_v4')
FINAL = 'cohere_sft_v1_s1200'  # the selected Cohere checkpoint: SFT v1, update 1,200
COHERE_PARAMETERS = 2065647872
TINY_PARAMETERS = 27092736


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def first_word(text):
    """First word of a transcript after lower-casing and dropping punctuation (the stability criterion)."""
    words = re.sub(r"[^a-z0-9' ]", ' ', text.lower()).split()
    return words[0] if words else ''


def streaming_timings(record):
    """Per-recording latencies from one entry of the challenge local decoder's partial-results file.

    Times are relative to the start of audio transmission because the 100-recording subset carries no
    speech-onset offsets. 'stable' is the earliest partial after which the first word of the final
    transcript no longer changes (the final transcript itself if no earlier partial has that word)."""
    timing, events = record['timing'], record['events']
    start = timing['audio_send_start_time']
    partials = [e for e in events if e['event'] == 'partial_callback']
    final = next(e for e in events if e['event'] == 'final_visible')
    target = first_word(final['text'])
    stable_time = final['time']
    for event in reversed(partials):
        if first_word(event['text']) == target and target:
            stable_time = event['time']
        else:
            break
    first_nonempty = next((e for e in partials if e['text'].strip()), None)
    return {'ttft': (timing['first_partial_time'] - start) if timing.get('first_partial_time') else None,
            'stable_ttft': stable_time - start if target else None,
            'ttlt': timing['final_visible_time'] - timing['audio_end_oracle_time'],
            'first_word_revised': bool(first_nonempty and target and first_word(first_nonempty['text']) != target),
            'partials': len(partials)}


def summary(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {'count': 0}
    pick = lambda q: values[min(len(values) - 1, int(round(q * (len(values) - 1))))]
    return {'count': len(values), 'median': statistics.median(values), 'p90': pick(0.9), 'p95': pick(0.95), 'max': values[-1]}


def main():
    sources = {}

    def register(path):
        path = ROOT / path
        key = str(path.relative_to(ROOT))
        if key not in sources:
            sources[key] = {'sha256': digest(path), 'bytes': path.stat().st_size}
        return path

    def read(path):
        return json.loads(register(path).read_text())

    def exists(path):
        return (ROOT / path).exists()

    # Data distribution of the full released Train and Dev sets, from the challenge's own manifest CSV
    # for Train (copied from the training volume; the local training manifest is a subset) and the Dev
    # manifest, by duration bucket (the error analysis's buckets) and by etiology.
    from moonshine.analyze import duration_bucket, DURATION_EDGES

    def distribution(path):
        if path.endswith('.csv'):
            with register(path).open(newline='', encoding='utf-8') as stream:
                rows = [{**r, 'duration': float(r['duration'])} for r in csv.DictReader(stream)]
        else:
            rows = [json.loads(line) for line in register(path).open()]
        def summarize(group):
            return {'recordings': len(group), 'hours': sum(r['duration'] for r in group) / 3600,
                    'speakers': len({r['speaker'] for r in group})}
        by_duration = {label: summarize([r for r in rows if duration_bucket(r['duration']) == label])
                       for _, _, label in DURATION_EDGES}
        by_etiology = {e: summarize([r for r in rows if r['etiology'] == e]) for e in sorted({r['etiology'] for r in rows})}
        return {'total': summarize(rows), 'by_duration': by_duration, 'by_etiology': by_etiology}

    data_distribution = {'train': distribution('SAPC/manifests/full/Train.csv'),
                         'dev': distribution('SAPC/manifests/dev.jsonl')}
    unseen_ids = {json.loads(line)['id'] for line in register('SAPC/manifests/dev_unseen.jsonl').open()}
    data_distribution['dev_unseen_prompt_recordings'] = len(unseen_ids)

    manifest = register('SAPC/manifests/dev.jsonl')
    rows = [json.loads(line) for line in manifest.open()]
    by_id = {row['id']: row for row in rows}
    assert len(by_id) == len(rows) == 47929
    subset = {row['id'] for row in sorted(rows, key=lambda r: hashlib.sha256(r['id'].encode()).digest())[:1000]}

    def score(path, full=False):
        path = register(path)
        with path.open(newline='') as stream:
            records = list(csv.DictReader(stream))
        ids = [record['id'] for record in records]
        assert len(ids) == len(set(ids)), f'Duplicate predictions: {path}'
        assert set(ids) == (set(by_id) if full else subset), f'Unexpected evaluation population: {path}'
        result = quick_score([by_id[uid] for uid in ids], [record['raw_hypos'] for record in records])
        result['ordered_ids_sha256'] = hashlib.sha256('\n'.join(ids).encode()).hexdigest()
        result['id_set_sha256'] = hashlib.sha256('\n'.join(sorted(ids)).encode()).hexdigest()
        result['source'] = str(path.relative_to(ROOT))
        print(result['source'], result['recordings'], round(result['wer'], 6), round(result['cer'], 6), flush=True)
        return result

    def events_of(folder):
        return [json.loads(line) for line in register(folder + '/events.jsonl').open() if line.strip()]

    def run_record(folder):
        """Configuration, state, in-run Dev-1000 curve and best checkpoint of a training run."""
        events = events_of(folder)
        state = read(folder + '/latest.json')
        best = read(folder + '/best/best.json') if exists(folder + '/best/best.json') else None
        budget = read(folder + '/budget.json') if exists(folder + '/budget.json') else {}
        updates = [e['step'] for e in events if e['event'] == 'update']
        return {'config': read(folder + '/config.json'), 'state': state['state'],
                'final_step': max(updates + [state['step']]), 'gpu_hours': budget.get('gpu_hours_used'),
                'best': {k: best[k] for k in ('step', 'wer', 'cer')} if best else None,
                'evaluations': [{k: e[k] for k in ('step', 'wer', 'cer')} for e in events if e['event'] == 'dev_eval']}

    def analysis_aggregates(path):
        data = read(path)
        out = {key: data[key] for key in ('recordings', 'groups', 'by_duration', 'by_etiology')}
        out['speakers'] = {k: v for k, v in data['speakers'].items() if k != 'worst'}
        for key in ('runaway_transcripts', 'truncated_transcripts'):
            out[key] = {k: v for k, v in data[key].items() if k != 'examples'}
        return out

    # Full Dev (47,929 recordings): the Tiny RL endpoint at three beam widths, the Cohere step-1,000
    # starting checkpoint, and the selected Cohere checkpoint when its evaluation has finished.
    full = []
    for beam in (1, 2, 4):
        folder = f'SAPC/runs/evaluations/tiny_rl_step4446_full_beam{beam}'
        archived = read(folder + '/results.json')
        rescored = score(folder + '/predictions.csv', True)
        assert abs(archived['wer'] - rescored['wer']) < 1e-12 and abs(archived['cer'] - rescored['cer']) < 1e-12
        full.append({'model': 'Tiny SFT+RL', 'parameters': TINY_PARAMETERS, 'checkpoint_step': 4446, 'beams': beam,
                     'window_seconds': 200, **rescored, 'generation_capped': archived['capped_outputs'],
                     'decode_seconds': archived['seconds']})
    full.append({'model': 'Cohere SOAP SFT', 'parameters': COHERE_PARAMETERS, 'checkpoint_step': 1000, 'beams': 4,
                 'window_seconds': 35, **score('SAPC/runs/from_modal/evals/cohere_step1000_fulldev_beam4/predictions.csv', True)})
    final_full = f'SAPC/runs/from_modal/evals/{FINAL}_fulldev_beam4/predictions.csv'
    if exists(final_full):
        full.append({'model': 'Cohere SOAP SFT v1', 'parameters': COHERE_PARAMETERS, 'checkpoint_step': 1200, 'beams': 4,
                     'window_seconds': 35, **score(final_full, True)})

    # The selected Cohere checkpoint on Dev-1000 at three beam widths (stand-alone evaluations).
    final_dev1000 = []
    for beam in (1, 4, 8):
        folder = f'SAPC/runs/from_modal/evals/{FINAL}_dev1000_beam{beam}'
        final_dev1000.append({'beams': beam, 'decode_seconds': read(folder + '/results.json')['seconds'],
                              **score(folder + '/predictions.csv')})

    # Cohere continuation runs: configuration, in-run Dev-1000 curve, final state and GPU hours.
    cohere_runs = {run: run_record(f'SAPC/runs/from_modal/{run}') for run in COHERE_RUNS}
    cohere_rl_v2_rescored = [{'tag': tag, **score(f'SAPC/runs/from_modal/cohere_rl_v2/evaluations/{tag}/predictions.csv')}
                             for tag in ('step_0000000', 'step_0000100')]

    # The autoregressive student ladder: best Dev-1000 checkpoint per rung, rescored from its predictions.
    ladder = []
    parameters = {'tiny': TINY_PARAMETERS}
    for run, cut_name, teacher in LADDER:
        folder = f'SAPC/runs/from_modal/{run}'
        best = read(folder + '/best/best.json')
        metrics = score(folder + '/evaluations/' + best['tag'] + '/predictions.csv')
        assert abs(best['wer'] - metrics['wer']) < 1e-12
        state = read(folder + '/latest.json')
        cut = read(f'SAPC/runs/students/{cut_name}/cut_report.json')
        parameters[run] = cut['parameters']
        ladder.append({'run': run, 'parameters': cut['parameters'], 'design': read(folder + '/best/design.json'),
                       'best': best, 'final_state': state['state'], 'final_step': state['step'], 'teacher': teacher,
                       'config': read(folder + '/config.json'), **metrics})

    # Full-Dev evaluations of every compact autoregressive model (greedy and beam 4 where run), with the
    # aggregate error analysis of each and the official SCTK score where the challenge scorer was run.
    students_full = []
    for name, (label, run_folder, rung) in FULL_DEV_STUDENTS.items():
        for beam in (1, 4):
            folder = f'SAPC/runs/evaluations/{name}_full_beam{beam}'
            if not exists(folder + '/results.json'):
                print('absent (skipped):', folder)
                continue
            archived = read(folder + '/results.json')
            rescored = score(folder + '/predictions.csv', True)
            assert abs(archived['wer'] - rescored['wer']) < 1e-12 and abs(archived['cer'] - rescored['cer']) < 1e-12
            entry = {'name': name, 'label': label, 'rung': rung, 'parameters': parameters[rung], 'beams': beam,
                     'window_seconds': archived['window_seconds'], **rescored,
                     'generation_capped': archived['capped_outputs'], 'decode_seconds': archived['seconds'],
                     'official': read(folder + '/official/wer_cer.json') if exists(folder + '/official/wer_cer.json') else None}
            analysis = f'SAPC/runs/analysis/ladder_full_dev/{name}_full_beam{beam}/analysis.json'
            entry['analysis'] = analysis_aggregates(analysis) if exists(analysis) else None
            students_full.append(entry)
    official_tiny = {}
    for beam in (1, 4):
        path = f'SAPC/runs/evaluations/tiny_rl_step4446_full_beam{beam}/official/wer_cer.json'
        if exists(path):
            official_tiny[str(beam)] = read(path)

    later_runs = {name: run_record(folder) for name, folder in LATER_RUNS.items() if exists(folder + '/latest.json')}
    for name in LATER_RUNS:
        if name not in later_runs:
            print('absent (skipped):', LATER_RUNS[name])

    # Tiny ONNX CPU pilot and export parity.
    cpu = [{'beams': beam, **read(f'SAPC/runs/submissions/tiny_rl_step4446/eval_dev300_late10_beam{beam}/results.json')}
           for beam in (1, 2, 4)]
    parity = read('SAPC/runs/submissions/tiny_rl_step4446/build_report.json')

    # The three ONNX packages under the challenge's local streaming decoder: latency on the 100-recording
    # subset, CPU cost and accuracy on the 300-recording subset, and Torch/ONNX parity.
    subset_rows = list(csv.DictReader(register('SAPC/runs/evaluations/latency_subset_100.csv').open(newline='')))
    packages = {}
    for name, (label, folder, rung) in PACKAGES.items():
        report = read(folder + '/build_report.json')
        package = {'label': label, 'rung': rung, 'parameters': parameters[rung], 'latency': {}, 'cost': {},
                   'parity': {'recordings': report['parity_recordings'], 'mismatches': len(report['mismatches'])}}
        for beam in (1, 2, 4):
            timing = f'SAPC/runs/evaluations/latency_{name}/latency_beam{beam}.txt'
            partial = f'SAPC/runs/evaluations/latency_{name}/partial_beam{beam}.json'
            if exists(timing) and exists(partial):
                records = read(partial)
                per = [streaming_timings(r) for r in records.values()]
                reported = read(timing)['ttlt_sec']
                ttlt = summary([p['ttlt'] for p in per])
                assert abs(ttlt['median'] - reported['median']) < 1e-9, 'TTLT disagrees with compute_latency.py'
                package['latency'][str(beam)] = {
                    'recordings': len(records), 'ttft': summary([p['ttft'] for p in per]),
                    'stable_ttft': summary([p['stable_ttft'] for p in per]), 'ttlt': ttlt,
                    'first_word_revised': sum(p['first_word_revised'] for p in per),
                    'partials_per_recording': statistics.mean(p['partials'] for p in per)}
            cost = f'{folder}/eval_dev300_quiet_beam{beam}/results.json'
            if exists(cost):
                r = read(cost)
                package['cost'][str(beam)] = {k: r[k] for k in ('recordings', 'wer', 'cer', 'workers', 'wall_seconds',
                                                                'audio_hours', 'compute_seconds_per_audio_hour')}
        packages[name] = package
    latency_subset = {'recordings': len(subset_rows), 'audio_seconds': sum(float(r['duration']) for r in subset_rows)}

    # Error analyses: aggregate statistics only (no transcripts, no speaker examples).
    analyses = {}
    analysis_paths = {
        'cohere_start_full': 'full_dev_comparison/cohere_step1000_fulldev_beam4',
        'cohere_final_full': f'full_dev_final/{FINAL}_beam4',
        'tiny_full': 'tiny_full_dev/tiny_rl_full_beam4',
        'tiny_full_greedy': 'tiny_full_dev/tiny_rl_full_greedy',
        'cohere_dev1000': 'dev1000_comparison/cohere_2B',
        'tiny_dev1000': 'dev1000_comparison/tiny_rl_27M',
        'chunk35': 'cohere_chunking/whole_35s', 'chunk25': 'cohere_chunking/chunk_25s', 'chunk20': 'cohere_chunking/chunk_20s',
        'cohere_rl2_start': 'cohere_rl_v2/rl_v2_step0', 'cohere_rl2_step100': 'cohere_rl_v2/rl_v2_step100',
    }
    for name, folder in analysis_paths.items():
        path = f'SAPC/runs/analysis/{folder}/analysis.json'
        if not exists(path):
            print('absent (skipped):', path)
            continue
        analyses[name] = analysis_aggregates(path)

    chunking = [{'window_seconds': window, **score(path)} for window, path in [
        (35, 'SAPC/runs/from_modal/cohere_step1000/evaluations/dev1000/predictions.csv'),
        (25, 'SAPC/runs/from_modal/evals/clip25/predictions.csv'),
        (20, 'SAPC/runs/from_modal/evals/clip20/predictions.csv')]]

    tiny_runs = {run: run_record(f'SAPC/runs/{run}') for run in ('sft_continue_v1', 'rl_tiny_v1', 'rl_tiny_v2_sum')}

    for path in ['SAPC/moonshine/train.py', 'SAPC/moonshine/rl.py', 'SAPC/moonshine/text.py', 'SAPC/moonshine/evaluate.py',
                 'SAPC/moonshine/families.py', 'SAPC/moonshine/analyze.py', 'SAPC/moonshine/student.py',
                 'SAPC/moonshine/tokenizer_switch.py', 'SAPC/moonshine/designs.py', 'SAPC/moonshine/losses.py',
                 'SAPC/submission/build_tiny_track2.py', 'SAPC/submission/tiny_track2/model.py']:
        register(path)
    ledger = {'snapshot_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'October 28 revision; frozen local artifacts',
              'metric': 'quick scorer with independently selected word/character references and averaged ties; not SCTK',
              'analysis_metric': 'uncapped-reference-selection diagnostic; CER uses word-selected reference; not identical to quick scorer',
              'final_checkpoint': {'name': FINAL, 'run': 'cohere_sft_v1', 'step': 1200,
                                   'hf_repo': 'vanshnawander/sapc2-cohere-transcribe-sft-v1',
                                   'full_dev_evaluated': exists(final_full)},
              'sources': sources, 'full_dev': full, 'cohere_final_dev1000': final_dev1000, 'cohere_runs': cohere_runs,
              'cohere_rl_v2': cohere_rl_v2_rescored, 'ladder': ladder, 'students_full_dev': students_full,
              'official_tiny_full_dev': official_tiny, 'later_runs': later_runs, 'cpu_dev300': cpu,
              'onnx_parity': {'recordings': parity['parity_recordings'], 'mismatches': len(parity['mismatches'])},
              'packages': packages, 'latency_subset': latency_subset, 'data_distribution': data_distribution,
              'analyses': analyses, 'cohere_chunking': chunking, 'tiny_runs': tiny_runs,
              'published_models': ['sapc2-cohere-transcribe-sft', 'sapc2-cohere-transcribe-sft-v1', 'sapc2-moonshine-tiny-rl',
                                   'sapc2-moonshine-m24', 'sapc2-moonshine-m15s', 'sapc2-moonshine-m10s', 'sapc2-moonshine-m7g',
                                   'sapc2-moonshine-m5g', 'sapc2-moonshine-m3g', 'sapc2-moonshine-m2s']}
    output = PAPER / 'evidence/updates.json'
    output.write_text(json.dumps(ledger, indent=2, allow_nan=False) + '\n')
    print('FROZEN', len(sources), 'source hashes ->', output, flush=True)


if __name__ == '__main__':
    main()
