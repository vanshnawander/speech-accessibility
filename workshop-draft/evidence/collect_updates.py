"""Freeze the manuscript evidence from saved predictions and run logs, without model inference.

Run from the repository root with the fi-bench Python:

    python -B workshop-draft/evidence/collect_updates_20261023.py

Every prediction file is rescored with the current quick scorer; run logs (events.jsonl) supply
the in-run Dev-1000 curves. Results that are still being computed (the final Cohere full-Dev
evaluation and its error analysis) are included when their files exist and skipped otherwise,
so the manuscript can be built before they land. No SAPC artifact is written.
"""
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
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
COHERE_RUNS = ('cohere_sft_v1', 'cohere_sft_v2', 'cohere_rl_v2', 'cohere_rl_v3', 'cohere_rl_v4')
FINAL = 'cohere_sft_v1_s1200'  # the selected Cohere checkpoint: SFT v1, update 1,200
COHERE_PARAMETERS = 2065647872
TINY_PARAMETERS = 27092736


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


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
    cohere_runs = {}
    for run in COHERE_RUNS:
        folder = f'SAPC/runs/from_modal/{run}'
        events = events_of(folder)
        state = read(folder + '/latest.json')
        budget = read(folder + '/budget.json') if exists(folder + '/budget.json') else {}
        updates = [e['step'] for e in events if e['event'] == 'update']
        cohere_runs[run] = {'config': read(folder + '/config.json'), 'state': state['state'],
                            'final_step': max(updates + [state['step']]),
                            'gpu_hours': budget.get('gpu_hours_used'),
                            'evaluations': [{k: e[k] for k in ('step', 'wer', 'cer')} for e in events if e['event'] == 'dev_eval']}
    cohere_rl_v2_rescored = [{'tag': tag, **score(f'SAPC/runs/from_modal/cohere_rl_v2/evaluations/{tag}/predictions.csv')}
                             for tag in ('step_0000000', 'step_0000100')]

    # The autoregressive student ladder: best Dev-1000 checkpoint per rung, rescored from its predictions.
    ladder = []
    for run, cut_name, teacher in LADDER:
        folder = f'SAPC/runs/from_modal/{run}'
        best = read(folder + '/best/best.json')
        metrics = score(folder + '/evaluations/' + best['tag'] + '/predictions.csv')
        assert abs(best['wer'] - metrics['wer']) < 1e-12
        state = read(folder + '/latest.json')
        cut = read(f'SAPC/runs/students/{cut_name}/cut_report.json')
        ladder.append({'run': run, 'parameters': cut['parameters'], 'design': read(folder + '/best/design.json'),
                       'best': best, 'final_state': state['state'], 'final_step': state['step'], 'teacher': teacher,
                       'config': read(folder + '/config.json'), **metrics})

    # Tiny ONNX CPU pilot and export parity.
    cpu = [{'beams': beam, **read(f'SAPC/runs/submissions/tiny_rl_step4446/eval_dev300_late10_beam{beam}/results.json')}
           for beam in (1, 2, 4)]
    parity = read('SAPC/runs/submissions/tiny_rl_step4446/build_report.json')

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
        data = read(path)
        analyses[name] = {key: data[key] for key in ('recordings', 'groups', 'by_duration', 'by_etiology')}
        analyses[name]['speakers'] = {k: v for k, v in data['speakers'].items() if k != 'worst'}
        for key in ('runaway_transcripts', 'truncated_transcripts'):
            analyses[name][key] = {k: v for k, v in data[key].items() if k != 'examples'}

    chunking = [{'window_seconds': window, **score(path)} for window, path in [
        (35, 'SAPC/runs/from_modal/cohere_step1000/evaluations/dev1000/predictions.csv'),
        (25, 'SAPC/runs/from_modal/evals/clip25/predictions.csv'),
        (20, 'SAPC/runs/from_modal/evals/clip20/predictions.csv')]]

    tiny_runs = {}
    for run in ('sft_continue_v1', 'rl_tiny_v1', 'rl_tiny_v2_sum'):
        folder = f'SAPC/runs/{run}'
        tiny_runs[run] = {'state': read(folder + '/latest.json'), 'config': read(folder + '/config.json'),
                          'evaluations': [{k: e[k] for k in ('step', 'wer', 'cer', 'tag') if k in e}
                                          for e in events_of(folder) if e.get('event') == 'dev_eval']}

    for path in ['SAPC/moonshine/train.py', 'SAPC/moonshine/rl.py', 'SAPC/moonshine/text.py', 'SAPC/moonshine/evaluate.py',
                 'SAPC/moonshine/families.py', 'SAPC/moonshine/analyze.py', 'SAPC/moonshine/student.py',
                 'SAPC/moonshine/tokenizer_switch.py', 'SAPC/moonshine/designs.py', 'SAPC/moonshine/losses.py']:
        register(path)
    ledger = {'snapshot_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'October 23 revision; frozen local artifacts',
              'metric': 'quick scorer with independently selected word/character references and averaged ties; not SCTK',
              'analysis_metric': 'uncapped-reference-selection diagnostic; CER uses word-selected reference; not identical to quick scorer',
              'final_checkpoint': {'name': FINAL, 'run': 'cohere_sft_v1', 'step': 1200,
                                   'hf_repo': 'vanshnawander/sapc2-cohere-transcribe-sft-v1',
                                   'full_dev_evaluated': exists(final_full)},
              'sources': sources, 'full_dev': full, 'cohere_final_dev1000': final_dev1000, 'cohere_runs': cohere_runs,
              'cohere_rl_v2': cohere_rl_v2_rescored, 'ladder': ladder, 'cpu_dev300': cpu,
              'onnx_parity': {'recordings': parity['parity_recordings'], 'mismatches': len(parity['mismatches'])},
              'analyses': analyses, 'cohere_chunking': chunking, 'tiny_runs': tiny_runs,
              'published_models': ['sapc2-cohere-transcribe-sft', 'sapc2-cohere-transcribe-sft-v1', 'sapc2-moonshine-tiny-rl',
                                   'sapc2-moonshine-m24', 'sapc2-moonshine-m15s', 'sapc2-moonshine-m10s', 'sapc2-moonshine-m7g',
                                   'sapc2-moonshine-m5g', 'sapc2-moonshine-m3g', 'sapc2-moonshine-m2s']}
    output = PAPER / 'evidence/updates_20261023.json'
    output.write_text(json.dumps(ledger, indent=2, allow_nan=False) + '\n')
    print('FROZEN', len(sources), 'source hashes ->', output, flush=True)


if __name__ == '__main__':
    main()
