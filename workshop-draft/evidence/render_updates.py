"""Render the generated tables, macros and figures from the frozen evidence ledger (evidence/updates.json)."""
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / '.mpl'))
PAPER = Path(__file__).resolve().parents[1]
DATA = json.loads((PAPER / 'evidence/updates.json').read_text())
TABLES = PAPER / 'tables/updates'
BLUE, RUST, GREY, GREEN = '#245c96', '#a74f27', '#6b6b6b', '#3b7a57'


def pct(value):
    return f'{100 * value:.2f}'


def ms(seconds):
    return f'{1000 * seconds:,.0f}'


def table(name, caption, label, columns, header, rows, size='small', colsep=None):
    text = ('% Generated from evidence/updates.json; do not hand-edit.\n'
            f'\\begin{{table}}[!htbp]\n\\centering\\{size}\n\\caption{{{caption}}}\n\\label{{{label}}}\n'
            + (f'\\setlength{{\\tabcolsep}}{{{colsep}}}\n' if colsep else '')
            + f'\\begin{{tabular}}{{{columns}}}\n\\toprule\n' + ' & '.join(header) + ' \\\\\n\\midrule\n')
    text += ''.join(' & '.join(map(str, row)) + ' \\\\\n' for row in rows)
    text += '\\bottomrule\n\\end{tabular}\n\\end{table}\n'
    (TABLES / (name + '.tex')).write_text(text)


COHERE_LABELS = {  # run -> (label, objective, training data)
    'cohere_sft_v1': ('SFT v1', 'CE', 'balanced'),
    'cohere_sft_v2': ('SFT v2', 'CE', 'balanced'),
    'cohere_rl_v2': ('RL v2', 'RLOO sum', 'hard set'),
    'cohere_rl_v3': ('RL v3', 'RLOO mean', 'balanced'),
    'cohere_rl_v4': ('RL v4', 'RLOO mean, signal-only', 'balanced'),
}
# Compact autoregressive models on full Dev: evaluation name -> (table label, training description).
STUDENT_ROWS = {  # evaluation name -> (model, training description for the score table, short tag for the error table)
    'tiny_rl_step4446': ('Tiny', 'SFT 5 ep., SOAP, RL ($K{=}2$)', 'SFT + RL'),
    'tiny_rl_v2_s400': ('Tiny', '+ RL v2 ($K{=}4$, summed), upd. 400', '+ RL v2'),
    'm24': ('m24', 'cut from Tiny; 1 ep. KD', 'stage 1'),
    'm24_rl2': ('m24', '+ 1 ep. KD (Tiny RL), RL', '+ KD, RL'),
    'm15s2': ('m15s2', 'cut from m24, small vocab.; 2 ep. CE', 'stage 1'),
    'm15s2_rl2': ('m15s2', '+ 1 ep. CE, RL', '+ CE, RL'),
    'm10s': ('m10s', 'cut from m15s2; 2 ep. KD', 'stage 1'),
    'm7g': ('m7g', 'cut from m10s; 1 ep. KD', 'stage 1'),
    'm7g_e2': ('m7g', '+ 1 ep. KD', '+ KD'),
    'm5g': ('m5g', 'cut from m7g; 1 ep. KD', 'stage 1'),
    'm5g_e2': ('m5g', '+ 1 ep. KD', '+ KD'),
    'm3g': ('m3g', 'cut from m5g; 1 ep. KD', 'stage 1'),
    'm2s': ('m2s', 'cut from m3g; 1 ep. KD', 'stage 1'),
}
# Continuation runs: name -> (label, start, objective).
LATER_LABELS = {
    'rl_tiny_v2_sum': ('Tiny RL v2', 'Tiny RL v1, upd. 4,446', 'RLOO $K{=}4$, sum'),
    'tiny_rl_v2c2': ('Tiny RL v2 (cont.)', 'Tiny RL v2, upd. 642', 'RLOO $K{=}4$, sum'),
    'm24_e2': ('m24 epoch 2', 'm24 epoch 1', 'KD from Tiny RL'),
    'm24_rl2': ('m24 RL', 'm24 epoch 2', 'RLOO $K{=}4$, sum'),
    'm15s2_e3': ('m15s2 epoch 3', 'm15s2 epoch 2', 'CE'),
    'm15s2_rl2': ('m15s2 RL', 'm15s2 epoch 3', 'RLOO $K{=}4$, sum'),
    'm7g_e2': ('m7g epoch 2', 'm7g epoch 1', 'KD from m15s2'),
    'm5g_e2': ('m5g epoch 2', 'm5g epoch 1', 'KD from m15s2'),
    'm3g_e2': ('m3g epoch 2', 'm3g epoch 1', 'KD from m15s2'),
}
# CPU packages scored and timed in the 20 October revision: official scorer on full Dev, and the
# official evaluator image (four CPU cores) with onset-adjusted TTFT (evidence/experiment_ledger.json).
EARLIER_PACKAGES = [
    ('Tiny, SFT epoch 5', '27.09', 'FP32', '20.10', '14.05', '614', '1,720', '171', 'A'),
    ('FastConformer CTC', '26.46', 'INT8', '27.36', '16.31', '--', '--', '--', ''),
    ('Pruned FastConformer', '5.87', 'FP32', '53.31', '34.71', '595', '698', '59', 'A'),
    ('Causal conv.\\ CTC', '1.06', 'FP32', '67.74', '36.45', '383', '615', '58', 'A'),
]
PACKAGE_SHORT = {'tiny_rl_step4446': 'Tiny, SFT + RL', 'm24_rl2': 'm24, 2 ep. + RL', 'm15s2_rl2': 'm15s2, 3 ep. + RL'}


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    full = DATA['full_dev']
    table('full_dev', 'Whole-recording GPU decoding on all 47,929 Dev recordings (quick scorer, BF16). '
          'Cohere decodes recordings longer than 35\\,s in overlapping 35\\,s chunks.',
          'tab:newfull', 'lrrrr', ['Model / checkpoint', 'Params (M)', 'Beams', 'WER (\\%)', 'CER (\\%)'],
          [[r['model'] + f" / {r['checkpoint_step']:,}", f"{r['parameters']/1e6:,.2f}", r['beams'], pct(r['wer']), pct(r['cer'])]
           for r in full])

    runs = DATA['cohere_runs']
    rows = []
    for run, (label, objective, data) in COHERE_LABELS.items():
        r = runs[run]
        evals = r['evaluations']
        start, best, last = evals[0], min(evals, key=lambda e: e['wer']), evals[-1]
        lr = r['config']['peak_lr']
        rows.append([label, objective, data, f"{lr:.0e}".replace('e-0', 'e-'), f"{r['final_step']:,}",
                     pct(start['wer']), f"{pct(best['wer'])} ({best['step']:,})", f"{pct(last['wer'])} ({last['step']:,})"])
    table('cohere_runs', 'Cohere continuations from the step-1,000 checkpoint (RL v4 starts from SFT v1 step 1,200). '
          'Data: duration-balanced Train, or the hard-example set. Dev-1000 quick WER (\\%) at the start, the best and the last '
          'evaluation; updates are optimizer steps completed before the run ended or was stopped.',
          'tab:cohereruns', 'llllrrrr', ['Run', 'Objective', 'Data', 'Peak LR', 'Updates', 'Start', 'Best (step)', 'Last (step)'], rows, size='footnotesize')

    table('cohere_beams', 'The selected Cohere checkpoint (SFT v1, step 1,200) on Dev-1000 by beam width.',
          'tab:coherebeams', 'rrrr', ['Beams', 'WER (\\%)', 'CER (\\%)', 'Decode time (s)'],
          [[r['beams'], pct(r['wer']), pct(r['cer']), f"{r['decode_seconds']:.0f}"] for r in DATA['cohere_final_dev1000']])

    ladder = DATA['ladder']
    table('ladder', 'The student ladder: each rung is cut from the previous trained rung and distilled; best Dev-1000 '
          'checkpoint of the first training stage, greedy decoding. Shapes are the saved designs.',
          'tab:newladder', 'lrrrrrrr', ['Run', 'Params (M)', 'Width', 'Heads', 'Enc./dec.', 'FFN', 'WER', 'CER'],
          [[r['run'], f"{r['parameters']/1e6:.2f}", r['design']['width'], r['design']['heads'],
            f"{r['design']['encoder_layers']}/{r['design']['decoder_layers']}", r['design']['ffn'], pct(r['wer']), pct(r['cer'])]
           for r in ladder])
    table('selection', 'Student checkpoint selection in the first training stage. Steps count optimizer updates inside each run; one staged epoch is '
          '1,332 updates.', 'tab:newselection', 'lrrrl',
          ['Run', 'Selected step', 'Final step', 'Epochs', 'Token-level teacher'],
          [[r['run'], f"{r['best']['step']:,}", f"{r['final_step']:,}", r['config']['epochs'], r['teacher'] or 'none (CE only)']
           for r in ladder])

    # Compact autoregressive models on full Dev: greedy and beam 4 side by side.
    students = {(r['name'], r['beams']): r for r in DATA['students_full_dev']}
    for r in full[:3]:
        students[('tiny_rl_step4446', r['beams'])] = r
    compact_rows, student_error_rows = [], []
    for name, (label, training, tag) in STUDENT_ROWS.items():
        greedy, beam4 = students.get((name, 1)), students.get((name, 4))
        if greedy is None and beam4 is None:
            continue
        params = f"{(greedy or beam4)['parameters']/1e6:.2f}"
        compact_rows.append([label, params, training,
                             pct(greedy['wer']) if greedy else '--', pct(greedy['cer']) if greedy else '--',
                             pct(beam4['wer']) if beam4 else '--', pct(beam4['cer']) if beam4 else '--'])
        shown = beam4 or greedy
        analysis = shown.get('analysis') if name != 'tiny_rl_step4446' else DATA['analyses']['tiny_full']
        if analysis:
            o, runaway = analysis['groups']['overall'], analysis['runaway_transcripts']
            student_error_rows.append([label, tag, shown['beams'], pct(o['substitution_rate']), pct(o['deletion_rate']),
                                       pct(o['insertion_rate']), pct(o['exact']), f"{runaway['count']:,}", pct(runaway['share_of_all_errors'])])
    table('compact_full', 'Compact autoregressive models on all 47,929 Dev recordings (quick scorer, whole-recording GPU decoding). '
          "Each student is cut from the model above it; ``+'' rows continue the row before them. Tiny with beam 2 scores "
          + pct(full[1]['wer']) + '\\%; m2s was not decoded with a beam.',
          'tab:compactfull', 'lrlrrrr', ['Model', 'Params (M)', 'Training', 'Greedy WER', 'CER', 'Beam-4 WER', 'CER'],
          compact_rows, size='footnotesize')
    table('student_errors', 'Error decomposition of the compact models on full Dev at the beam width shown (uncapped rates per '
          'reference word; Exact: recordings transcribed without error; runaway: hypotheses over 1.5 times the reference length, '
          'with their share of all word errors).',
          'tab:studenterrors', 'llrrrrrrr', ['Model', 'Stage', 'Beams', 'S', 'D', 'I', 'Exact', 'Runaways', 'Error share'],
          student_error_rows, size='footnotesize')

    # Continuation runs of Tiny and the students (second and third epochs, RL).
    later = DATA['later_runs'] | {'rl_tiny_v2_sum': DATA['tiny_runs']['rl_tiny_v2_sum']}
    later_rows = []
    for name, (label, start, objective) in LATER_LABELS.items():
        r = later.get(name)
        if not r:
            continue
        evals = r['evaluations']
        best, last = min(evals, key=lambda e: e['wer']), evals[-1]
        state = {'complete': 'complete', 'stopped': 'stopped', 'time_slice': 'stopped', 'training': 'paused'}[r['state']]
        later_rows.append([label, start, objective, f"{r['config']['peak_lr']:.1e}".replace('e-0', 'e-'), f"{r['final_step']:,} ({state})",
                           pct(evals[0]['wer']), f"{pct(best['wer'])} ({best['step']:,})", f"{pct(last['wer'])} ({last['step']:,})"])
    table('later_runs', 'Continuation runs of the compact models, in the order they were started. Dev-1000 quick WER (\\%) at the '
          'start, the best and the last evaluation; updates are optimizer steps completed when the run finished its epoch, was '
          'stopped (budget exhausted or no progress), or was paused.',
          'tab:laterruns', 'lllrlrrr', ['Run', 'Starts from', 'Objective', 'Peak LR', 'Updates', 'Start', 'Best (step)', 'Last (step)'],
          later_rows, size='scriptsize', colsep='3.5pt')

    # CPU packages: the earlier official-evaluator measurements and the three later packages.
    packages = DATA['packages']
    package_rows = list(EARLIER_PACKAGES)
    detail_rows = []
    for name, p in packages.items():
        for beam in ('1', '2', '4'):
            lat = p['latency'].get(beam)
            if not lat:
                continue
            if name == 'tiny_rl_step4446':
                score = DATA['official_tiny_full_dev'].get(beam)
            else:
                record = students.get((name, int(beam)))
                score = record['official'] if record else None
            cost = p['cost'].get(beam)
            detail_rows.append([PACKAGE_SHORT[name], beam, pct(score['wer']) if score else '--', pct(score['cer']) if score else '--',
                                ms(lat['ttft']['median']), ms(lat['ttft']['p95']), ms(lat['stable_ttft']['median']),
                                ms(lat['stable_ttft']['p95']), ms(lat['ttlt']['median']), ms(lat['ttlt']['p95']),
                                lat['first_word_revised'], f"{cost['compute_seconds_per_audio_hour']:.0f}" if cost else '--'])
            if beam == '4':
                package_rows.append([PACKAGE_SHORT[name], f"{p['parameters']/1e6:.2f}", 'FP32', pct(score['wer']), pct(score['cer']),
                                     ms(lat['ttft']['median']), ms(lat['stable_ttft']['median']), ms(lat['ttlt']['median']), 'B'])
    table('packages', 'Exported CPU packages: official full-Dev scores and median streaming latencies in milliseconds. '
          'Timing A: official evaluator image, four CPU cores, TTFT from the aligned speech onset. Timing B: the challenge\'s local '
          'decoder, one thread of a laptop CPU, beam 4, TTFT from the start of the audio (no onset alignment); A and B are not '
          'comparable. The 26M model was not timed; p95 values and CPU cost are in Table~\\ref{tab:packagedetail}.',
          'tab:cpupackages', 'lrlrrrrrc', ['Model', 'Params', 'Prec.', 'WER', 'CER', 'TTFT', 'Stable', 'TTLT', 'Timing'],
          package_rows, size='footnotesize')
    subset = DATA['latency_subset']
    table('package_detail', f"The later ONNX packages under the challenge's local streaming decoder on a {subset['recordings']}-recording Dev "
          f"subset ({subset['audio_seconds']/60:.1f} min of audio), audio paced in real time, one ONNX Runtime thread. Official full-Dev "
          "scores; latencies in milliseconds from the start of the audio (TTFT, stable TTFT) or from its end (TTLT); ``revised'' counts "
          'recordings whose first emitted word differed from the final first word; cost is CPU seconds per hour of audio on a '
          '300-recording subset with two worker processes.',
          'tab:packagedetail', 'lrrrrrrrrrrr',
          ['Package', 'Beams', 'WER', 'CER', 'TTFT', 'p95', 'Stable', 'p95', 'TTLT', 'p95', 'Revised', 'Cost (s/h)'],
          detail_rows, size='scriptsize')

    analyses = DATA['analyses']
    cohere_key = 'cohere_final_full' if 'cohere_final_full' in analyses else 'cohere_start_full'
    cohere_name = 'Cohere (step 1,200)' if cohere_key == 'cohere_final_full' else 'Cohere (step 1,000)'
    a, b = analyses[cohere_key], analyses['tiny_full']
    table('duration', f'Full-Dev diagnostics by recording duration, beam 4: {cohere_name} and Tiny. WER is the clipped '
          'per-bucket rate; the error share is each bucket\'s fraction of all uncapped word errors.',
          'tab:newduration', 'lrrrrr', ['Duration (s)', 'Recordings', 'Cohere WER', 'Tiny WER', 'Cohere share', 'Tiny share'],
          [[k.replace('>', '$>$').replace('-', '--').removesuffix('s'), f"{v['recordings']:,}", pct(v['wer']), pct(b['by_duration'][k]['wer']),
            pct(v['share_of_all_errors']), pct(b['by_duration'][k]['share_of_all_errors'])] for k, v in a['by_duration'].items()], size='footnotesize')
    names = {'ALS': 'ALS', 'Cerebral Palsy': 'Cerebral palsy', 'Down Syndrome': 'Down syndrome',
             "Parkinson's Disease": "Parkinson's disease", 'Stroke': 'Stroke'}
    table('etiology', f'Full-Dev diagnostics by etiology, beam 4: {cohere_name} and Tiny. Percentages; the error share '
          'is the group\'s fraction of all uncapped word errors. Etiology is not a severity label.',
          'tab:newetiology', 'lrrrrr', ['Etiology', 'Recordings', 'Cohere WER', 'Tiny WER', 'Cohere share', 'Tiny share'],
          [[names[k], f"{v['recordings']:,}", pct(v['wer']), pct(b['by_etiology'][k]['wer']),
            pct(v['share_of_all_errors']), pct(b['by_etiology'][k]['share_of_all_errors'])] for k, v in a['by_etiology'].items()], size='footnotesize')
    table('errors', f'Full-Dev error decomposition, beam 4: {cohere_name} and Tiny. S, D, I are uncapped rates per reference '
          'word, so their sum exceeds the clipped WER. Exact: recordings transcribed without error.',
          'tab:newerrors', 'lrrrrrr', ['Model', 'Params (M)', 'S', 'D', 'I', 'S+D+I', 'Exact (\\%)'],
          [[name, params] + [pct(o[k]) for k in ('substitution_rate', 'deletion_rate', 'insertion_rate', 'diagnostic_wer', 'exact')]
           for name, params, o in [(cohere_name, '2,065.65', a['groups']['overall']), ('Tiny', '27.09', b['groups']['overall'])]])

    table('chunking', 'Cohere step-1,000 checkpoint, Dev-1000, by inference chunk length (greedy, rescored from saved predictions).',
          'tab:newchunking', 'rrr', ['Chunk length (s)', 'WER (\\%)', 'CER (\\%)'],
          [[r['window_seconds'], pct(r['wer']), pct(r['cer'])] for r in DATA['cohere_chunking']])
    table('cpu_tiny', 'The Tiny ONNX CPU package on 300 Dev recordings by final beam width in the first pilot (quick scorer; two worker '
          'processes, one thread each).', 'tab:newcpu', 'rrrr', ['Final beams', 'WER (\\%)', 'CER (\\%)', 'Wall time (s)'],
          [[r['beams'], pct(r['wer']), pct(r['cer']), f"{r['wall_seconds']:.1f}"] for r in DATA['cpu_dev300']])

    # Macros for numbers quoted in the prose.
    start = next(r for r in full if r['checkpoint_step'] == 1000)
    final = next((r for r in full if r['checkpoint_step'] == 1200), None)
    dev = {r['beams']: r for r in DATA['cohere_final_dev1000']}
    sft = runs['cohere_sft_v1']['evaluations']
    over8 = {k: v for k, v in a['by_duration'].items() if k in ('8-12s', '12-20s', '20-35s', '>35s')}
    tiny_over8 = {k: v for k, v in b['by_duration'].items() if k in over8}
    cp_ds = [a['by_etiology']['Cerebral Palsy'], a['by_etiology']['Down Syndrome']]
    s = lambda name, beam: students[(name, beam)]
    official = lambda name, beam: (DATA['official_tiny_full_dev'][str(beam)] if name == 'tiny_rl_step4446' else s(name, beam)['official'])
    pkg = lambda name, beam, key, stat='median': ms(packages[name]['latency'][str(beam)][key][stat])
    gains = lambda beam: [100 * (s(x, beam)['wer'] - s(x + '_e2', beam)['wer']) for x in ('m7g', 'm5g')]
    macros = {
        'CohereStartFullWER': pct(start['wer']), 'CohereStartFullCER': pct(start['cer']),
        'CohereFinalFullWER': pct(final['wer']) if final else '(pending)',
        'CohereFinalFullCER': pct(final['cer']) if final else '(pending)',
        'CohereFinalDevGreedyWER': pct(dev[1]['wer']), 'CohereFinalDevBeamFourWER': pct(dev[4]['wer']),
        'CohereFinalDevBeamEightWER': pct(dev[8]['wer']), 'CohereFinalDevBeamFourCER': pct(dev[4]['cer']),
        'CohereSftFinalStepWER': pct(sft[-1]['wer']), 'CohereSftUpdates': f"{runs['cohere_sft_v1']['final_step']:,}",
        'LadderLastWER': pct(ladder[-1]['wer']), 'LadderLastParams': f"{ladder[-1]['parameters']/1e6:.2f}",
        'LadderFirstWER': pct(ladder[0]['wer']),
        'LadderLastFullWER': pct(s('m2s', 1)['wer']), 'LadderFirstFullWER': pct(s('m24', 1)['wer']),
        'TinyBeamFourFullWER': pct(full[2]['wer']), 'TinyGreedyFullWER': pct(full[0]['wer']),
        'TinyRlTwoGreedyWER': pct(s('tiny_rl_v2_s400', 1)['wer']), 'TinyRlTwoBeamFourWER': pct(s('tiny_rl_v2_s400', 4)['wer']),
        'MtwentyfourOneEpochBeamFour': pct(s('m24', 4)['wer']), 'MtwentyfourOneEpochGreedy': pct(s('m24', 1)['wer']),
        'MtwentyfourRefinedBeamFour': pct(s('m24_rl2', 4)['wer']), 'MtwentyfourRefinedGreedy': pct(s('m24_rl2', 1)['wer']),
        'MfifteenTwoEpochBeamFour': pct(s('m15s2', 4)['wer']), 'MfifteenRefinedBeamFour': pct(s('m15s2_rl2', 4)['wer']),
        'MfifteenRefinedGreedy': pct(s('m15s2_rl2', 1)['wer']),
        'MtenBeamFour': pct(s('m10s', 4)['wer']), 'MthreeBeamFour': pct(s('m3g', 4)['wer']),
        'MsevenTwoEpochBeamFour': pct(s('m7g_e2', 4)['wer']), 'MfiveTwoEpochBeamFour': pct(s('m5g_e2', 4)['wer']),
        'SecondEpochGreedyGainLow': f"{min(gains(1)):.1f}", 'SecondEpochGreedyGainHigh': f"{max(gains(1)):.1f}",
        'SecondEpochBeamGainLow': f"{min(gains(4)):.1f}", 'SecondEpochBeamGainHigh': f"{max(gains(4)):.1f}",
        'MtwentyfourOneEpochInsertion': f"{100 * s('m24', 4)['analysis']['groups']['overall']['insertion_rate']:.1f}",
        'MtwentyfourRefinedInsertion': f"{100 * s('m24_rl2', 4)['analysis']['groups']['overall']['insertion_rate']:.1f}",
        'TinyInsertion': f"{100 * b['groups']['overall']['insertion_rate']:.1f}",
        'TinyOfficialBeamFour': pct(official('tiny_rl_step4446', 4)['wer']), 'TinyOfficialGreedy': pct(official('tiny_rl_step4446', 1)['wer']),
        'MtwentyfourOfficialBeamFour': pct(official('m24_rl2', 4)['wer']), 'MfifteenOfficialBeamFour': pct(official('m15s2_rl2', 4)['wer']),
        'TinyPkgTtft': pkg('tiny_rl_step4446', 4, 'ttft'), 'TinyPkgStableTtft': pkg('tiny_rl_step4446', 4, 'stable_ttft'),
        'TinyPkgTtlt': pkg('tiny_rl_step4446', 4, 'ttlt'), 'TinyPkgTtltGreedy': pkg('tiny_rl_step4446', 1, 'ttlt'),
        'MtwentyfourPkgStableTtft': pkg('m24_rl2', 4, 'stable_ttft'), 'MtwentyfourPkgTtlt': pkg('m24_rl2', 4, 'ttlt'),
        'MfifteenPkgStableTtft': pkg('m15s2_rl2', 4, 'stable_ttft'), 'MfifteenPkgTtlt': pkg('m15s2_rl2', 4, 'ttlt'),
        'PkgTtftLow': ms(min(p['latency'][k]['ttft']['median'] for p in packages.values() for k in p['latency'])),
        'PkgTtftHigh': ms(max(p['latency'][k]['ttft']['median'] for p in packages.values() for k in p['latency'])),
        'TinyPkgCost': f"{packages['tiny_rl_step4446']['cost']['4']['compute_seconds_per_audio_hour']:.0f}",
        'MfifteenPkgCost': f"{packages['m15s2_rl2']['cost']['4']['compute_seconds_per_audio_hour']:.0f}",
        'CohereOverEightShare': f"{100*sum(v['share_of_all_errors'] for v in over8.values()):.0f}",
        'TinyOverEightShare': f"{100*sum(v['share_of_all_errors'] for v in tiny_over8.values()):.0f}",
        'OverEightRecordingShare': f"{100*sum(v['recordings'] for v in over8.values())/47929:.0f}",
        'CpDsErrorShare': f"{100*sum(v['share_of_all_errors'] for v in cp_ds):.0f}",
        'CpDsRecordingShare': f"{100*sum(v['recordings'] for v in cp_ds)/47929:.0f}",
        'CohereAnalysisStep': '1{,}200' if cohere_key == 'cohere_final_full' else '1{,}000',
    }
    (TABLES / 'metrics.tex').write_text('% Generated quantitative macros; do not hand-edit.\n' +
                                        ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in macros.items()))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 2.45), constrained_layout=True)
    ax = axes[0]
    styles = {'cohere_sft_v1': (BLUE, '-', 'o', 'SFT v1 (5e-6)'), 'cohere_sft_v2': ('#7aa6d6', '--', 's', 'SFT v2 (2e-6)'),
              'cohere_rl_v2': (RUST, '-', '^', 'RL v2, hard set'), 'cohere_rl_v3': ('#d08a62', '--', 'v', 'RL v3'),
              'cohere_rl_v4': ('#8c3b1c', ':', 'D', 'RL v4 (from SFT v1 step 1,200)')}
    for run, (color, line, marker, label) in styles.items():
        evals = runs[run]['evaluations']
        offset = 1200 if run == 'cohere_rl_v4' else 0
        ax.plot([e['step'] + offset for e in evals], [100 * e['wer'] for e in evals], line, color=color, marker=marker,
                markersize=3.5, linewidth=1.2, label=label)
    ax.axhline(100 * sft[0]['wer'], color=GREY, linewidth=0.8, linestyle=(0, (1, 2)))
    ax.set(xlabel='Updates after the step-1,000 checkpoint', ylabel='Dev-1000 quick WER (%)', title='Cohere continuations')
    ax.set_ylim(7.0, 9.3)
    ax.legend(frameon=False, fontsize=7, loc='upper right')

    ax = axes[1]
    first_stage = ['m24', 'm15s2', 'm10s', 'm7g', 'm5g', 'm3g', 'm2s']
    x = lambda name: s(name, 1)['parameters'] / 1e6
    ax.plot([x(n) for n in first_stage], [100 * s(n, 1)['wer'] for n in first_stage], 'o-', color=RUST, markersize=4, label='students, first stage, greedy')
    beam_stage = [n for n in first_stage if (n, 4) in students]
    ax.plot([x(n) for n in beam_stage], [100 * s(n, 4)['wer'] for n in beam_stage], 's--', color=RUST, markersize=3.5, linewidth=1, label='same, beam 4')
    refined = ['m24_rl2', 'm15s2_rl2', 'm7g_e2', 'm5g_e2']
    ax.plot([x(n) for n in refined], [100 * s(n, 4)['wer'] for n in refined], 'D', color=GREEN, markersize=4.5, linestyle='none', label='after more training, beam 4')
    ax.plot([27.09], [100 * full[0]['wer']], 'o', color=BLUE, markersize=4)
    ax.plot([27.09], [100 * full[2]['wer']], 's', color=BLUE, markersize=4)
    ax.annotate('Tiny', (27.09, 100 * full[2]['wer']), xytext=(5, -3), textcoords='offset points', fontsize=7, color=BLUE)
    for n in first_stage:
        ax.annotate(n, (x(n), 100 * s(n, 1)['wer']), xytext=((-22, -10) if n == 'm24' else (4, 4)), textcoords='offset points', fontsize=7)
    ax.axhline(20, color=GREY, linestyle='--', linewidth=0.8)
    ax.set_xscale('log')
    ax.set_xticks([2, 5, 10, 20, 30]); ax.set_xticklabels(['2', '5', '10', '20', '30']); ax.set_xlim(1.7, 42)
    ax.set(xlabel='Parameters (millions, log scale)', ylabel='Full-Dev quick WER (%)', title='Structured compression of Tiny',
           ylim=(5, 100))
    ax.legend(frameon=False, fontsize=6.5, loc='upper right')
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
    fig.savefig(PAPER / 'figures/updates_cohere_and_ladder.pdf')
    fig.savefig(PAPER / 'figures/updates_cohere_and_ladder.png', dpi=180)
    plt.close(fig)
    print('Rendered', len(list(TABLES.glob('*.tex'))), 'table files, metric macros and the figure from frozen evidence.')


if __name__ == '__main__':
    main()
