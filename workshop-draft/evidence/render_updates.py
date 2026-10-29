"""Render the generated tables, macros and figures from the frozen evidence ledger."""
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / '.mpl'))
PAPER = Path(__file__).resolve().parents[1]
DATA = json.loads((PAPER / 'evidence/updates_20261023.json').read_text())
TABLES = PAPER / 'tables/updates'
BLUE, RUST, GREY = '#245c96', '#a74f27', '#6b6b6b'


def pct(value):
    return f'{100 * value:.2f}'


def table(name, caption, label, columns, header, rows, size='small'):
    text = ('% Generated from evidence/updates_20261023.json; do not hand-edit.\n'
            f'\\begin{{table}}[!htbp]\n\\centering\\{size}\n\\caption{{{caption}}}\n\\label{{{label}}}\n'
            f'\\begin{{tabular}}{{{columns}}}\n\\toprule\n' + ' & '.join(header) + ' \\\\\n\\midrule\n')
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
          'checkpoint, greedy decoding. Shapes are the saved designs.',
          'tab:newladder', 'lrrrrrrr', ['Run', 'Params (M)', 'Width', 'Heads', 'Enc./dec.', 'FFN', 'WER', 'CER'],
          [[r['run'], f"{r['parameters']/1e6:.2f}", r['design']['width'], r['design']['heads'],
            f"{r['design']['encoder_layers']}/{r['design']['decoder_layers']}", r['design']['ffn'], pct(r['wer']), pct(r['cer'])]
           for r in ladder])
    table('selection', 'Student checkpoint selection. Steps count optimizer updates inside each run; one staged epoch is '
          '1,332 updates.', 'tab:newselection', 'lrrrl',
          ['Run', 'Selected step', 'Final step', 'Epochs', 'Token-level teacher'],
          [[r['run'], f"{r['best']['step']:,}", f"{r['final_step']:,}", r['config']['epochs'], r['teacher'] or 'none (CE only)']
           for r in ladder])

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
    table('cpu_tiny', 'The Tiny ONNX CPU package on 300 Dev recordings by final beam width (quick scorer; two worker '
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
    macros = {
        'CohereStartFullWER': pct(start['wer']), 'CohereStartFullCER': pct(start['cer']),
        'CohereFinalFullWER': pct(final['wer']) if final else '(pending)',
        'CohereFinalFullCER': pct(final['cer']) if final else '(pending)',
        'CohereFinalDevGreedyWER': pct(dev[1]['wer']), 'CohereFinalDevBeamFourWER': pct(dev[4]['wer']),
        'CohereFinalDevBeamEightWER': pct(dev[8]['wer']), 'CohereFinalDevBeamFourCER': pct(dev[4]['cer']),
        'CohereSftFinalStepWER': pct(sft[-1]['wer']), 'CohereSftUpdates': f"{runs['cohere_sft_v1']['final_step']:,}",
        'LadderLastWER': pct(ladder[-1]['wer']), 'LadderLastParams': f"{ladder[-1]['parameters']/1e6:.2f}",
        'LadderFirstWER': pct(ladder[0]['wer']),
        'TinyBeamFourFullWER': pct(full[2]['wer']), 'TinyGreedyFullWER': pct(full[0]['wer']),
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
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 2.7), constrained_layout=True)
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
    ax.plot([r['parameters'] / 1e6 for r in ladder], [100 * r['wer'] for r in ladder], 'o-', color=RUST, markersize=4)
    ax.plot([TINY_PARAMETERS_M := 27.09], [100 * full[0]['wer']], 'o', color=BLUE, markersize=4)
    ax.annotate('Tiny, greedy\n(full Dev)', (27.09, 100 * full[0]['wer']), xytext=(6, 2), textcoords='offset points', fontsize=7, color=BLUE)
    for r in ladder:
        ax.annotate(r['run'], (r['parameters'] / 1e6, 100 * r['wer']), xytext=((-20, -11) if r['run'] == 'm24' else (4, 4)),
                    textcoords='offset points', fontsize=7)
    ax.axhline(20, color=GREY, linestyle='--', linewidth=0.8)
    ax.set_xscale('log')
    ax.set_xticks([2, 5, 10, 20, 30]); ax.set_xticklabels(['2', '5', '10', '20', '30']); ax.set_xlim(1.7, 42)
    ax.set(xlabel='Parameters (millions, log scale)', ylabel='Dev-1000 quick WER (%)', title='Structured compression of Tiny',
           ylim=(5, 100))
    for ax in axes:
        ax.grid(axis='y', alpha=.2)
    fig.savefig(PAPER / 'figures/updates_cohere_and_ladder.pdf')
    fig.savefig(PAPER / 'figures/updates_cohere_and_ladder.png', dpi=180)
    plt.close(fig)
    print('Rendered', len(list(TABLES.glob('*.tex'))), 'table files, metric macros and the figure from frozen evidence.')


if __name__ == '__main__':
    main()
