"""Check the built manuscript against the frozen evidence ledger (evidence/updates.json).

Verifies: source hashes (when the original files are present), every generated table row
against the ledger, aggregate consistency of the error analyses, citation keys, the page
layout (main paper ends on page 7, appendix starts on page 8), the absence of LaTeX
warnings, and that the headline numbers appear in the rendered PDF.
"""
import hashlib
import json
from pathlib import Path
import re

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent


def main():
    data = json.loads((PAPER / 'evidence/updates.json').read_text())
    checked, absent, changed = [], [], []
    for name, record in data['sources'].items():
        path = ROOT / name
        if not path.exists():
            absent.append(name)
            continue
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        (checked if actual == record['sha256'] else changed).append(name)
    assert not changed, f'Snapshot source changed: {changed}'

    def rows(name):
        path = PAPER / 'tables/updates' / (name + '.tex')
        return [[x.strip() for x in line.removesuffix('\\\\').split('&')]
                for line in path.read_text().splitlines() if '&' in line and line.endswith('\\\\')][1:]

    def pct(x):
        return f'{100*x:.2f}'

    def ms(x):
        return f'{1000*x:,.0f}'

    final_present = data['final_checkpoint']['full_dev_evaluated']
    assert len(rows('full_dev')) == len(data['full_dev']) == (5 if final_present else 4)
    for row, record in zip(rows('full_dev'), data['full_dev'], strict=True):
        assert row[1:] == [f"{record['parameters']/1e6:,.2f}", str(record['beams']), pct(record['wer']), pct(record['cer'])]
        assert record['recordings'] == 47929
    for row, record in zip(rows('cohere_beams'), data['cohere_final_dev1000'], strict=True):
        assert row[:3] == [str(record['beams']), pct(record['wer']), pct(record['cer'])] and record['recordings'] == 1000
    runs = data['cohere_runs']
    assert len(rows('cohere_runs')) == len(runs) == 5
    for row in rows('cohere_runs'):
        run = {'SFT v1': 'cohere_sft_v1', 'SFT v2': 'cohere_sft_v2', 'RL v2': 'cohere_rl_v2',
               'RL v3': 'cohere_rl_v3', 'RL v4': 'cohere_rl_v4'}[row[0]]
        evals = runs[run]['evaluations']
        best = min(evals, key=lambda e: e['wer'])
        assert row[4] == f"{runs[run]['final_step']:,}"
        assert row[5] == pct(evals[0]['wer'])
        assert row[6] == f"{pct(best['wer'])} ({best['step']:,})"
        assert row[7] == f"{pct(evals[-1]['wer'])} ({evals[-1]['step']:,})"
    # RL v2's in-run scores agree with the rescored prediction files.
    for rescored, step in zip(data['cohere_rl_v2'], (0, 100)):
        in_run = next(e for e in runs['cohere_rl_v2']['evaluations'] if e['step'] == step)
        assert abs(rescored['wer'] - in_run['wer']) < 1e-9
    assert len(rows('ladder')) == len(data['ladder']) == 7
    for row, record in zip(rows('ladder'), data['ladder'], strict=True):
        assert row[0] == record['run'] and row[1] == f"{record['parameters']/1e6:.2f}"
        assert row[-2:] == [pct(record['wer']), pct(record['cer'])]
        assert record['recordings'] == 1000 and record['final_state'] in ('complete', 'stopped')

    # Compact models on full Dev: every row's greedy and beam-4 scores come from a 47,929-recording evaluation.
    students = {(r['name'], r['beams']): r for r in data['students_full_dev']}
    for r in data['full_dev'][:3]:
        students[('tiny_rl_step4446', r['beams'])] = r
    assert all(r['recordings'] == 47929 for r in students.values())
    order = ['tiny_rl_step4446', 'tiny_rl_v2_s400', 'm24', 'm24_rl2', 'm15s2', 'm15s2_rl2', 'm10s', 'm7g', 'm7g_e2',
             'm5g', 'm5g_e2', 'm3g', 'm2s']
    compact = rows('compact_stages')
    assert len(compact) == len(order)
    for row, name in zip(compact, order, strict=True):
        greedy, beam4 = students.get((name, 1)), students.get((name, 4))
        assert row[1] == f"{(greedy or beam4)['parameters']/1e6:.2f}"
        assert row[3:5] == ([pct(greedy['wer']), pct(greedy['cer'])] if greedy else ['--', '--'])
        assert row[5:7] == ([pct(beam4['wer']), pct(beam4['cer'])] if beam4 else ['--', '--'])
    # The main-paper table keeps one row per model: its last training stage, plus the official score where it was run.
    best = ['tiny_rl_step4446', 'm24_rl2', 'm15s2_rl2', 'm10s', 'm7g_e2', 'm5g_e2', 'm3g', 'm2s']
    main_rows = rows('compact_full')
    assert len(main_rows) == len(best)
    for row, name in zip(main_rows, best, strict=True):
        greedy, beam4 = students[(name, 1)], students.get((name, 4))
        assert row[1] == f"{greedy['parameters']/1e6:.2f}"
        for cells, record, beam in ((row[3:5], greedy, 1), (row[5:7], beam4, 4)):
            if record is None:
                assert cells == ['--', '--']
                continue
            official = data['official_tiny_full_dev'].get(str(beam)) if name == 'tiny_rl_step4446' else record.get('official')
            shown = official or record
            assert cells == [pct(shown['wer']), pct(shown['cer'])], (name, beam, cells)
        if name in ('tiny_rl_step4446', 'm24_rl2', 'm15s2_rl2'):  # the body's one number per model is the official one
            assert (data['official_tiny_full_dev'].get('4') if name == 'tiny_rl_step4446' else beam4.get('official'))
    # The error table lists the same models in the same order, at beam 4 where it was run, else greedy.
    expected = []
    for name in order:
        shown = students.get((name, 4)) or students.get((name, 1))
        analysis = data['analyses']['tiny_full'] if name == 'tiny_rl_step4446' else shown.get('analysis')
        if analysis:
            o, runaway = analysis['groups']['overall'], analysis['runaway_transcripts']
            expected.append([str(shown['beams']), pct(o['substitution_rate']), pct(o['deletion_rate']), pct(o['insertion_rate']),
                             pct(o['exact']), f"{runaway['count']:,}", pct(runaway['share_of_all_errors'])])
    for row, want in zip(rows('student_errors'), expected, strict=True):
        assert row[2:] == want, (row, want)

    # Continuation runs.
    later = data['later_runs'] | {'rl_tiny_v2_sum': data['tiny_runs']['rl_tiny_v2_sum']}
    later_names = {'Tiny RL v2': 'rl_tiny_v2_sum', 'Tiny RL v2 (cont.)': 'tiny_rl_v2c2', 'm24 epoch 2': 'm24_e2', 'm24 RL': 'm24_rl2',
                   'm15s2 epoch 3': 'm15s2_e3', 'm15s2 RL': 'm15s2_rl2', 'm7g epoch 2': 'm7g_e2', 'm5g epoch 2': 'm5g_e2',
                   'm3g epoch 2': 'm3g_e2'}
    for row in rows('later_runs'):
        r = later[later_names[row[0]]]
        evals = r['evaluations']
        best = min(evals, key=lambda e: e['wer'])
        assert row[4].startswith(f"{r['final_step']:,}")
        assert row[5] == pct(evals[0]['wer']) and row[6] == f"{pct(best['wer'])} ({best['step']:,})"
        assert row[7] == f"{pct(evals[-1]['wer'])} ({evals[-1]['step']:,})"

    # CPU packages: the later rows come from the ledger; the earlier rows are the 20 October official measurements.
    packages = data['packages']
    labels = {'Tiny': 'tiny_rl_step4446', 'm24': 'm24_rl2', 'm15s2': 'm15s2_rl2'}
    later_rows = [row for row in rows('packages') if row[-1] == 'B']
    assert len(later_rows) == len(packages) == 3
    for row in later_rows:
        name = labels[row[0]]
        lat = packages[name]['latency']['4']
        official = data['official_tiny_full_dev']['4'] if name == 'tiny_rl_step4446' else students[(name, 4)]['official']
        assert official['n_utts'] == 47929
        assert row[3:5] == [pct(official['wer']), pct(official['cer'])]
        assert row[5:8] == [ms(lat['ttft']['median']), ms(lat['stable_ttft']['median']), ms(lat['ttlt']['median'])]
        assert lat['recordings'] == 100 and lat['ttft']['count'] == 100
    assert [row[:5] for row in rows('packages') if row[-1] != 'B'] == [
        ['FastConformer CTC', '26.46', 'INT8', '27.36', '16.31'],
        ['Pruned FastConformer', '5.87', 'FP32', '53.31', '34.71'], ['Causal conv.\\ CTC', '1.06', 'FP32', '67.74', '36.45']]
    for row in rows('package_detail'):
        name = labels[row[0]]
        lat = packages[name]['latency'][row[1]]
        cost = packages[name]['cost'].get(row[1])
        assert row[4:10] == [ms(lat['ttft']['median']), ms(lat['ttft']['p95']), ms(lat['stable_ttft']['median']),
                             ms(lat['stable_ttft']['p95']), ms(lat['ttlt']['median']), ms(lat['ttlt']['p95'])]
        assert row[10] == str(lat['first_word_revised'])
        assert row[11] == (f"{cost['compute_seconds_per_audio_hour']:.0f}" if cost else '--')
        if cost:
            assert cost['recordings'] == 300
    for p in packages.values():
        assert p['parity']['mismatches'] == 0 or p['label'] == 'Tiny SFT+RL'

    # Data distribution: every row against the ledger, and the parts add up to the totals.
    dist = data['data_distribution']
    for split in ('train', 'dev'):
        d = dist[split]
        for key in ('by_duration', 'by_etiology'):
            assert sum(g['recordings'] for g in d[key].values()) == d['total']['recordings']
            assert abs(sum(g['hours'] for g in d[key].values()) - d['total']['hours']) < 1e-6
    assert dist['dev']['total']['recordings'] == 47929 and dist['train']['total']['recordings'] == 336075
    assert dist['train']['total']['speakers'] == 875 and dist['dev']['total']['speakers'] == 124
    body_rows = [r for r in rows('data') if r[0] not in ('Duration (s)', 'Etiology') and not r[0].startswith('\\cmidrule')]
    duration_rows = [r for r in body_rows if len(r) == 5]
    etiology_rows = [r for r in body_rows if len(r) == 7]
    expected = []
    for label in dist['train']['by_duration']:
        if label == '<=1s':
            continue
        t, d = dict(dist['train']['by_duration'][label]), dict(dist['dev']['by_duration'][label])
        if label == '1-2s':  # the renderer folds the sub-second recordings into the first bucket
            for g, split in ((t, 'train'), (d, 'dev')):
                for k in ('recordings', 'hours'):
                    g[k] += dist[split]['by_duration']['<=1s'][k]
        expected.append([f"{t['recordings']:,}", f"{t['hours']:,.1f}", f"{d['recordings']:,}", f"{d['hours']:,.1f}"])
    t, d = dist['train']['total'], dist['dev']['total']
    expected.append([f"{t['recordings']:,}", f"{t['hours']:,.1f}", f"{d['recordings']:,}", f"{d['hours']:,.1f}"])
    assert [r[1:] for r in duration_rows if r[0] != ''] == expected, 'duration table differs from the ledger'
    expected = []
    for e in list(dist['train']['by_etiology']) + ['total']:
        t = dist['train']['total'] if e == 'total' else dist['train']['by_etiology'][e]
        d = dist['dev']['total'] if e == 'total' else dist['dev']['by_etiology'][e]
        expected.append([f"{t['speakers']:,}", f"{t['recordings']:,}", f"{t['hours']:,.1f}",
                         f"{d['speakers']:,}", f"{d['recordings']:,}", f"{d['hours']:,.1f}"])
    assert [r[1:] for r in etiology_rows if r[0] != ''] == expected, 'etiology table differs from the ledger'

    for row, record in zip(rows('chunking'), data['cohere_chunking'], strict=True):
        assert row == [str(record['window_seconds']), pct(record['wer']), pct(record['cer'])]
    for row, record in zip(rows('cpu_tiny'), data['cpu_dev300'], strict=True):
        assert row == [str(record['beams']), pct(record['wer']), pct(record['cer']), f"{record['wall_seconds']:.1f}"]
        assert record['recordings'] == 300
    analyses = data['analyses']
    cohere_key = 'cohere_final_full' if 'cohere_final_full' in analyses else 'cohere_start_full'
    cohere, tiny = analyses[cohere_key], analyses['tiny_full']
    for a in [cohere, tiny] + [r['analysis'] for r in data['students_full_dev'] if r['analysis']]:
        assert sum(r['recordings'] for r in a['by_duration'].values()) == 47929
        assert sum(r['recordings'] for r in a['by_etiology'].values()) == 47929
        assert abs(sum(r['share_of_all_errors'] for r in a['by_duration'].values()) - 1) < 1e-12
        o = a['groups']['overall']
        assert abs(sum(o[k] for k in ('substitution_rate', 'deletion_rate', 'insertion_rate')) - o['diagnostic_wer']) < 1e-12
    for row, (key, c) in zip(rows('duration'), cohere['by_duration'].items(), strict=True):
        t = tiny['by_duration'][key]
        assert row[1:] == [f"{c['recordings']:,}", pct(c['wer']), pct(t['wer']), pct(c['share_of_all_errors']), pct(t['share_of_all_errors'])]
    for row, (key, c) in zip(rows('etiology'), cohere['by_etiology'].items(), strict=True):
        t = tiny['by_etiology'][key]
        assert row[1:] == [f"{c['recordings']:,}", pct(c['wer']), pct(t['wer']), pct(c['share_of_all_errors']), pct(t['share_of_all_errors'])]

    body = '\n'.join((PAPER / f).read_text() for f in ('introduction.tex', 'methodology.tex', 'results.tex', 'limitations.tex', 'conclusion.tex'))
    assert 'Dev-1000' not in body, 'the internal selection subset must stay out of the main text'
    assert not re.search(r'\bquick\b', body, re.IGNORECASE), 'the body reports one WER per model, without scorer names'
    aux = (PAPER / 'neurips_2026.aux').read_text()
    body_end = int(re.search(r'\\newlabel\{body:end\}\{\{[^}]*\}\{(\d+)\}', aux).group(1))
    refs_end = int(re.search(r'\\newlabel\{main:end\}\{\{[^}]*\}\{(\d+)\}', aux).group(1))
    appendix = int(re.search(r'\\newlabel\{app:recipe\}\{\{A\}\{(\d+)\}', aux).group(1))
    assert body_end == 7, f'main text must end on page 7 (ends on {body_end})'
    assert appendix == refs_end + 1, 'appendix must start on the page after the references'
    log = (PAPER / 'neurips_2026.log').read_text()
    assert not re.search(r'Overfull|undefined|LaTeX Warning:', log), 'LaTeX layout or reference warnings'
    all_tex = '\n'.join(f.read_text() for f in PAPER.rglob('*.tex'))
    defined = set(re.findall(r'@\w+\{([^,]+),', (PAPER / 'references.bib').read_text()))
    cited = {key.strip() for group in re.findall(r'\\cite\w*\{([^}]+)\}', all_tex) for key in group.split(',')}
    assert cited <= defined, cited - defined
    import pymupdf
    with pymupdf.open(PAPER / 'neurips_2026.pdf') as pdf:
        pages = len(pdf)
        text = '\n'.join(p.get_text() for p in pdf)
    numbers = [pct(data['full_dev'][2]['wer']), pct(data['full_dev'][3]['wer']), pct(data['ladder'][0]['wer']),
               pct(data['ladder'][-1]['wer']), pct(data['cohere_final_dev1000'][1]['wer']), '8.41', '13.12', '20.10',
               pct(students[('m2s', 1)]['wer']), pct(students[('m24_rl2', 4)]['official']['wer']),
               pct(students[('m15s2_rl2', 4)]['official']['wer']), pct(data['official_tiny_full_dev']['4']['wer'])]
    if final_present:
        numbers.append(pct(data['full_dev'][4]['wer']))
    for number in numbers:
        assert number in text, f'Missing rendered result: {number}'
    report = {'state': 'verified', 'snapshot_utc': data['snapshot_utc'], 'full_pdf_pages': pages,
              'main_text_pages': body_end, 'main_pages_including_references': refs_end, 'appendix_start_page': appendix,
              'final_cohere_full_dev_present': final_present,
              'source_hashes_checked': len(checked), 'source_files_absent': absent, 'source_hashes_changed': changed,
              'full_dev_rows': len(data['full_dev']), 'cohere_run_rows': len(runs), 'ladder_rows': len(data['ladder']),
              'compact_full_dev_rows': len(compact), 'later_run_rows': len(rows('later_runs')), 'packages_timed': len(packages),
              'citation_keys_verified': len(cited), 'no_latex_overflow_or_reference_warnings': True,
              'scope': 'Frozen scores, aggregate diagnostics, source provenance and PDF layout; no new inference, Test score or significance claim'}
    (PAPER / 'evidence/updates_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
