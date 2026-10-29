"""Check the built manuscript against the frozen evidence ledger.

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
    data = json.loads((PAPER / 'evidence/updates_20261023.json').read_text())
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
    for row, record in zip(rows('chunking'), data['cohere_chunking'], strict=True):
        assert row == [str(record['window_seconds']), pct(record['wer']), pct(record['cer'])]
    for row, record in zip(rows('cpu_tiny'), data['cpu_dev300'], strict=True):
        assert row == [str(record['beams']), pct(record['wer']), pct(record['cer']), f"{record['wall_seconds']:.1f}"]
        assert record['recordings'] == 300
    analyses = data['analyses']
    cohere_key = 'cohere_final_full' if 'cohere_final_full' in analyses else 'cohere_start_full'
    cohere, tiny = analyses[cohere_key], analyses['tiny_full']
    for a in (cohere, tiny):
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

    aux = (PAPER / 'neurips_2026.aux').read_text()
    assert re.search(r'\\newlabel\{main:end\}\{\{[^}]*\}\{7\}', aux), 'main paper must end on page 7'
    assert re.search(r'\\newlabel\{app:recipe\}\{\{A\}\{8\}', aux), 'appendix must start on page 8'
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
               pct(data['ladder'][-1]['wer']), pct(data['cohere_final_dev1000'][1]['wer']), '8.41', '13.12', '20.10']
    if final_present:
        numbers.append(pct(data['full_dev'][4]['wer']))
    for number in numbers:
        assert number in text, f'Missing rendered result: {number}'
    report = {'state': 'verified', 'snapshot_utc': data['snapshot_utc'], 'full_pdf_pages': pages,
              'main_pages_including_references': 7, 'appendix_start_page': 8,
              'final_cohere_full_dev_present': final_present,
              'source_hashes_checked': len(checked), 'source_files_absent': absent, 'source_hashes_changed': changed,
              'full_dev_rows': len(data['full_dev']), 'cohere_run_rows': len(runs), 'ladder_rows': len(data['ladder']),
              'citation_keys_verified': len(cited), 'no_latex_overflow_or_reference_warnings': True,
              'scope': 'Frozen scores, aggregate diagnostics, source provenance and PDF layout; no new inference, Test score or significance claim'}
    (PAPER / 'evidence/updates_verification_20261023.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
