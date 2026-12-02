"""Generate the book's data appendices from result files (no hand-typed numbers).

  appendix/appA_leaderboard.tex  full-Dev WER/CER and Track 2 TTFT-stable for every model evaluated on full Dev
  appendix/appB_etiology.tex     per-etiology WER and CER (160 ms) for the same models
  appendix/appC_runs.tex         index of every training run (p1_*) with its recipe and Dev-1000 results
  appendix/appD_soups.tex        index of every model soup (p8b_*)
  appendix/appE_synthetic.tex    synthetic-speech generation summaries (p1u_*)

Sources: results/fulldev_<id>[_r1|_r0]/summary.json, results/track2_latency_<id>[_r1|_r0]/latency.summary.json,
ada_mirror/results/{p1,p8b,p1u}_<id>/summary.json, slurm/queue/**/*.args (soup names).
"""
import glob
import json
import os
import re
from pathlib import Path

SP = Path(__file__).resolve().parent.parent
OUT = SP / 'book' / 'appendix'
OUT.mkdir(exist_ok=True)
MIR = SP / 'ada_mirror' / 'results'
ETI = [("Parkinson's Disease", 'PD'), ('ALS', 'ALS'), ('Stroke', 'ST'), ('Down Syndrome', 'DS'), ('Cerebral Palsy', 'CP')]


def tex(s):
    s = str(s)
    for a, b in (('\\', r'\textbackslash{}'), ('_', r'\_\allowbreak{}'), ('%', r'\%'), ('&', r'\&'), ('#', r'\#'), ('$', r'\$'),
                 ('{', r'\{'), ('}', r'\}'), ('~', r'\textasciitilde{}'), ('^', r'\textasciicircum{}')):
        s = s.replace(a, b)
    return s


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return None


# ---- names: training runs from run_dir, soups from queue entry file names ----
def run_name(args):
    rd = (args or {}).get('run_dir') or ''
    m = re.search(r'run_([a-z]+\d+[a-z]?)', rd)
    return m.group(1) if m else ''


SOUP_NAMES = {}
for f in glob.glob(str(SP / 'slurm' / 'queue' / '**' / '*.args'), recursive=True) + \
        glob.glob(str(SP / 'ada_mirror' / 'slurm' / 'queue' / '**' / '*.args'), recursive=True):
    txt = Path(f).read_text(errors='replace')
    if 'p8b_greedy_soup' not in txt:
        continue
    lines = [l.strip() for l in txt.splitlines()]
    try:
        cands = lines[lines.index('--candidates') + 1]
    except (ValueError, IndexError):
        continue
    toks = [t for t in Path(f).stem.split('_') if re.fullmatch(r'[a-z]\d+', t) and t != 'a00']
    if toks:
        SOUP_NAMES.setdefault(cands, toks[0])


def soup_name(args):
    return SOUP_NAMES.get((args or {}).get('candidates', ''), '')


def describe(job):
    if job.startswith('p8b_'):
        s = load(MIR / job / 'summary.json') or {}
        a = s.get('args', {})
        n = len((a.get('candidates') or '').split(',')) if a.get('candidates') else 0
        return soup_name(a) or 'soup', f'soup of {n} ({s.get("saved_model", "greedy") or "greedy"})', None
    s = load(MIR / f'p1_{job}' / 'summary.json') or {}
    a = s.get('args', {})
    lam = a.get('delay_penalty')
    return run_name(a) or job, (a.get('run_dir') or '').replace('results/run_', ''), lam


def soup_lambda(job):
    s = load(MIR / job / 'summary.json') or {}
    lams = set()
    for c in (s.get('args', {}).get('candidates') or '').split(','):
        a = (load(MIR / f'p1_{c}' / 'summary.json') or {}).get('args', {})
        if a.get('delay_penalty') is not None:
            lams.add(float(a['delay_penalty']))
    if not lams:
        return ''
    return '/'.join(f'{x:g}' for x in sorted(lams))


# ---- collect full-Dev results ----
rows = {}
for f in glob.glob(str(SP / 'results' / 'fulldev_*' / 'summary.json')):
    d = Path(f).parent.name[len('fulldev_'):]
    job, suf = (d[:-3], d[-3:]) if d.endswith(('_r1', '_r0')) else (d, '')
    s = load(f)
    if not s:
        continue
    for r in s.get('results', []):
        if r.get('head', 'rnnt') != 'rnnt':
            continue
        rows.setdefault(job, {})[r['chunk_ms']] = r
lat = {}
for job in rows:
    for suf, ms in (('', 560), ('_r1', 160), ('_r0', 80)):
        s = load(SP / 'results' / f'track2_latency_{job}{suf}' / 'latency.summary.json')
        if s and s.get('ttft_stable_sec', {}).get('median') is not None:
            lat.setdefault(job, {})[ms] = s['ttft_stable_sec']['median']

LABELS = {'large_all': 'large all-data model', 'large_mix50': 'large 50/50 model', 'large_v2': 'large v2', 'v3b': 'v3b'}


def fmt(x, nd=2):
    return '--' if x is None else f'{x:.{nd}f}'


def key160(job):
    return rows[job].get(160, {}).get('wer', 99.0)


lb = []
for job in sorted(rows, key=lambda j: (key160(j), rows[j].get(560, {}).get('wer', 99))):
    if job in LABELS:
        name, desc, lam = job, LABELS[job], None
    elif job.isdigit() or job.startswith('p8b_'):
        name, desc, lam = describe(job)
        if job.startswith('p8b_'):
            lam = soup_lambda(job)
    else:
        name, desc, lam = job, job, None
    r = rows[job]
    L = lat.get(job, {})
    lb.append((name, job, desc, lam, r, L))

with (OUT / 'appA_leaderboard.tex').open('w') as w:
    w.write('\\chapter{Full-Dev Leaderboard}\\label{app:leaderboard}\n')
    w.write('Every model that was evaluated on the full SAPC Dev set (47{,}929 utterances, greedy RNN-T decoding, true '
            'cache-aware streaming), sorted by \\WER{} at \\ms{160}. Generated automatically from '
            '\\code{results/fulldev_*/summary.json} and \\code{results/track2_latency_*/latency.summary.json}; '
            '``--'' means not evaluated. $\\lambda$ is the RNN-T delay penalty (for soups: the set of member penalties; 0 = no penalty). '
            'TTFT is the median TTFT-stable in the Track~2 harness.\n\n')
    w.write('{\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\begin{longtable}{@{}llp{2.9cm}>{\\raggedright\\arraybackslash}p{1.3cm}rrrrrrrrr@{}}\n\\toprule\n'
            '& & & & \\multicolumn{3}{c}{\\WER{} \\%} & \\multicolumn{3}{c}{\\CER{} \\%} & \\multicolumn{3}{c}{TTFT (s)}\\\\\n'
            '\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-13}\n'
            'Name & Job & Recipe & $\\lambda$ & 160 & 560 & 80 & 160 & 560 & 80 & 160 & 560 & 80\\\\\n\\midrule\n\\endhead\n')
    for name, job, desc, lam, r, L in lb:
        g = lambda ms, k: r.get(ms, {}).get(k)  # noqa: E731
        lamtxt = '' if lam in (None, '') else (f'{lam:g}' if isinstance(lam, float) else str(lam))
        w.write(' & '.join([tex(name), tex(job), tex(desc), tex(lamtxt),
                            fmt(g(160, 'wer')), fmt(g(560, 'wer')), fmt(g(80, 'wer')),
                            fmt(g(160, 'cer')), fmt(g(560, 'cer')), fmt(g(80, 'cer')),
                            fmt(L.get(160), 3), fmt(L.get(560), 3), fmt(L.get(80), 3)]) + '\\\\\n')
    w.write('\\bottomrule\n\\end{longtable}}\n')

# ---- per-etiology (160 ms; 560 ms when 160 is missing) ----
with (OUT / 'appB_etiology.tex').open('w') as w:
    w.write('\\chapter{Per-Etiology Full-Dev Results}\\label{app:etiology}\n')
    w.write('Per-etiology \\WER{} and \\CER{} on the full Dev set for every model in Appendix~\\ref{app:leaderboard}, at '
            '\\ms{160} (or \\ms{560} where the model has no \\ms{160} result, marked $^\\dagger$). CER per etiology was only '
            'stored from 2026-12-01 on; older models show ``--''. Macro is the unweighted mean of the five etiology WERs; '
            'gap is worst minus best.\n\n')
    w.write('{\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\begin{longtable}{@{}llrrrrrrrrrrrr@{}}\n\\toprule\n'
            '& & \\multicolumn{5}{c}{\\WER{} \\%} & & & \\multicolumn{5}{c}{\\CER{} \\%}\\\\\n'
            '\\cmidrule(lr){3-7}\\cmidrule(lr){10-14}\n'
            'Name & Job & ' + ' & '.join(a for _, a in ETI) + ' & Macro & Gap & ' + ' & '.join(a for _, a in ETI) + '\\\\\n\\midrule\n\\endhead\n')
    for name, job, desc, lam, r, L in lb:
        ms = 160 if 160 in r else 560
        rec = r.get(ms, {})
        we = rec.get('wer_by_etiology', {}) or {}
        ce = rec.get('cer_by_etiology', {}) or {}
        vals = [we.get(k) for k, _ in ETI]
        ok = [v for v in vals if v is not None]
        macro = sum(ok) / len(ok) if len(ok) == 5 else None
        gap = (max(ok) - min(ok)) if len(ok) == 5 else None
        nm = tex(name) + ('$^\\dagger$' if ms == 560 else '')
        w.write(' & '.join([nm, tex(job)] + [fmt(v) for v in vals] + [fmt(macro), fmt(gap)] +
                           [fmt(ce.get(k)) for k, _ in ETI]) + '\\\\\n')
    w.write('\\bottomrule\n\\end{longtable}}\n')

# ---- training run index ----
def d1k(s, ms, tag='after'):
    for r in (s or {}).get('results', []):
        if r.get('head') == 'rnnt' and r.get('chunk_ms') == ms and r.get('tag', 'after') == tag:
            return r.get('wer')
    return None


def mix_short(m):
    if not m:
        return ''
    parts = []
    for p in m.split(','):
        n, _, h = p.partition(':')
        n = n.replace('.jsonl', '').replace('train_', '').replace('_flac', '').replace('libri_train_clean_100', 'libri100')
        parts.append(f'{n}:{h}' if h else n)
    return ', '.join(parts)


runs = []
for f in glob.glob(str(MIR / 'p1_*' / 'summary.json')):
    job = Path(f).parent.name[3:]
    s = load(f)
    if not s or 'args' not in s:
        continue
    a = s['args']
    runs.append((int(job) if job.isdigit() else 0, job, run_name(a), a, s))
runs.sort()
with (OUT / 'appC_runs.tex').open('w') as w:
    w.write('\\chapter{Index of Training Runs}\\label{app:runs}\n')
    w.write(f'All {len(runs)} training runs (\\code{{p1_adapt}}) whose summaries were mirrored from the cluster, in job order. '
            'Dev-1000 is the 1{,}000-utterance Dev subset (raw weights, greedy RNN-T); full-Dev results are in '
            'Appendix~\\ref{app:leaderboard}. Mix lists the training manifests with their hours (0 = all rows). '
            'Generated from \\code{ada_mirror/results/p1_*/summary.json}.\n\n')
    w.write('{\\scriptsize\\setlength{\\tabcolsep}{2.5pt}\n\\begin{longtable}{@{}rlp{3.5cm}>{\\raggedright\\arraybackslash}p{3.7cm}rrlrrr@{}}\n\\toprule\n'
            'Job & Name & Run directory & Mix & Steps & LR & $\\lambda$ & \\multicolumn{3}{c}{\\devk{} \\WER{} (80/160/560)}\\\\\n'
            '\\midrule\n\\endhead\n')
    for _, job, name, a, s in runs:
        lam = a.get('delay_penalty')
        w.write(' & '.join([tex(job), tex(name), tex((a.get('run_dir') or '').replace('results/run_', '')),
                            tex(mix_short(a.get('mix'))), tex(a.get('steps', '')), tex(a.get('lr', '')),
                            '' if not lam else f'{float(lam):g}',
                            fmt(d1k(s, 80)), fmt(d1k(s, 160)), fmt(d1k(s, 560))]) + '\\\\\n')
    w.write('\\bottomrule\n\\end{longtable}}\n')

# ---- soups ----
soups = []
for f in glob.glob(str(MIR / 'p8b_*' / 'summary.json')):
    job = Path(f).parent.name
    s = load(f)
    if s:
        soups.append((int(job[4:]) if job[4:].isdigit() else 0, job, s))
soups.sort()
with (OUT / 'appD_soups.tex').open('w') as w:
    w.write('\\chapter{Index of Model Soups}\\label{app:soups}\n')
    w.write('Every weight-averaged model (\\code{p8b_greedy_soup}). Uniform = average of all candidates; greedy = '
            'members added one by one when they improve the selection half of Dev-1000. Dev-1000 WER at \\ms{160} for '
            'both soups and the best single member; ``saved'' is the soup written as \\code{model.nemo}.\n\n')
    w.write('{\\scriptsize\\setlength{\\tabcolsep}{3pt}\n\\begin{longtable}{@{}llp{4.6cm}>{\\raggedright\\arraybackslash}p{2.4cm}>{\\raggedright\\arraybackslash}p{1.3cm}rrr@{}}\n\\toprule\n'
            'Job & Name & Candidates & Greedy members & Saved & Uniform & Greedy & Best single\\\\\n\\midrule\n\\endhead\n')
    for _, job, s in soups:
        a = s.get('args', {})
        res = {(r.get('model'), r.get('chunk_ms')): r.get('wer') for r in s.get('results', []) if r.get('split') == 'dev1000'}
        best = next((v for (m, ms), v in res.items() if m and m.startswith('best_single') and ms == 160), None)
        w.write(' & '.join([tex(job), tex(soup_name(a)), tex((a.get('candidates') or '').replace(',', ', ')),
                            tex(', '.join(s.get('greedy_members') or [])), tex(s.get('saved_model') or ''),
                            fmt(res.get(('uniform_soup', 160))), fmt(res.get(('greedy_soup', 160))), fmt(best)]) + '\\\\\n')
    w.write('\\bottomrule\n\\end{longtable}}\n')

# ---- synthetic generation ----
with (OUT / 'appE_synthetic.tex').open('w') as w:
    w.write('\\chapter{Synthetic Speech Generation Summaries}\\label{app:synthetic}\n')
    w.write('One row per synthetic-speech generation job (\\code{p1u_synth_gen}); durations are the 10th / 50th / 90th '
            'percentiles in seconds of the real Train clips of that etiology and of the kept synthetic clips.\n\n')
    w.write('{\\small\\begin{longtable}{@{}lllrrrll@{}}\n\\toprule\n'
            'Job & Etiology & TTS model & Generated & Kept & Hours & Real p10/50/90 & Kept p10/50/90\\\\\n\\midrule\n\\endhead\n')
    for f in sorted(glob.glob(str(MIR / 'p1u_*' / 'summary.json'))):
        s = load(f)
        if not s or 'kept' not in s:
            continue
        a = s.get('args', {})
        j = lambda v: ' / '.join(f'{x:g}' for x in (v or []))  # noqa: E731
        w.write(' & '.join([tex(Path(f).parent.name), tex(a.get('etiology', '')), tex(Path(a.get('model_file', '')).name),
                            str(s.get('generated', '')), str(s.get('kept', '')), fmt(s.get('kept_hours'), 1),
                            j(s.get('real_p10_p50_p90')), j(s.get('kept_p10_p50_p90'))]) + '\\\\\n')
    w.write('\\bottomrule\n\\end{longtable}}\n')

print(json.dumps({'fulldev_models': len(lb), 'runs': len(runs), 'soups': len(soups), 'soup_names': len(SOUP_NAMES)}))
