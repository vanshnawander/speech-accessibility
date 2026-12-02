"""Build the local results website (site/index.html + site/runs/<run>.html) from:
  ada_mirror/results/p1_*/{args,summary}.json, curve.jsonl, align_log.jsonl   (pulled from Ada)
  ada_mirror/queue/started/*.args                                            (run descriptions)
  ada_mirror/squeue.txt                                                      (running jobs)
  results/fulldev_*/summary.json, results/track2_latency_*/latency.summary.json (desktop)
  ada_mirror/results/p2b_*/summary.json                                      (standard benchmarks)
  REPORT.md                                                                  (research log)
Run by tools/site_loop.sh after every sync; plain static HTML, no external requests.
"""
import datetime as dt
import html
import json
import re
from pathlib import Path

SP = Path(__file__).resolve().parents[1]
MIR = SP / 'ada_mirror'
RES = MIR / 'results'
OUT = SP / 'site'
ETI = [('Cerebral Palsy', 'CP'), ('Down Syndrome', 'DS'), ('Stroke', 'Stroke'), ('ALS', 'ALS'),
       ("Parkinson's Disease", 'PD')]
COLORS = ['#3b6fd9', '#d9653b', '#2e9e6b', '#9b59b6', '#c9a227', '#1fa2b8', '#d6457c', '#6b7a8f']
KNOWN_FULLDEV = {'81513': 'fulldev_v3b', '90503': 'fulldev_90503', '92970': 'fulldev_92970'}
KNOWN_LAT = {'90503': 'track2_latency_90503'}
BASE_DESC = {
    'nvidia/stt_en_fastconformer_hybrid_large_streaming_multi':
        'NVIDIA FastConformer-Hybrid large streaming multi-lookahead (114M, LibriSpeech/English pretraining)',
}
E = html.escape


def jload(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return default


def jlines(p):
    out = []
    try:
        for line in Path(p).read_text().splitlines():
            line = line.strip()
            if line.startswith('{'):
                try:
                    out.append(json.loads(line))
                except Exception:  # noqa: BLE001
                    pass
    except Exception:  # noqa: BLE001
        pass
    return out


def fmt(v, nd=2):
    return '—' if v is None else (f'{v:.{nd}f}' if isinstance(v, (int, float)) else E(str(v)))


def macro(by):
    vals = [by.get(k) for k, _ in ETI if by.get(k) is not None]
    return sum(vals) / len(vals) if len(vals) == 5 else None


def worst(by):
    vals = [(by.get(k), s) for k, s in ETI if by.get(k) is not None]
    return max(vals) if vals else (None, None)


# ---------------------------------------------------------------- data collection
def queue_descriptions():
    desc = {}
    for f in list((MIR / 'queue' / 'started').glob('*.args')) + list((MIR / 'queue').glob('*.args')):
        lines = f.read_text().splitlines()
        comment = ' '.join(l.lstrip('# ').strip() for l in lines if l.startswith('#') and not l.startswith('#wait_for'))
        run_dir = next((lines[i + 1] for i, l in enumerate(lines) if l == '--run-dir' and i + 1 < len(lines)), None)
        if run_dir:
            desc[run_dir] = {'queue_file': f.name, 'comment': comment}
    return desc


def running_jobs():
    txt = (MIR / 'squeue.txt').read_text() if (MIR / 'squeue.txt').exists() else ''
    return {l.split()[0] for l in txt.splitlines() if l.strip() and l.split()[0].isdigit()}


def fulldev(job):
    name = KNOWN_FULLDEV.get(job, f'fulldev_{job}')
    s = jload(SP / 'results' / name / 'summary.json')
    if not s:
        return None
    r = next((r for r in s.get('results', []) if r.get('head') == 'rnnt' and r.get('right_frames') == 6), None)
    return r


def collect_runs():
    desc = queue_descriptions()
    running = running_jobs()
    jobs = {}
    for a in RES.glob('p1_*/args.json'):
        job = a.parent.name[3:]
        args = jload(a, {})
        jobs[job] = {'job': job, 'args': args, 'summary': jload(a.parent / 'summary.json'),
                     'curve': jlines(a.parent / 'curve.jsonl'), 'align': jlines(a.parent / 'align_log.jsonl'),
                     'running': job in running}
    # Model soups (pilots/p8b_greedy_soup.py): one leaderboard entry each, scored on Dev-1000 by the soup job.
    for sdir in RES.glob('p8b_*'):
        s = jload(sdir / 'summary.json')
        if not s or not (s.get('saved_members') or s.get('greedy_members')):
            continue
        members = s.get('saved_members') or s['greedy_members']
        dev = [{**r, 'tag': 'after'} for r in s.get('results', []) if r.get('model') == s.get('saved_model', 'greedy_soup') and r.get('split') == 'dev1000']
        args = {**s.get('args', {}), 'run_dir': f'results/soup_{sdir.name}', 'soup_members': members,
                'base_model': f'{s.get("saved_model", "greedy_soup").split("_")[0]} soup of ' + '+'.join(members)}
        jobs[sdir.name] = {'job': sdir.name, 'args': args, 'running': False, 'curve': [], 'align': [],
                           'summary': {'finished': True, 'saved_weights': 'raw', 'results': dev, 'soup_trace': s.get('trace')}}
    runs = {}
    for job, j in jobs.items():
        key = (j['args'].get('run_dir') or f'results/p1_{job}').split('/')[-1]
        runs.setdefault(key, {'name': key, 'jobs': []})['jobs'].append(j)
    out = []
    for key, r in runs.items():
        r['jobs'].sort(key=lambda j: int(j['job']) if j['job'].isdigit() else 0)
        fin = [j for j in r['jobs'] if (j['summary'] or {}).get('finished')]
        last = r['jobs'][-1]
        r['final'] = fin[-1] if fin else None
        r['last'] = last
        r['args'] = last['args']
        r['running'] = any(j['running'] for j in r['jobs'])
        r['desc'] = desc.get(last['args'].get('run_dir') or '', {})
        curve = [c for j in r['jobs'] for c in j['curve']]
        r['curve'] = curve
        if r['final']:
            r['status'] = 'finished'
        elif r['running']:
            r['status'] = 'running'
        elif curve or last['summary']:
            r['status'] = 'stopped'
        else:
            r['status'] = 'failed at start'
        # Headline metrics: saved weights of the finished job, RNN-T, 560 ms and 160 ms.
        r['m6'] = r['m1'] = None
        if r['final']:
            s = r['final']['summary']
            tag = 'ema' if s.get('saved_weights') == 'ema' else 'after'
            for res in s.get('results', []):
                if res.get('tag') == tag and res.get('head') == 'rnnt' and res.get('left_frames') == 70:
                    if res.get('right_frames') == 6:
                        r['m6'] = res
                    if res.get('right_frames') == 1:
                        r['m1'] = res
            r['fulldev'] = fulldev(r['final']['job'])
        else:
            r['fulldev'] = None
        pts = [c for c in curve if c.get('head') == 'rnnt' and c.get('right_frames') == 1]
        ema = [c for c in pts if str(c.get('tag', '')).endswith('_ema')] or pts
        r['latest'] = max(ema, key=lambda c: c.get('step', 0)) if ema else None
        r['steps'] = r['args'].get('steps')
        out.append(r)
    return out


def describe_arch(args):
    base = str(args.get('base_model', ''))
    layers = 17 + len([x for x in str(args.get('grow_layers') or '').split(',') if x.strip()])
    mixer = 'chunked selective SSM (Mamba-2 style, from attention weights)' if args.get('mamba_mixer') else \
        'limited-context chunked self-attention (rel. pos., 8 heads, 70 left frames)'
    parts = [f'Encoder: {layers} FastConformer layers, d_model 512, mixer = {mixer}, causal depthwise conv k=9, '
             f'8× causal subsampling (80 ms frames)',
             'Decoders: RNN-T (1-layer LSTM prediction net 640, joint 640) + auxiliary CTC (weight '
             f'{args.get("ctc_weight", 0.3)}); evaluation uses greedy RNN-T',
             f'Base: {BASE_DESC.get(base, base)}']
    if args.get('phone_ctc_layer', -1) is not None and args.get('phone_ctc_layer', -1) >= 0:
        parts.append(f'Training-only phoneme CTC head on encoder layer {args["phone_ctc_layer"]} '
                     f'(weight {args.get("phone_ctc_weight")}), removed before saving')
    return parts


def key_changes(args):
    if args.get('soup_members'):
        return f'greedy weight soup of {len(args["soup_members"])} runs ({", ".join(args["soup_members"])})'
    ch = []
    if args.get('grow_layers'):
        ch.append(f'depth up-scaling ({args["grow_layers"]})')
    if args.get('mamba_mixer'):
        ch.append(f'Mamba-style mixer (align {args.get("mamba_align_steps")} steps)')
    if args.get('phone_ctc_layer', -1) not in (None, -1):
        ch.append(f'phoneme CTC L{args["phone_ctc_layer"]}×{args.get("phone_ctc_weight")}')
    if args.get('group_augment'):
        ch.append(f'group waveform aug: {args["group_augment"]}')
    if args.get('perturb_speed'):
        ch.append('speed perturbation (all)')
    if args.get('spec_aug_scale', 1.0) != 1.0:
        ch.append(f'SpecAugment ×{args["spec_aug_scale"]}')
    if args.get('dropout', -1) >= 0:
        ch.append(f'dropout {args["dropout"]}')
    if 'torgo' in str(args.get('mix', '')):
        ch.append('+TORGO')
    if args.get('lr') not in (None, 1e-4):
        ch.append(f'lr {args["lr"]}')
    return ', '.join(ch) or 'baseline recipe'


def base_label(args):
    if args.get('soup_members'):
        return 'weight average (no training)'
    b = str(args.get('base_model', ''))
    m = re.search(r'p1_(\d+)', b)
    return f'run of job {m.group(1)}' if m else (b.split('/')[-1] if b else '—')


# ---------------------------------------------------------------- SVG charts
def bar_chart(series, title, ymax=None, height=260):
    """series: [(label, {etiology: wer})] grouped by etiology."""
    if not series:
        return ''
    w, h, ml, mb, mt = 860, height, 40, 40, 28
    ymax = ymax or max(v for _, by in series for v in by.values() if v is not None) * 1.12
    gw = (w - ml - 10) / len(ETI)
    bw = min(18, (gw - 16) / len(series))
    s = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{E(title)}">',
         f'<text x="{ml}" y="16" class="ct">{E(title)}</text>']
    for t in range(0, int(ymax) + 1, 5):
        y = h - mb - (h - mb - mt) * t / ymax
        s.append(f'<line x1="{ml}" x2="{w - 10}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                 f'<text x="{ml - 6}" y="{y + 4:.1f}" class="ax" text-anchor="end">{t}</text>')
    for gi, (key, short) in enumerate(ETI):
        x0 = ml + gi * gw + (gw - bw * len(series)) / 2
        for si, (label, by) in enumerate(series):
            v = by.get(key)
            if v is None:
                continue
            bh = (h - mb - mt) * v / ymax
            x = x0 + si * bw
            s.append(f'<rect x="{x:.1f}" y="{h - mb - bh:.1f}" width="{bw - 2:.1f}" height="{bh:.1f}" '
                     f'fill="{COLORS[si % len(COLORS)]}"><title>{E(label)} · {short}: {v:.2f}</title></rect>')
        s.append(f'<text x="{ml + gi * gw + gw / 2:.1f}" y="{h - mb + 18}" class="ax" text-anchor="middle">{short}</text>')
    s.append('</svg>')
    legend = ''.join(f'<span class="lg"><i style="background:{COLORS[i % len(COLORS)]}"></i>{E(l)}</span>'
                     for i, (l, _) in enumerate(series))
    return ''.join(s) + f'<div class="legend">{legend}</div>'


def line_chart(lines, title, ref=None, height=240, xlabel='training step'):
    """lines: [(label, [(step, wer)])]."""
    pts = [p for _, ps in lines for p in ps]
    if not pts:
        return ''
    w, h, ml, mb, mt = 860, height, 44, 30, 28
    xmax = max(p[0] for p in pts) or 1
    ys = [p[1] for p in pts] + ([ref] if ref else [])
    ymin, ymax = min(ys) - 0.3, max(ys) + 0.3
    X = lambda x: ml + (w - ml - 10) * x / xmax  # noqa: E731
    Y = lambda y: mt + (h - mb - mt) * (ymax - y) / (ymax - ymin)  # noqa: E731
    s = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="{E(title)}">',
         f'<text x="{ml}" y="16" class="ct">{E(title)}</text>']
    span = ymax - ymin
    step = next(s_ for s_ in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10) if span / s_ <= 7)
    import math
    t = math.ceil(ymin / step) * step
    while t < ymax:
        lab = f'{t:.2f}'.rstrip('0').rstrip('.') if step < 1 else f'{t:.0f}'
        s.append(f'<line x1="{ml}" x2="{w - 10}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="grid"/>'
                 f'<text x="{ml - 6}" y="{Y(t) + 4:.1f}" class="ax" text-anchor="end">{lab}</text>')
        t += step
    if ref:
        s.append(f'<line x1="{ml}" x2="{w - 10}" y1="{Y(ref):.1f}" y2="{Y(ref):.1f}" class="ref"/>'
                 f'<text x="{w - 12}" y="{Y(ref) - 4:.1f}" class="ax" text-anchor="end">best so far {ref:.2f}</text>')
    for i, (label, ps) in enumerate(lines):
        ps = sorted(ps)
        if not ps:
            continue
        d = ' '.join(f'{"M" if k == 0 else "L"}{X(x):.1f},{Y(y):.1f}' for k, (x, y) in enumerate(ps))
        c = COLORS[i % len(COLORS)]
        s.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2"/>')
        s += [f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3" fill="{c}"><title>{E(label)} step {x}: {y:.2f}</title></circle>'
              for x, y in ps]
    for k in range(0, 6):
        xv = xmax * k / 5
        s.append(f'<text x="{X(xv):.1f}" y="{h - mb + 14}" class="ax" text-anchor="middle">{int(xv):,}</text>')
    s.append(f'<text x="{w - 10}" y="{h - 2}" class="ax" text-anchor="end">{E(xlabel)}</text></svg>')
    legend = ''.join(f'<span class="lg"><i style="background:{COLORS[i % len(COLORS)]}"></i>{E(l)}</span>'
                     for i, (l, _) in enumerate(lines))
    return ''.join(s) + f'<div class="legend">{legend}</div>'


# ---------------------------------------------------------------- page pieces
CSS = """
:root{--bg:#f7f7f5;--fg:#1d1f23;--muted:#5f6570;--card:#fff;--line:#e3e3df;--acc:#3b6fd9;--good:#1f8a5b;--bad:#c0392b;--warn:#b7791f}
@media (prefers-color-scheme:dark){:root{--bg:#15171b;--fg:#e8e8e6;--muted:#9aa0aa;--card:#1d2026;--line:#2c3038;--acc:#7aa2f7;--good:#4cc38a;--bad:#ef6b5b;--warn:#e0a84a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{padding:28px 24px 8px;max-width:1200px;margin:auto}h1{margin:0 0 4px;font-size:26px}h2{margin:34px 0 10px;font-size:20px}h3{font-size:16px;margin:20px 0 6px}
nav{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);z-index:5}nav div{max-width:1200px;margin:auto;padding:8px 24px;display:flex;gap:16px;flex-wrap:wrap}
nav a{color:var(--muted);text-decoration:none;font-size:14px}nav a:hover{color:var(--acc)}
main{max-width:1200px;margin:auto;padding:0 24px 60px}.muted{color:var(--muted)}a{color:var(--acc)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:14px 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}.card b{display:block;font-size:24px}.card span{color:var(--muted);font-size:13px}
.tw{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:10px}
table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{padding:7px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{position:sticky;top:0;background:var(--card);font-weight:600;white-space:nowrap}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr:last-child td{border-bottom:0}.best{color:var(--good);font-weight:700}.pill{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;border:1px solid var(--line)}
.finished{color:var(--good)}.running{color:var(--acc)}.stopped{color:var(--warn)}.failed{color:var(--bad)}
.chart{width:100%;height:auto;background:var(--card);border:1px solid var(--line);border-radius:10px;margin-top:8px}
.chart .grid{stroke:var(--line)}.chart .ref{stroke:var(--good);stroke-dasharray:5 4}.chart .ax{fill:var(--muted);font-size:11px}.chart .ct{fill:var(--fg);font-size:13px;font-weight:600}
.legend{display:flex;flex-wrap:wrap;gap:12px;margin:6px 2px 0;font-size:12.5px;color:var(--muted)}.lg i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}
.prose{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:6px 18px}.prose table{font-size:12.5px}
details{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 14px;margin:8px 0}summary{cursor:pointer;font-weight:600}
code{background:rgba(127,127,127,.12);padding:1px 4px;border-radius:4px;font-size:12.5px}
"""


def page(title, body, refresh=True):
    meta = '<meta http-equiv="refresh" content="300">' if refresh else ''
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'{meta}<title>{E(title)}</title><style>{CSS}</style></head><body>{body}</body></html>')


def eti_cells(by, best=None):
    cells = []
    for k, _ in ETI:
        v = (by or {}).get(k)
        cls = ' best' if best and v is not None and best.get(k) is not None and abs(v - best[k]) < 1e-9 else ''
        cells.append(f'<td class="n{cls}">{fmt(v)}</td>')
    return ''.join(cells)


def run_link(r):
    return f'<a href="runs/{E(r["name"])}.html">{E(r["name"])}</a>'


def leaderboard(runs):
    fin = [r for r in runs if r['m6']]
    fin.sort(key=lambda r: r['m6']['wer'])
    best = {k: min((r['m6'].get('wer_by_etiology', {}).get(k) for r in fin
                    if r['m6'].get('wer_by_etiology', {}).get(k) is not None), default=None) for k, _ in ETI}
    rows = []
    for r in fin:
        m6, m1, fd = r['m6'], r['m1'], r['fulldev']
        by = m6.get('wer_by_etiology', {})
        mac, (wv, ws) = macro(by), worst(by)
        fdtxt = fmt(fd['wer']) if fd else '<span class="muted">pending</span>'
        rows.append(f'<tr><td>{run_link(r)} <span class="muted">job {E(r["final"]["job"])}</span>'
                    f'<div class="muted">{E(key_changes(r["args"]))} · from {E(base_label(r["args"]))}</div></td>'
                    f'<td class="n">{fmt(m6["wer"])}</td><td class="n">{fmt(m6.get("cer"))}</td>'
                    f'<td class="n">{fmt(m1["wer"]) if m1 else "—"}</td>{eti_cells(by, best)}<td class="n">{fmt(mac)}</td>'
                    f'<td class="n">{E(ws or "—")} {fmt(wv)}</td><td class="n">{fdtxt}</td></tr>')
    head = ('<tr><th>Run</th><th class="n">WER 560ms</th><th class="n">CER</th><th class="n">WER 160ms</th>'
            + ''.join(f'<th class="n">{s}</th>' for _, s in ETI) + '<th class="n">Macro</th><th class="n">Worst</th><th class="n">Full Dev</th></tr>')
    return f'<div class="tw"><table>{head}{"".join(rows)}</table></div>'


def fulldev_table(runs):
    rows = []
    for r in runs:
        fd = r.get('fulldev')
        if fd:
            rows.append((fd['wer'], r, fd))
    for name, label in (('fulldev_large_v2', 'large_v2 (earlier, desktop)'), ('fulldev_large_all', 'large_all (earlier)'),
                        ('fulldev_large_mix50', 'large_mix50 (earlier)')):
        s = jload(SP / 'results' / name / 'summary.json')
        if s:
            fd = next((x for x in s.get('results', []) if x.get('head') == 'rnnt' and x.get('right_frames') == 6), None)
            if fd:
                rows.append((fd['wer'], {'name': label, 'args': {}}, fd))
    rows.sort(key=lambda x: x[0])
    best = {k: min((fd.get('wer_by_etiology', {}).get(k) for _, _, fd in rows if fd.get('wer_by_etiology', {}).get(k) is not None),
                   default=None) for k, _ in ETI}
    out = []
    for _, r, fd in rows:
        by = fd.get('wer_by_etiology', {})
        name = run_link(r) if 'jobs' in r else E(r['name'])
        out.append(f'<tr><td>{name}</td><td class="n">{fmt(fd["wer"])}</td><td class="n">{fmt(fd.get("cer"))}</td>'
                   f'{eti_cells(by, best)}<td class="n">{fmt(macro(by))}</td><td class="n">{fmt(worst(by)[0])}</td>'
                   f'<td class="n">{fmt((worst(by)[0] or 0) / min(v for v in by.values()) if by else None)}</td></tr>')
    head = ('<tr><th>Model</th><th class="n">WER</th><th class="n">CER</th>' + ''.join(f'<th class="n">{s}</th>' for _, s in ETI)
            + '<th class="n">Macro</th><th class="n">Worst</th><th class="n">Worst/best</th></tr>')
    return f'<div class="tw"><table>{head}{"".join(out)}</table></div>', rows


def active_table(runs):
    ids = [int(j['job']) for r in runs if r['status'] == 'running' for j in r['jobs'] if j['job'].isdigit()]
    recent = (min(ids) - 1500) if ids else 0
    act = [r for r in runs if r['status'] == 'running' or (r['status'] in ('stopped', 'failed at start') and r['latest']
           and r['last']['job'].isdigit() and int(r['last']['job']) >= recent)]
    act.sort(key=lambda r: r['name'])
    rows = []
    for r in act:
        lt = r['latest']
        by = (lt or {}).get('wer_by_etiology', {})
        prog = f'{lt["step"]:,} / {r["steps"]:,}' if lt and r['steps'] else '—'
        rows.append(f'<tr><td>{run_link(r)} <span class="muted">job {E(r["last"]["job"])}</span>'
                    f'<div class="muted">{E(r["desc"].get("comment") or key_changes(r["args"]))}</div></td>'
                    f'<td><span class="pill {r["status"].split()[0]}">{E(r["status"])}</span></td><td class="n">{prog}</td>'
                    f'<td class="n">{fmt(lt["wer"]) if lt else "—"}</td>{eti_cells(by)}</tr>')
    head = ('<tr><th>Run</th><th>Status</th><th class="n">Step</th><th class="n">Latest WER (160 ms, EMA)</th>'
            + ''.join(f'<th class="n">{s}</th>' for _, s in ETI) + '</tr>')
    return f'<div class="tw"><table>{head}{"".join(rows)}</table></div>' if rows else '<p class="muted">No runs in progress.</p>', act


def benchmarks_table():
    rows = []
    for f in sorted(RES.glob('p2b_*/summary.json')):
        rows += jload(f, {}).get('results', [])
    if not rows:
        return '<p class="muted">No benchmark results yet.</p>'
    sets = []
    for r in rows:
        if r['set'] not in sets:
            sets.append(r['set'])
    models = []
    for r in rows:
        if r['model'] not in models:
            models.append(r['model'])
    cell = {(r['model'], r['set']): r for r in rows}
    head = '<tr><th>Model</th>' + ''.join(f'<th class="n">{E(s.replace("libri_test_", "LS ").replace("_", " "))}</th>' for s in sets) + '</tr>'
    body = ''
    for m in models:
        body += f'<tr><td>{E(m)}</td>' + ''.join(f'<td class="n">{fmt(cell[(m, s)]["wer_whisper_norm"]) if (m, s) in cell else "—"}</td>' for s in sets) + '</tr>'
    return f'<div class="tw"><table>{head}{body}</table></div>'


def latency_table():
    rows = []
    for d in sorted((SP / 'results').glob('track2_latency_*')):
        s = jload(d / 'latency.summary.json')
        if not s:
            continue
        ms = '160 ms' if d.name.endswith('_r1') else '80 ms' if d.name.endswith('_r0') else '560 ms'
        rows.append(f'<tr><td>{E(d.name.replace("track2_latency_", "").replace("_r1", "").replace("_r0", ""))}</td><td>{ms}</td>'
                    f'<td class="n">{s["ttft_stable_sec"]["count"]}</td>'
                    + ''.join(f'<td class="n">{fmt(s[k]["median"], 3)}</td><td class="n">{fmt(s[k]["p90"], 3)}</td>'
                              for k in ('ttft_stable_sec', 'ttft_sec', 'ttlt_sec')) + '</tr>')
    head = ('<tr><th>Model</th><th>Chunk</th><th class="n">Utts</th><th class="n">TTFT-stable median</th><th class="n">p90</th>'
            '<th class="n">TTFT median</th><th class="n">p90</th><th class="n">TTLT median</th><th class="n">p90</th></tr>')
    return f'<div class="tw"><table>{head}{"".join(rows)}</table></div>'


READING = """
<h3>Goal and evaluation protocol</h3>
<p>A CPU-streaming English ASR model for dysarthric speech (Speech Accessibility Project, SAPC), targeting
<b>full-Dev WER below 10%</b> with similar WER across the five etiologies (cerebral palsy, Down syndrome, stroke, ALS,
Parkinson's disease). All numbers are <b>greedy decoding</b> (no beam search, no language model).
<b>Dev-1000</b> is a fixed 1,000-utterance Dev subset used during training (it reads ~2.3 points lower than the
full Dev); <b>full Dev</b> is all 47,929 Dev recordings (107 h), scored on the desktop CPU. SAPC text normalisation,
minimum over the reference variants. "560 ms" and "160 ms" are the cache-aware streaming chunk settings
(right context 6 or 1 encoder frames of 80 ms, 70 left frames). Each training run evaluates its raw and EMA weights
and saves whichever is better on Dev-1000 at the first trained context.</p>
<h3>Model architecture</h3>
<ul>
<li><b>Front end:</b> 80-dim log-mel, 25 ms window / 10 ms hop, no per-utterance normalisation (streaming-safe), dither off at test.</li>
<li><b>Encoder:</b> FastConformer, 17 layers, d_model 512, 8 heads, FF expansion 4, depthwise-striding 8× causal subsampling
(80 ms frames), causal depthwise convolution (kernel 9, layer norm), relative-position self-attention with
<code>chunked_limited</code> context: 70 frames (5.6 s) of left context, chunk = right context + 1 frame. Cache-aware streaming
keeps the last 70 frames of each layer's attention input and the convolution state between chunks, so streaming equals
offline masked decoding (checked on every run: "streaming parity").</li>
<li><b>Decoders:</b> RNN-T (LSTM prediction network 640, joint 640) and an auxiliary CTC head (loss weight 0.3); vocabulary
1,024 SentencePiece tokens + digits 0–9 + blank (1,041).</li>
<li><b>Training:</b> multi-lookahead (one of 160/560 ms per step), AdamW + cosine schedule, EMA of weights (0.9995),
Lhotse duration-bucketed batches (60 s of audio, ×6 accumulation), fp32 on GTX 1080 Ti, 1 GPU per run, runs chained
across Slurm jobs with checkpoints on Hugging Face (models only).</li>
<li><b>Data mix:</b> SAPC Train (604.6 h after duration filtering) + LibriSpeech train-clean-100 (100 h, typical speech),
sampled per group by audio-hours share (CP 32, DS 26, ALS 13, stroke 12, PD 10, typical 7), i.e. CP and DS oversampled ~2×.</li>
</ul>
<h3>Variants explored</h3>
<ul>
<li><b>Depth up-scaling (grow24):</b> copies of encoder layers 2,4,…,14 inserted after themselves (17 → 24 layers, 153M encoder),
then fine-tuned; CPU cost 38 → 50 ms per 560 ms chunk.</li>
<li><b>Mamba-style mixer:</b> each attention block replaced by a chunked selective state-space mixer (Mamba-2/SSD form)
initialised from its own Q/K/V/O (C←Q, B←K, x←V), aligned layer-by-layer to the attention outputs, then fine-tuned;
fixed-size state instead of a 70-frame cache.</li>
<li><b>Phoneme CTC:</b> auxiliary 39-phoneme CTC loss on encoder layer 8 (CMUdict/g2p lexicon), training only.</li>
<li><b>Group augmentation:</b> speed 0.85–1.15 / volume 0.5–1.6 perturbation of CP, DS and stroke utterances only (40% kept original).</li>
<li><b>Earlier:</b> TORGO dysarthric data, global speed perturbation, SpecAugment/dropout strength, learning-rate, CTC weight,
blank penalty (ruled out), LM rescoring with beam search (out of scope: greedy only).</li>
</ul>
<h3>Additional tests</h3>
<ul>
<li><b>Fit gap:</b> WER on held-out utterances of training speakers vs Dev speakers (memorisation vs generalisation).</li>
<li><b>Overfit test:</b> a model can fit a small set (13.7 → 5.6 WER in 600 steps): the pipeline has no bug.</li>
<li><b>Standard benchmarks:</b> LibriSpeech and Open ASR Leaderboard sets, Whisper-normalised WER, streaming 560 ms.</li>
<li><b>Track 2 latency:</b> competition Docker image and harness on the desktop CPU (4 cores), real-time 100 ms chunks,
official TTFT / TTFT-stable / TTLT on a 114-utterance subset built with the official streaming-subset scripts.</li>
</ul>
"""


def run_page(r, strategy=''):
    a = r['args']
    sec = [f'<header><p><a href="../index.html">← all models</a></p>'
           f'<p class="muted">{E(r["desc"].get("comment") or key_changes(a))}</p></header><main>']
    if strategy:
        sec.append('<h2>Training strategy, explained</h2><div class="viz doc" style="max-width:1000px">' + strategy + '</div>'
                   '<p class="muted">The ideas behind these settings: <a href="../learn_training.html">chapter 8</a>; the techniques: <a href="../learn_methods.html">chapter 9</a>; '
                   'where this model sits in the family: <a href="../learn_models.html">chapter 10</a>.</p>')
    sec.append('<h2>Architecture</h2><ul>' + ''.join(f'<li>{E(x)}</li>' for x in describe_arch(a)) + '</ul>')
    sec.append(f'<h2>Status</h2><p><span class="pill {r["status"].split()[0]}">{E(r["status"])}</span> · jobs: '
               + ', '.join(E(j['job']) for j in r['jobs']) + (f' · queue file <code>{E(r["desc"]["queue_file"])}</code>' if r['desc'].get('queue_file') else '') + '</p>')
    if r['final']:
        s = r['final']['summary']
        rows = ''.join(f'<tr><td>{E(str(x.get("tag")))}</td><td>{E(str(x.get("head")))}</td><td class="n">{x.get("chunk_ms", "—")}</td>'
                       f'<td class="n">{fmt(x.get("wer"))}</td><td class="n">{fmt(x.get("cer"))}</td>{eti_cells(x.get("wer_by_etiology"))}</tr>'
                       for x in s.get('results', []))
        mamba_note = ' "aligned" = Mamba mixers after stage-1 alignment, before fine-tuning.' if a.get('mamba_mixer') else ''
        sec.append('<h2>Dev-1000 results (all evaluated weights)</h2><p class="muted">"after" = raw weights, "ema" = averaged weights; saved: '
                   f'<b>{E(str(s.get("saved_weights")))}</b>.{mamba_note}</p>'
                   '<div class="tw"><table><tr><th>Weights</th><th>Head</th><th class="n">Chunk ms</th><th class="n">WER</th><th class="n">CER</th>'
                   + ''.join(f'<th class="n">{x}</th>' for _, x in ETI) + f'</tr>{rows}</table></div>')
        if s.get('streaming_parity'):
            pr = ''.join(f'<tr><td>{E(p["head"])}</td><td class="n">{p["right_frames"]}</td><td class="n">{p.get("identical")}/{p.get("n")}</td>'
                         f'<td class="n">{fmt(p.get("wer_offline_mask"))}</td><td class="n">{fmt(p.get("wer_streaming"))}</td>'
                         f'<td class="n">{fmt(p.get("gpu_chunk_ms_p50"), 1)}</td></tr>' for p in s['streaming_parity'] if 'n' in p)
            sec.append('<h3>Streaming parity (true cache-aware streaming vs offline masked)</h3><div class="tw"><table><tr><th>Head</th>'
                       '<th class="n">Right frames</th><th class="n">Identical</th><th class="n">WER offline</th><th class="n">WER streaming</th>'
                       f'<th class="n">GPU ms/chunk</th></tr>{pr}</table></div>')
    if r['fulldev']:
        fd = r['fulldev']
        sec.append('<h2>Full Dev (47,929 utterances)</h2><div class="tw"><table><tr><th class="n">WER</th><th class="n">CER</th>'
                   + ''.join(f'<th class="n">{x}</th>' for _, x in ETI) + f'</tr><tr><td class="n">{fmt(fd["wer"])}</td>'
                   f'<td class="n">{fmt(fd.get("cer"))}</td>{eti_cells(fd.get("wer_by_etiology"))}</tr></table></div>')
    if r['final']:
        job = r['final']['job']
        lat = jload(SP / 'results' / KNOWN_LAT.get(job, f'track2_latency_{job}') / 'latency.summary.json')
        hf = f'https://huggingface.co/vanshnawander/sapc2-streaming-asr-models/blob/main/results/p1_{job}/model.nemo'
        latxt = (f'TTFT-stable median <b>{lat["ttft_stable_sec"]["median"]:.2f} s</b> (p90 {lat["ttft_stable_sec"]["p90"]:.2f}), '
                 f'TTFT median {lat["ttft_sec"]["median"]:.2f} s, TTLT median {lat["ttlt_sec"]["median"]:.3f} s (Track 2 harness, 4 CPUs, 560 ms)'
                 if lat else 'Track 2 latency: pending in the desktop evaluation queue')
        sec.append(f'<h2>Deployment</h2><p>{latxt}</p><p>Model file (public, model only): <a href="{hf}" target="_blank" rel="noopener">'
                   f'results/p1_{job}/model.nemo</a> · Track 2 interface: <a href="../code/submission__nemo_track2__model.py.html">model.py</a> · '
                   f'training code: <a href="../code/pilots__p1_adapt.py.html">p1_adapt.py</a></p>')
    curve = [c for c in r['curve'] if c.get('head') == 'rnnt']
    if curve:
        raw = [(c['step'], c['wer']) for c in curve if not str(c.get('tag')).endswith('_ema') and c.get('right_frames') == 1]
        ema = [(c['step'], c['wer']) for c in curve if str(c.get('tag')).endswith('_ema') and c.get('right_frames') == 1]
        sec.append('<h2>Learning curve</h2>' + line_chart([('raw', raw), ('EMA', ema)], 'Dev-1000 WER, RNN-T 160 ms'))
    if r['jobs'][-1]['align']:
        al = [(x['align_step'], x['rel_mse_mean']) for x in r['jobs'][-1]['align']]
        sec.append('<h3>Mixer alignment (stage 1)</h3>' + line_chart([('relative MSE', al)], 'mean relative MSE to attention output'))
    s = (r['final'] or r['last'])['summary'] or {}
    if s.get('mix'):
        sec.append('<h2>Training data</h2><pre>' + E(json.dumps(s['mix'], indent=1)) + '</pre>')
    args_rows = ''.join(f'<tr><td><code>{E(k)}</code></td><td>{E(str(v))}</td></tr>' for k, v in sorted(a.items()))
    sec.append(f'<h2>All parameters</h2><details><summary>{len(a)} arguments</summary><div class="tw"><table>{args_rows}</table></div></details>')
    import site_pages
    body = ''.join(sec).replace('<header><p><a href="../index.html">← all models</a></p>', '<header><p><a href="../leaderboard.html">← leaderboard</a> · <a href="../experiments.html">experiments</a></p>', 1)
    body = body.split('</header><main>', 1)
    head, rest = body[0] + '</header>', body[1] if len(body) > 1 else ''
    return site_pages.shell('', r['name'], head.replace('<header>', '<div>').replace('</header>', '</div>') + rest.replace('</main>', ''), prefix='../', h1=False)


def main():
    import site_pages
    runs = collect_runs()
    OUT.mkdir(exist_ok=True)
    (OUT / 'runs').mkdir(exist_ok=True)
    import site_learn
    import site_models
    lin = site_models.lineage(runs)
    by = {r['name']: r for r in runs}
    for r in runs:
        try:
            strategy = f'<style>{site_learn.CSS}</style>' + site_models.explain_strategy(r, lin, by, prefix='../')
        except Exception as exc:  # noqa: BLE001 - a run page must never break the site build
            strategy = f'<p class="muted">strategy explanation unavailable: {E(str(exc))}</p>'
        (OUT / 'runs' / f'{r["name"]}.html').write_text(run_page(r, strategy))
    site_pages.build(runs)
    fin = [r for r in runs if r['m6']]
    print(json.dumps({'runs': len(runs), 'finished': len(fin), 'fulldev': len([r for r in runs if r.get('fulldev')])}))


if __name__ == '__main__':
    main()
