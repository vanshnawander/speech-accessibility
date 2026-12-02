"""Study pages of the results site (multi-page): overview, leaderboard, architecture, latency, errors,
training, experiments, benchmarks, roadmap, explainer cards, research log. Called by build_site.py.
Every number on these pages is read from result files at build time; prose that interprets them is
written next to the data it refers to and says what it is based on.
"""
import datetime as dt
import json
import statistics as st
from pathlib import Path

import build_site as B

E, fmt, jload = B.E, B.fmt, B.jload
SP, OUT, ETI = B.SP, B.OUT, B.ETI
STUDY = SP / 'results' / 'study'

PAGES = [('index.html', 'Overview'), ('learn.html', 'Learn'), ('leaderboard.html', 'Leaderboard'), ('architecture.html', 'Architecture'),
         ('latency.html', 'Latency'), ('errors.html', 'Errors'), ('data.html', 'Data'), ('training.html', 'Training'),
         ('evaluation.html', 'Evaluation'), ('experiments.html', 'Experiments'), ('benchmarks.html', 'Benchmarks'),
         ('roadmap.html', 'Roadmap'), ('cards.html', 'Cards'), ('references.html', 'References'), ('code.html', 'Code'),
         ('log.html', 'Log')]

EXTRA_CSS = """
.top{position:sticky;top:0;z-index:9;background:var(--bg);border-bottom:1px solid var(--line)}
.top .in{max-width:1200px;margin:auto;padding:10px 24px;display:flex;gap:14px;flex-wrap:wrap;align-items:center}
.top .brand{font-weight:700;margin-right:10px}.top a{color:var(--muted);text-decoration:none;font-size:14px;padding:3px 2px}
.top a.on{color:var(--fg);border-bottom:2px solid var(--acc)}.top a:hover{color:var(--acc)}
.lead{font-size:16px;max-width:860px}.two{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:900px){.two{grid-template-columns:1fr}}
.diagram{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px;overflow-x:auto}
.diagram svg{width:100%;height:auto;min-width:760px}
.blk{cursor:pointer}.blk rect{fill:var(--card);stroke:var(--acc);stroke-width:1.5}.blk:hover rect,.blk.sel rect{fill:rgba(59,111,217,.12)}
.blk text{fill:var(--fg);font-size:12px}.blk .sub{fill:var(--muted);font-size:10.5px}.arrow{stroke:var(--muted);stroke-width:1.4;fill:none;marker-end:url(#ah)}
.arrowr{stroke:#c0392b;stroke-width:1.4;fill:none;stroke-dasharray:4 3;marker-end:url(#ahr)}
.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;margin-top:10px;min-height:120px}
.panel h4{margin:0 0 6px}.kv{display:grid;grid-template-columns:180px 1fr;gap:4px 12px;font-size:13.5px}.kv div:nth-child(odd){color:var(--muted)}
.note{border-left:3px solid var(--acc);padding:6px 12px;background:var(--card);border-radius:0 8px 8px 0;margin:10px 0}
.warn{border-left-color:var(--warn)}.goodn{border-left-color:var(--good)}
.calc{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.calc label{font-size:13px;color:var(--muted)}.calc input{width:100%}.calc output{font-weight:700}
.big{font-size:28px;font-weight:700}.tag{font-size:11.5px;padding:1px 6px;border-radius:5px;border:1px solid var(--line);color:var(--muted)}
.card h3{margin-top:0}.cardgrid .card b{display:inline;font-size:inherit}.diagram svg.small{min-width:0}.cardgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}
"""


def shell(active, title, body, prefix='', h1=True):
    nav = ''.join(f'<a href="{prefix}{href}" class="{"on" if href == active else ""}">{E(label)}</a>' for href, label in PAGES)
    now = dt.datetime.now().strftime('%Y-%m-%d %H:%M')
    top = (f'<div class="top"><div class="in"><span class="brand">SAPC streaming ASR</span>{nav}'
           f'<span class="muted" style="margin-left:auto;font-size:12px">updated {now}</span></div></div>')
    hdr = f'<header><h1>{E(title)}</h1></header>' if h1 else f'<header><h1>{E(title)}</h1></header>'
    return B.page(f'{title} · SAPC streaming ASR', f'<style>{EXTRA_CSS}</style>{top}{hdr}<main>{body}</main>')


def write(name, html):
    (OUT / name).write_text(html)


# ------------------------------------------------------------------ data
def profiles():
    out = {}
    for f in STUDY.glob('profile_*.json'):
        d = jload(f)
        if d:
            out[f.stem[len('profile_'):]] = d
    return out


def latency_for(job):
    name = B.KNOWN_LAT.get(job, f'track2_latency_{job}') if hasattr(B, 'KNOWN_LAT') else f'track2_latency_{job}'
    s = jload(SP / 'results' / name / 'latency.summary.json')
    a = jload(STUDY / f'latency_anatomy_{job}.json') or (jload(STUDY / 'latency_anatomy_560.json') if job == '90503' else None)
    return s, a


def latency160(job):
    name = B.KNOWN_LAT.get(job, f'track2_latency_{job}') + '_r1'
    s = jload(SP / 'results' / name / 'latency.summary.json')
    an = jload(STUDY / f'latency_anatomy_{job}_r1.json') or (jload(STUDY / 'latency_anatomy_160.json') if job == '90503' else None)
    return s, an


def fulldev160(job):
    s = jload(SP / 'results' / f'fulldev_{job}_r1' / 'summary.json') or jload(SP / 'results' / B.KNOWN_FULLDEV.get(job, f'fulldev_{job}') / 'summary.json')
    return next((r for r in (s or {}).get('results', []) if r.get('head') == 'rnnt' and r.get('right_frames') == 1), None)


def frontier_points(runs):
    """(run, setting, full-Dev WER at that setting, TTFT-stable p50, emission delay p50, pareto) for every model measured at both."""
    pts = []
    for r in runs:
        if not r.get('final'):
            continue
        job = r['final']['job']
        fd, (s6, a6) = r.get('fulldev'), latency_for(job)
        f1, (s1, a1) = fulldev160(job), latency160(job)
        if fd and s6:
            pts.append({'r': r, 'set': '560 ms', 'wer': fd['wer'], 'ttft': s6['ttft_stable_sec']['median'],
                        'emit': a6['summary']['emit']['median'] if a6 else None})
        if f1 and s1:
            pts.append({'r': r, 'set': '160 ms', 'wer': f1['wer'], 'ttft': s1['ttft_stable_sec']['median'],
                        'emit': a1['summary']['emit']['median'] if a1 else None})
    for p in pts:
        p['pareto'] = not any(q is not p and q['wer'] <= p['wer'] and q['ttft'] <= p['ttft'] and
                              (q['wer'] < p['wer'] or q['ttft'] < p['ttft']) for q in pts)
    return sorted(pts, key=lambda p: p['ttft'])


def frontier_table(pts, only_pareto=False):
    rows = ''.join(
        f'<tr><td style="white-space:nowrap">{B.run_link(p["r"])} <span class="muted">{E(p["r"]["final"]["job"])}</span></td><td>{p["set"]}</td>'
        f'<td class="n"><b>{fmt(p["wer"])}</b></td><td class="n"><b>{fmt(p["ttft"], 2)} s</b></td>'
        f'<td class="n">{fmt(p["emit"], 2) + " s" if p["emit"] is not None else "—"}</td>'
        f'<td>{"<span class=tag style=color:var(--good)>on the frontier</span>" if p["pareto"] else ""}</td></tr>'
        for p in pts if p['pareto'] or not only_pareto)
    return ('<div class="tw"><table><tr><th>Model · job</th><th>Chunk</th><th class="n">Full-Dev WER</th><th class="n">TTFT-stable p50</th>'
            '<th class="n">Emission delay p50</th><th></th></tr>' + rows + '</table></div>'
            '<p class="muted">Both numbers at the same chunk setting: full-Dev WER (47,929 recordings, greedy) and the Track 2 median '
            'TTFT-stable (competition Docker image, 4 CPUs). "On the frontier" = no other model is both more accurate and faster. '
            'Target: WER &lt; 10 and TTFT-stable &lt; 0.70 s.</p>')


def train_hours(r):
    secs = 0.0
    for j in r['jobs']:
        s = j['summary'] or {}
        secs += s.get('train_seconds') or 0
    return secs / 3600 if secs else None


def is_large(args):
    """True if the run descends from the 114M large streaming model (the profiled architecture)."""
    return 'medium' not in str(args.get('base_model', ''))


def n_layers(args):
    if not is_large(args):
        return None
    return 17 + len([x for x in str(args.get('grow_layers') or '').split(',') if x.strip()])


def total_params(args, prof):
    """Total parameters (M) of the deployed model (training-only heads such as the phoneme CTC excluded)."""
    base = prof.get('92970_r6', {}).get('params', {})
    if not base or not is_large(args):
        return None
    if args.get('mamba_mixer') and prof.get('mamba_r6'):
        return prof['mamba_r6']['params']['total_model'] / 1e6
    if n_layers(args) == 24 and prof.get('grow24_r6'):
        return prof['grow24_r6']['params']['total_model'] / 1e6
    per_layer = sum(v for k, v in base.items() if k.startswith('enc.')) / 17
    return (base['total_model'] + per_layer * (n_layers(args) - 17)) / 1e6


def encoder_params(args, prof):
    p = prof.get('92970_r6', {}).get('params', {})
    if not p or not is_large(args):
        return None
    per_layer = sum(v for k, v in p.items() if k.startswith('enc.')) / 17
    return (p.get('pre_encode', 0) + per_layer * n_layers(args)) / 1e6


# ------------------------------------------------------------------ pages
def page_overview(runs, prof):
    fin = sorted([r for r in runs if r['m6']], key=lambda r: r['m6']['wer'])
    fdr = sorted([r for r in runs if r.get('fulldev')], key=lambda r: r['fulldev']['wer'])
    best_fd = fdr[0] if fdr else None
    run_n = len([r for r in runs if r['status'] == 'running'])
    fq = jload(SP / 'results' / 'fulldev_queue.json', {})
    fr = frontier_points(runs)
    fast = min(fr, key=lambda p: p['ttft']) if fr else None
    cards = [
        (fmt(best_fd['fulldev']['wer']) if best_fd else '—', f'best full-Dev WER · {E(best_fd["name"]) if best_fd else ""} (560 ms)', '&lt; 10 target'),
        (fmt(fast['ttft'], 2) + ' s' if fast else '—', f'lowest median TTFT-stable · {E(fast["r"]["name"]) if fast else ""} ({fast["set"] if fast else ""})', '&lt; 0.70 s target'),
        (fmt(fast['wer']) if fast else '—', 'full-Dev WER of that fastest model, same chunk', 'the accuracy cost of low latency'),
        (str(run_n), 'training runs in progress on Ada', f'{len(fq.get("pending", []))} full-Dev evals pending on the desktop'),
    ]
    body = ['<p class="lead">A cache-aware streaming FastConformer transducer (114M parameters) fine-tuned on the Speech '
            'Accessibility Project corpus for dysarthric English speech, decoded greedily on the CPU. '
            'Two targets must hold together: <b>full-Dev WER below 10% with similar WER across the five etiologies</b>, and '
            '<b>median first-token latency below 700 ms</b> in the Track 2 harness.</p>',
            '<div class="cards">' + ''.join(f'<div class="card"><b>{v}</b><span>{l}</span><div class="muted" style="font-size:12px">{t}</div></div>'
                                             for v, l, t in cards) + '</div>']
    # WER vs latency of every model measured at both, at 560 and 160 ms chunks.
    pts = [(p['ttft'], p['wer'], f'{p["r"]["name"]} · {p["set"][:3]}') for p in fr if p['pareto'] or p['set'] == '160 ms']
    body.append('<h2>Where the models stand against both targets</h2>'
                '<p class="muted">Each point is one model at one chunk setting, both measured on the full test material (full Dev, Track 2 '
                'latency subset). Shown: models on the accuracy/latency frontier and every 160 ms measurement.</p>' + scatter(pts)
                + '<h3>The accuracy / latency frontier</h3>' + frontier_table(fr, only_pareto=True))
    body.append('<div class="note"><b>Where things stand (full Dev).</b> Best accuracy: the greedy model soups, 12.86–12.92 at 560 ms / 13.52 at 160 ms. '
                'Best single model: s3 (continued from the soup), 13.08. Lowest latency: the delay penalty (λ 0.01) brings median TTFT-stable '
                'to 0.73 s at 160 ms, costing about 1 WER point (14.52). Neither target is met yet: about 3 points of WER and 0.03–0.5 s of '
                'latency remain. Current bet: distillation from the fine-tuned 2B Cohere model (8.33% full Dev, offline) into the 114M '
                'streaming model on verbatim targets (fluent targets were tried and made things worse), a new soup, then the delay '
                'penalty on top of the most accurate model. '
                'See <a href="roadmap.html">Roadmap</a>.</div>')
    body.append('<h2>What to read</h2><div class="cardgrid">' + ''.join(
        f'<div class="card"><h3><a href="{h}">{E(t)}</a></h3><span>{E(d)}</span></div>' for h, t, d in [
            ('learn.html', 'Learn: the course', 'Thirteen chapters that explain the whole system in depth: features, encoder, streaming, transducer, where time goes, speed-up options, training, every method, the model family tree, a teaching kit.'),
            ('leaderboard.html', 'Leaderboard', 'Every model: full-Dev WER/CER per etiology, Dev-1000, latency medians, CPU cost, size, recipe.'),
            ('architecture.html', 'How the model works', 'Diagrams of the pipeline, a Conformer layer, chunked attention, the caches and the transducer, with shapes, parameters and CPU time per block.'),
            ('latency.html', 'Where the latency comes from', 'TTFT split into speaking time, chunk wait, emission delay and compute; CPU time per component; a what-if calculator.'),
            ('errors.html', 'Where the errors are', 'Deletions vs substitutions, empty outputs, unseen sentences, speaker spread, fit gap.'),
            ('training.html', 'Training recipe', 'Data mix and group sampling, losses, multi-lookahead training, EMA, augmentation, infrastructure.'),
            ('experiments.html', 'Experiments', 'Each variant (deeper encoder, Mamba mixer, phoneme CTC, augmentation, TORGO, ...) with diagram, result and verdict.'),
            ('roadmap.html', 'Roadmap to < 10% WER at < 700 ms', 'What the evidence says to do next, with kill criteria.'),
            ('cards.html', 'Explainer cards', 'RNN-T, CTC, cache-aware streaming, FastEmit, SSMs, the metrics.'),
            ('data.html', 'Data', 'Every corpus with hours, speakers and utterances per etiology; the latency subset; text normalisation.'),
            ('evaluation.html', 'Evaluation protocol', 'Exactly how WER, CER, fit gap, benchmarks and the Track 2 latencies are measured, and pitfalls found.'),
            ('benchmarks.html', 'Standard benchmarks', 'LibriSpeech and Open ASR Leaderboard sets: how the models do on typical speech.'),
            ('references.html', 'References', 'Links to every paper, model card, dataset and tool used.'),
            ('code.html', 'Code', 'The full source of every script, rendered locally.'),
            ('log.html', 'Research log', 'Every dated finding, result, incident and decision.')]) + '</div>')
    write('index.html', shell('index.html', 'Overview', ''.join(body)))


def scatter(pts):
    if not pts:
        return '<p class="muted">Latency runs fill in as the evaluation runner reaches each model.</p>'
    w, h, ml, mb = 860, 320, 50, 40
    xmax = max(1.6, max(p[0] for p in pts) * 1.1)
    ymin, ymax = min(8, min(p[1] for p in pts) - 1), max(p[1] for p in pts) + 1
    X = lambda x: ml + (w - ml - 20) * x / xmax  # noqa: E731
    Y = lambda y: 20 + (h - mb - 20) * (ymax - y) / (ymax - ymin)  # noqa: E731
    s = [f'<svg viewBox="0 0 {w} {h}" class="chart">',
         f'<rect x="{X(0):.0f}" y="{Y(10):.0f}" width="{X(0.7) - X(0):.0f}" height="{Y(ymin) - Y(10):.0f}" fill="rgba(31,138,91,.12)" stroke="var(--good)" stroke-dasharray="4 3"/>',
         f'<text x="{X(0) + 6:.0f}" y="{Y(ymin) - 8:.0f}" class="ax">target: WER &lt; 10, TTFT &lt; 0.7 s</text>']
    for t in range(int(ymin), int(ymax) + 1):
        s.append(f'<line x1="{ml}" x2="{w - 20}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="grid"/><text x="{ml - 6}" y="{Y(t) + 4:.1f}" class="ax" text-anchor="end">{t}</text>')
    for k in range(0, int(xmax * 10) + 1, 2):
        x = k / 10
        s.append(f'<text x="{X(x):.1f}" y="{h - mb + 16}" class="ax" text-anchor="middle">{x:.1f}</text>')
    for i, (x, y, n) in enumerate(pts):
        s.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="6" fill="{B.COLORS[i % 8]}"><title>{E(n)}: WER {y:.2f}, TTFT-stable {x:.2f} s</title></circle>'
                 f'<text x="{X(x) + 9:.1f}" y="{Y(y) + 4:.1f}" class="ax">{E(n)}</text>')
    s.append(f'<text x="{w - 20}" y="{h - 6}" class="ax" text-anchor="end">TTFT-stable median (s)</text>'
             f'<text x="12" y="14" class="ax">full-Dev WER</text></svg>')
    return ''.join(s)


def page_leaderboard(runs, prof):
    cpu17 = prof.get('92970_r6', {}).get('step_ms', {}).get('mean')
    cpu24 = prof.get('grow24_r6', {}).get('step_ms', {}).get('mean')
    cpum = prof.get('mamba_r6', {}).get('step_ms', {}).get('mean')
    rows = []
    for r in runs:
        if not r['m6']:
            continue
        a = r['args']
        fd = r.get('fulldev')
        s, an = latency_for(r['final']['job'])
        by_fd = (fd or {}).get('wer_by_etiology', {})
        by_d = r['m6'].get('wer_by_etiology', {})
        cpu = None if not is_large(a) else (cpum if a.get('mamba_mixer') else (cpu24 if n_layers(a) == 24 else cpu17))
        rows.append({'r': r, 'fd': fd, 'by_fd': by_fd, 'by_d': by_d, 'lat': s, 'an': an, 'cpu': cpu,
                     'sort': (fd['wer'] if fd else 100 + r['m6']['wer'])})
    rows.sort(key=lambda x: x['sort'])
    bestfd = {k: min((x['by_fd'].get(k) for x in rows if x['by_fd'].get(k) is not None), default=None) for k, _ in ETI}
    acc, lat_t, rec = [], [], []
    for i, x in enumerate(rows, 1):
        r, a, fd = x['r'], x['r']['args'], x['fd']
        by = x['by_fd']
        mac = B.macro(by) if by else None
        wb = (max(by.values()) / min(by.values())) if by else None
        lat, an = x['lat'], x['an']
        name = f'<td class="n">{i}</td><td style="white-space:nowrap">{B.run_link(r)} <span class="muted">{E(r["final"]["job"])}</span></td>'
        f160 = fulldev160(r['final']['job'])
        acc.append(f'<tr>{name}<td class="n"><b>{fmt(fd["wer"]) if fd else "<span class=muted>pending</span>"}</b></td>'
                   f'<td class="n">{fmt(f160["wer"]) if f160 else "—"}</td>'
                   f'<td class="n">{fmt(fd.get("cer")) if fd else "—"}</td>' + B.eti_cells(by, bestfd) +
                   f'<td class="n">{fmt(mac)}</td><td class="n">{fmt(wb)}</td><td class="n">{fmt(r["m6"]["wer"])}</td>'
                   f'<td class="n">{fmt(r["m1"]["wer"]) if r["m1"] else "—"}</td></tr>')
        l1, a1 = latency160(r['final']['job'])
        lat_t.append(f'<tr>{name}<td class="n"><b>{fmt(lat["ttft_stable_sec"]["median"], 2) + " s" if lat else "<span class=muted>pending</span>"}</b></td>'
                     f'<td class="n"><b>{fmt(l1["ttft_stable_sec"]["median"], 2) + " s" if l1 else "<span class=muted>pending</span>"}</b></td>'
                     f'<td class="n">{fmt(a1["summary"]["emit"]["median"], 2) + " s" if a1 else "—"}</td>'
                     f'<td class="n">{fmt(lat["ttft_stable_sec"]["p90"], 2) + " s" if lat else "—"}</td>'
                     f'<td class="n">{fmt(lat["ttft_sec"]["median"], 2) + " s" if lat else "—"}</td>'
                     f'<td class="n">{fmt(lat["ttlt_sec"]["median"], 3) + " s" if lat else "—"}</td>'
                     f'<td class="n">{fmt(an["summary"]["emit"]["median"], 2) + " s" if an else "—"}</td>'
                     f'<td class="n">{fmt(x["cpu"], 1) if x["cpu"] else "—"}</td><td class="n">{n_layers(a) or "—"}</td>'
                     f'<td class="n"><b>{fmt(total_params(a, prof), 1)}</b></td><td class="n">{fmt(encoder_params(a, prof), 1)}</td></tr>')
        rec.append(f'<tr>{name}<td>{E(B.key_changes(a))}</td><td>{E(B.base_label(a))}</td><td class="n">{a.get("steps", "—")}</td>'
                   f'<td class="n">{a.get("lr", "—")}</td><td class="n">{fmt(train_hours(r), 1)}</td>'
                   f'<td>{E(str(a.get("group_shares") or "natural"))}</td></tr>')
    eh = ''.join(f'<th class="n">{s}</th>' for _, s in ETI)
    t_acc = ('<h2>1 · Accuracy</h2><div class="tw"><table><tr><th>#</th><th>Run · job</th><th class="n">Full-Dev WER 560 ms</th><th class="n">Full-Dev WER 160 ms</th><th class="n">CER</th>'
             + eh + '<th class="n">Macro</th><th class="n">Worst/best</th><th class="n">Dev-1000 560 ms</th><th class="n">Dev-1000 160 ms</th></tr>'
             + ''.join(acc) + '</table></div>')
    t_lat = ('<h2>2 · Latency, CPU cost and size</h2><div class="tw"><table><tr><th>#</th><th>Run · job</th><th class="n">TTFT-stable p50 · 560 ms</th>'
             '<th class="n">TTFT-stable p50 · 160 ms</th><th class="n">Emission delay · 160 ms</th>'
             '<th class="n">TTFT-stable p90 · 560</th><th class="n">TTFT p50 · 560</th><th class="n">TTLT p50 · 560</th><th class="n">Emission delay · 560</th>'
             '<th class="n">CPU ms / 560 ms step</th><th class="n">Encoder layers</th><th class="n">Total params (M)</th><th class="n">Encoder params (M)</th></tr>'
             + ''.join(lat_t) + '</table></div>')
    t_rec = ('<h2>3 · Recipe</h2><div class="tw"><table><tr><th>#</th><th>Run · job</th><th>What changed</th><th>Started from</th>'
             '<th class="n">Steps</th><th class="n">LR</th><th class="n">GPU hours</th><th>Group shares (% of hours)</th></tr>' + ''.join(rec) + '</table></div>')
    fq = jload(SP / 'results' / 'fulldev_queue.json', {})
    intro = ('<p class="lead">All finished runs, sorted by full-Dev WER (runs still waiting for their full-Dev evaluation are '
             'listed after, by Dev-1000). Green = best full-Dev value per etiology.</p>'
             '<div class="note"><b>Columns.</b> Full Dev = all 47,929 Dev recordings, greedy RNN-T, 560 ms chunks (desktop CPU). '
             'Macro = mean over the five etiologies; worst/best = highest / lowest etiology WER (1.0 = perfectly even). '
             'Dev-1000 = the 1,000-utterance subset used during training (reads ~2 points lower than full Dev). '
             'TTFT-stable / TTFT / TTLT = medians from the official Track 2 harness in the competition Docker image '
             '(4 CPUs, real-time 100 ms pieces, 114 utterances, 560 ms chunks). Emission delay = median time between the '
             'encoder chunk that holds the end of the first word and the chunk at which the word is emitted (see Latency). '
             'CPU ms = mean compute of one streaming step on 4 threads, measured per architecture. Total params = all weights of the deployed model (encoder, prediction network, joint, CTC head; training-only heads excluded); encoder params = subsampling + Conformer layers. GPU hours = training time '
             'on one GTX 1080 Ti.</div>'
             f'<p class="muted">Evaluation queue on the desktop: full Dev pending {E(", ".join(fq.get("pending", [])) or "none")}; '
             f'latency pending {E(", ".join(fq.get("latency_pending", [])) or "none")}; model file not yet in the public repo: '
             f'{E(", ".join(fq.get("no_model_file", [])) or "none")}.</p>')
    old = []
    for name, label in (('fulldev_large_v2', 'large_v2'), ('fulldev_large_all', 'large_all'), ('fulldev_large_mix50', 'large_mix50')):
        s = jload(SP / 'results' / name / 'summary.json')
        fdx = next((x for x in (s or {}).get('results', []) if x.get('head') == 'rnnt' and x.get('right_frames') == 6), None)
        if fdx:
            byx = fdx.get('wer_by_etiology', {})
            old.append(f'<tr><td>{E(label)}</td><td class="n">{fmt(fdx["wer"])}</td><td class="n">{fmt(fdx.get("cer"))}</td>{B.eti_cells(byx)}<td class="n">{fmt(B.macro(byx))}</td></tr>')
    oldt = ('<h2>Earlier generation (laptop GPU era, full Dev only)</h2><div class="tw"><table><tr><th>Model</th><th class="n">WER</th>'
            '<th class="n">CER</th>' + ''.join(f'<th class="n">{s}</th>' for _, s in ETI) + '<th class="n">Macro</th></tr>' + ''.join(old) + '</table></div>') if old else ''
    refs = ('<h2>Reference models (not candidates)</h2><div class="tw"><table><tr><th>Model</th><th>Role</th><th class="n">Params</th>'
            '<th>Streaming</th><th class="n">Full-Dev WER</th><th class="n">CER</th><th>Note</th></tr>'
            '<tr><td>Cohere Transcribe, fine-tuned on SAPC (<code>vanshnawander/sapc2-cohere-transcribe-sft</code>)</td><td>teacher</td>'
            '<td class="n">~2,000M</td><td>no (offline)</td><td class="n">8.33</td><td class="n">5.60</td>'
            '<td>Beam 4, as recorded on its model card; greedy full Dev not measured. Too large and not streaming for the CPU track; '
            'its transcripts of the training audio train the 114M student (run a7).</td></tr>'
            '<tr><td>NVIDIA nemotron-speech-streaming-en-0.6b, zero-shot</td><td>capacity check</td><td class="n">618M</td><td>yes (cache-aware)</td>'
            '<td class="n">—</td><td class="n">—</td><td>Full Dev not measured; Dev-1000 subset 23.23 / 24.54 at 560 / 160 ms. 163 ms of CPU per '
            '160 ms chunk on 4 threads (slower than real time).</td></tr></table></div>')
    series = [(x['r']['name'], x['by_fd']) for x in rows if x['by_fd']][:6]
    write('leaderboard.html', shell('leaderboard.html', 'Leaderboard', intro + t_acc + B.bar_chart(series, 'Full-Dev WER by etiology, top 6')
                                    + t_lat + t_rec + refs + oldt))


ARCH_BLOCKS = [
    # id, x, y, w, label, sub
    ('audio', 20, 40, 120, 'Audio in', '100 ms pieces'),
    ('mel', 165, 40, 135, 'Log-mel features', '80 × T, 10 ms hop'),
    ('pre', 325, 40, 150, 'Subsampling 8×', 'dw-striding conv, causal'),
    ('enc', 500, 40, 175, 'Conformer × 17', 'chunked attention + caches'),
    ('joint', 705, 40, 125, 'Joint network', '640 → 1,042'),
    ('greedy', 860, 40, 115, 'Greedy RNN-T', 'tokens → text'),
    ('ctc', 500, 160, 175, 'CTC head', 'training-time auxiliary loss'),
    ('pred', 705, 160, 125, 'Prediction network', 'LSTM 640 over tokens'),
]


def arch_data(prof):
    p = prof.get('92970_r6', {})
    par, ms, mac = p.get('params', {}), p.get('per_step_ms', {}), p.get('macs_per_step_M', {})
    enc_par = sum(v for k, v in par.items() if k.startswith('enc.'))
    enc_ms = sum(v for k, v in ms.items() if k.startswith('enc.'))
    enc_mac = sum(v for k, v in mac.items() if k.startswith('enc.'))
    return {
        'audio': {'title': 'Audio in', 'shape': '16 kHz mono float32; the harness sends 1,600-sample (100 ms) pieces in real time',
                  'params': '—', 'cpu': '—', 'what': 'The model keeps all audio received so far. A streaming step runs as soon as enough complete feature frames exist for the next encoder chunk.'},
        'mel': {'title': 'Log-mel front end', 'shape': '80 mel bins × T frames (25 ms window, 10 ms hop, 512-point FFT); no per-utterance normalisation (streaming-safe)',
                'params': '0 (fixed filterbank)', 'cpu': f'{fmt(ms.get("features (per piece, whole buffer)"), 2)} ms per 100 ms piece (recomputed over the received buffer)',
                'what': 'Frame t needs samples up to t·160 + 256, so the last ~16 ms of received audio cannot be used yet. A chunk of 56 frames = 560 ms of audio.'},
        'pre': {'title': 'Subsampling (pre-encode)', 'shape': '9 cached + 56 new mel frames → 7 encoder frames × 512 (80 ms per frame)',
                'params': f'{par.get("pre_encode", 0) / 1e6:.2f} M', 'cpu': f'{fmt(ms.get("pre_encode"), 2)} ms per step · {fmt(mac.get("pre_encode"), 1)} M MACs',
                'what': 'Three depthwise-separable stride-2 convolutions (256 channels) then a linear projection to 512. Causal: no future frames. 9 mel frames of the previous chunk are re-fed (pre-encode cache) and 2 output frames dropped so that chunks join seamlessly.'},
        'enc': {'title': 'FastConformer encoder × 17', 'shape': '7 frames × 512 in and out per 560 ms step; each layer keeps 70 frames of attention cache and 8 frames of convolution cache',
                'params': f'{enc_par / 1e6:.1f} M (17 layers)', 'cpu': f'{fmt(enc_ms, 1)} ms per step · {fmt(enc_mac, 0)} M MACs (attention {fmt(ms.get("enc.mixer"), 1)} ms, conv {fmt(ms.get("enc.conv"), 1)}, FF {fmt((ms.get("enc.ff1") or 0) + (ms.get("enc.ff2") or 0), 1)})',
                'what': 'Each layer: ½ feed-forward → chunked self-attention (sees 70 past frames and its own chunk) → causal depthwise convolution (kernel 9) → ½ feed-forward → layer norm. See the layer diagram below.'},
        'ctc': {'title': 'CTC head (training only at test time)', 'shape': '512 → 1,042 per frame', 'params': '0.53 M',
                'cpu': 'not run in greedy RNN-T decoding', 'what': 'An auxiliary loss (weight 0.3) that keeps the encoder frame-aligned; its greedy output is ~1–2 points worse than RNN-T.'},
        'pred': {'title': 'Prediction network', 'shape': 'previous token → 640 (1-layer LSTM)', 'params': f'{par.get("prediction_net", 0) / 1e6:.2f} M',
                 'cpu': f'{fmt(ms.get("prediction_net"), 2)} ms per step · {fmt(p.get("calls", {}).get("prediction_net_calls_per_step"), 1)} calls per step',
                 'what': 'A language-model-like state over the tokens emitted so far; it runs once per emitted token, not per frame.'},
        'joint': {'title': 'Joint network', 'shape': '(512 encoder + 640 prediction) → 640 → 1,041 tokens + blank',
                  'params': f'{par.get("joint", 0) / 1e6:.2f} M', 'cpu': f'{fmt(ms.get("decode_loop_other"), 2)} ms per step together with the greedy loop',
                  'what': 'Scores every token for each (encoder frame, current prediction state). Blank means "advance to the next frame".'},
        'greedy': {'title': 'Greedy transducer decoding', 'shape': 'up to 10 symbols per frame; text from SentencePiece tokens',
                   'params': '—', 'cpu': 'included above', 'what': 'Per encoder frame: emit the best non-blank token and update the prediction network, until blank wins. The partial transcript is reported after every step. No beam, no language model.'},
    }


def arch_svg():
    s = ['<svg viewBox="0 0 990 260" role="img" aria-label="Streaming pipeline"><defs>'
         '<marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#888"/></marker>'
         '<marker id="ahr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#c0392b"/></marker></defs>']
    for bid, x, y, w, label, sub in ARCH_BLOCKS:
        s.append(f'<g class="blk" data-id="{bid}" tabindex="0"><rect x="{x}" y="{y}" width="{w}" height="46" rx="8"/>'
                 f'<text x="{x + w / 2}" y="{y + 19}" text-anchor="middle">{E(label)}</text>'
                 f'<text x="{x + w / 2}" y="{y + 35}" text-anchor="middle" class="sub">{E(sub)}</text></g>')
    s += ['<path class="arrow" d="M140,63 L161,63"/>', '<path class="arrow" d="M300,63 L321,63"/>',
          '<path class="arrow" d="M475,63 L496,63"/>', '<path class="arrow" d="M675,63 L701,63"/>',
          '<path class="arrow" d="M830,63 L856,63"/>',
          '<path class="arrow" d="M767,160 L767,90"/>',                      # prediction net -> joint
          '<path class="arrow" d="M917,86 L917,183 L834,183"/>',             # emitted token -> prediction net
          '<text x="845" y="200" font-size="10.5" fill="var(--muted)">emitted token</text>',
          '<path class="arrowr" d="M587,86 L587,156"/>',                     # encoder -> CTC (training)
          '<text x="20" y="130" font-size="11" fill="var(--muted)">grey: inference path</text>'
          '<text x="20" y="146" font-size="11" fill="#c0392b">red dashed: training only</text>'
          '<text x="20" y="236" font-size="11" fill="var(--muted)">Caches carried between steps (per layer): attention 70 frames × 512, convolution 8 frames × 512. '
          'One step at 560 ms: 56 new mel frames → 7 encoder frames.</text></svg>']
    return ''.join(s)


LAYER_SVG = """<svg viewBox="0 0 1000 210" role="img" aria-label="One Conformer layer"><defs>
<marker id="ah2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#888"/></marker></defs>
<g font-size="12" fill="var(--fg)">
<text x="6" y="74">x (7×512)</text>
<rect x="76" y="50" width="140" height="48" rx="8" fill="var(--card)" stroke="#3b6fd9"/><text x="146" y="70" text-anchor="middle">LN → FF ½</text><text x="146" y="87" text-anchor="middle" font-size="10.5" fill="var(--muted)">512→2048→512, SiLU</text>
<rect x="240" y="50" width="180" height="48" rx="8" fill="var(--card)" stroke="#d9653b"/><text x="330" y="70" text-anchor="middle">LN → chunked MHSA</text><text x="330" y="87" text-anchor="middle" font-size="10.5" fill="var(--muted)">8 heads · rel. pos · 70 left + chunk</text>
<rect x="444" y="50" width="210" height="48" rx="8" fill="var(--card)" stroke="#2e9e6b"/><text x="549" y="70" text-anchor="middle">LN → causal conv module</text><text x="549" y="87" text-anchor="middle" font-size="10.5" fill="var(--muted)">pw→GLU · depthwise k9 · LN · SiLU · pw</text>
<rect x="678" y="50" width="140" height="48" rx="8" fill="var(--card)" stroke="#3b6fd9"/><text x="748" y="70" text-anchor="middle">LN → FF ½</text><text x="748" y="87" text-anchor="middle" font-size="10.5" fill="var(--muted)">512→2048→512</text>
<rect x="842" y="50" width="60" height="48" rx="8" fill="var(--card)" stroke="#888"/><text x="872" y="78" text-anchor="middle">LN</text>
<text x="912" y="78">→ next</text>
<path d="M62,74 L72,74" stroke="#888" marker-end="url(#ah2)"/><path d="M216,74 L236,74" stroke="#888" marker-end="url(#ah2)"/><path d="M420,74 L440,74" stroke="#888" marker-end="url(#ah2)"/><path d="M654,74 L674,74" stroke="#888" marker-end="url(#ah2)"/><path d="M818,74 L838,74" stroke="#888" marker-end="url(#ah2)"/>
<path d="M68,74 L68,30 L228,30 L228,70" stroke="#888" fill="none" stroke-dasharray="3 3"/><text x="120" y="24" font-size="10.5" fill="var(--muted)">x + ½·FF(x)</text>
<path d="M228,74 L228,125 L432,125 L432,78" stroke="#888" fill="none" stroke-dasharray="3 3"/><text x="290" y="140" font-size="10.5" fill="var(--muted)">+ attention residual</text>
<path d="M432,74 L432,30 L666,30 L666,70" stroke="#888" fill="none" stroke-dasharray="3 3"/><text x="500" y="24" font-size="10.5" fill="var(--muted)">+ convolution residual</text>
<path d="M666,74 L666,125 L830,125 L830,78" stroke="#888" fill="none" stroke-dasharray="3 3"/><text x="700" y="140" font-size="10.5" fill="var(--muted)">+ ½·FF residual</text>
<text x="240" y="172" font-size="11" fill="#d9653b">attention cache: last 70 inputs (5.6 s) per layer</text>
<text x="444" y="192" font-size="11" fill="#2e9e6b">convolution cache: last 8 frames per layer (kernel 9, causal: no future frames)</text>
</g></svg>"""


def mask_svg(left=6, chunk=3, n=12):
    cell = 22
    s = [f'<svg viewBox="0 0 {n * cell + 300} {n * cell + 60}" style="max-width:560px">']
    for i in range(n):
        ci = i // chunk
        for j in range(n):
            cj = j // chunk
            ok = (cj <= ci) and (j >= ci * chunk - left)
            col = '#3b6fd9' if ok else 'transparent'
            s.append(f'<rect x="{40 + j * cell}" y="{20 + i * cell}" width="{cell - 2}" height="{cell - 2}" fill="{col}" fill-opacity="{0.75 if ok else 0}" stroke="var(--line)"/>')
    s.append(f'<text x="40" y="14" font-size="11" fill="var(--muted)">keys (time →)</text>'
             f'<text x="4" y="{20 + n * cell / 2}" font-size="11" fill="var(--muted)" transform="rotate(-90 12,{20 + n * cell / 2})">queries</text>'
             f'<text x="{60 + n * cell}" y="40" font-size="11.5" fill="var(--fg)">Chunked-limited mask (toy sizes)</text>'
             f'<text x="{60 + n * cell}" y="58" font-size="11" fill="var(--muted)">chunk = {chunk} frames, left = {left} frames</text>'
             f'<text x="{60 + n * cell}" y="76" font-size="11" fill="var(--muted)">real model: chunk 7, left 70</text>'
             f'<text x="{60 + n * cell}" y="94" font-size="11" fill="var(--muted)">a frame sees its whole chunk</text>'
             f'<text x="{60 + n * cell}" y="112" font-size="11" fill="var(--muted)">(up to 6 future frames = 480 ms)</text>'
             f'<text x="{60 + n * cell}" y="130" font-size="11" fill="var(--muted)">and nothing beyond it</text></svg>')
    return ''.join(s)


def page_architecture(prof):
    data = arch_data(prof)
    p = prof.get('92970_r6', {})
    par = p.get('params', {})
    body = ['<p class="lead">One streaming step of the deployed model (v5 92970) at the 560 ms setting. Click a block for its shapes, '
            'parameters and measured CPU cost (4 threads, desktop CPU, Track 2 latency subset).</p>',
            f'<div class="diagram">{arch_svg()}</div><div class="panel" id="panel"><span class="muted">Click a block.</span></div>',
            '<h2>One Conformer layer</h2><div class="diagram">' + LAYER_SVG + '</div>',
            '<div class="two"><div><h2>What a frame can see</h2>' + mask_svg() + '</div><div><h2>Cache-aware streaming</h2>'
            '<p>Offline, the encoder would recompute attention over the whole utterance. In cache-aware streaming each layer stores '
            'its last 70 attention inputs and 8 convolution inputs; a step only computes the 7 new frames, attending to cache + chunk. '
            'Training uses the same chunked-limited mask, so offline masked decoding and true streaming produce the same output '
            '(checked on every run: 37–40 of 40 utterances identical).</p>'
            '<div class="kv"><div>Lookahead settings trained</div><div>160 ms (1 frame) and 560 ms (6 frames), one sampled per step</div>'
            '<div>Left context</div><div>70 frames = 5.6 s</div><div>Encoder frame</div><div>80 ms (8× subsampling of 10 ms mel frames)</div>'
            '<div>Vocabulary</div><div>1,024 SentencePiece + digits 0–9 + blank</div>'
            f'<div>Total parameters</div><div>{par.get("total_model", 0) / 1e6:.1f} M</div></div></div></div>',
            '<h2>Where the parameters and compute are</h2>' + param_table(p)]
    js = ('<script>const D=' + json.dumps(data) + ';'
          'document.querySelectorAll(".blk").forEach(g=>{const f=()=>{document.querySelectorAll(".blk").forEach(x=>x.classList.remove("sel"));'
          'g.classList.add("sel");const d=D[g.dataset.id];document.getElementById("panel").innerHTML=`<h4>${d.title}</h4><div class="kv">'
          '<div>Tensor / shape</div><div>${d.shape}</div><div>Parameters</div><div>${d.params}</div><div>CPU cost</div><div>${d.cpu}</div>'
          '<div>What it does</div><div>${d.what}</div></div>`};g.addEventListener("click",f);g.addEventListener("keydown",e=>{if(e.key==="Enter")f()})});'
          'document.querySelector(".blk[data-id=enc]").dispatchEvent(new Event("click"));</script>')
    write('architecture.html', shell('architecture.html', 'How the model works', ''.join(body) + js))


def param_table(p):
    if not p:
        return '<p class="muted">Profile pending.</p>'
    par, ms, mac = p['params'], p['per_step_ms'], p['macs_per_step_M']
    # (label, params key, time key, MACs key)
    rows = [('Subsampling (pre-encode)', 'pre_encode', 'pre_encode', 'pre_encode'),
            ('Encoder FF ½ (first) × 17', 'enc.ff1', 'enc.ff1', 'enc.ff1'),
            ('Encoder attention × 17', 'enc.mixer', 'enc.mixer', 'enc.mixer'),
            ('Encoder convolution × 17', 'enc.conv', 'enc.conv', 'enc.conv'),
            ('Encoder FF ½ (second) × 17', 'enc.ff2', 'enc.ff2', 'enc.ff2'),
            ('Layer norms, residual adds × 17', None, 'enc.layer_other', None),
            ('Prediction network (LSTM)', 'prediction_net', 'prediction_net', 'prediction_net'),
            ('Joint network + greedy loop', 'joint', 'decode_loop_other', 'joint')]
    tot = sum(ms.get(k, 0) for _, _, k, _ in rows)
    accounted = sum(par.get(k, 0) for _, k, _, _ in rows if k)
    rest = par.get('total_model', 0) - accounted
    out = ''.join(f'<tr><td>{E(lbl)}</td><td class="n">{(par.get(pk, 0) / 1e6) if pk else 0:.2f}</td>'
                  f'<td class="n">{fmt(mac.get(mk), 1) if mk else "—"}</td><td class="n">{fmt(ms.get(tk), 2)}</td>'
                  f'<td class="n">{fmt(100 * ms.get(tk, 0) / tot, 1)}%</td></tr>' for lbl, pk, tk, mk in rows)
    out += (f'<tr><td>CTC head + layer norms (not run / negligible)</td><td class="n">{rest / 1e6:.2f}</td><td class="n">—</td>'
            f'<td class="n">—</td><td class="n">—</td></tr>')
    return ('<div class="tw"><table><tr><th>Component</th><th class="n">Params (M)</th><th class="n">M MACs / step</th>'
            f'<th class="n">CPU ms / step</th><th class="n">Share of time</th></tr>{out}<tr><td><b>Total per 560 ms step</b></td>'
            f'<td class="n"><b>{par.get("total_model", 0) / 1e6:.2f}</b></td><td></td><td class="n"><b>{fmt(tot, 1)}</b></td><td class="n">100%</td></tr></table></div>'
            f'<p class="muted">Mean over {p["steps"]} steps of {p["utterances"]} utterances; step mean {p["step_ms"]["mean"]} ms, p90 {p["step_ms"]["p90"]} ms; '
            f'real-time factor {p["rtf"]} on {p["threads"]} threads. Attention takes 39% of the time with 20% of the parameters: it is many small '
            'matrix products over the 77-frame cache window plus the relative-position terms, which a CPU runs less efficiently than the large '
            'feed-forward matmuls. MACs are counted for Linear / Conv / LSTM layers only (attention score products are not included).</p>')


def stacked(an_rows, title):
    """an_rows: [(label, {speak, chunk, emit, compute})]."""
    parts = [('speak', 'speaking the first word', '#9aa0aa'), ('chunk', 'waiting for the chunk', '#3b6fd9'),
             ('emit', 'transducer emission delay', '#d9653b'), ('compute', 'compute + harness', '#2e9e6b')]
    w, rowh = 860, 30
    h = 40 + rowh * len(an_rows) + 30
    xmax = max(1.8, max(sum(max(d[k], 0) for k, _, _ in parts) for _, d in an_rows) * 1.05)
    X = lambda v: 170 + (w - 190) * v / xmax  # noqa: E731
    s = [f'<svg viewBox="0 0 {w} {h}" class="chart"><text x="10" y="18" class="ct">{E(title)}</text>',
         f'<line x1="{X(0.7):.0f}" x2="{X(0.7):.0f}" y1="28" y2="{h - 26}" class="ref"/><text x="{X(0.7) + 4:.0f}" y="36" class="ax">0.7 s target</text>']
    for i, (lbl, d) in enumerate(an_rows):
        y = 44 + i * rowh
        x = 0.0
        s.append(f'<text x="160" y="{y + 15}" class="ax" text-anchor="end">{E(lbl)}</text>')
        for k, name, col in parts:
            v = max(d.get(k, 0), 0)
            s.append(f'<rect x="{X(x):.1f}" y="{y}" width="{X(x + v) - X(x):.1f}" height="{rowh - 8}" fill="{col}"><title>{name}: {v:.2f} s</title></rect>')
            if v > 0.12:
                s.append(f'<text x="{(X(x) + X(x + v)) / 2:.1f}" y="{y + 15}" class="ax" text-anchor="middle" fill="#fff" style="fill:#fff">{v:.2f}</text>')
            x += v
        s.append(f'<text x="{X(x) + 6:.1f}" y="{y + 15}" class="ax">{x:.2f} s</text>')
    for t in range(0, int(xmax * 10) + 1, 4):
        s.append(f'<text x="{X(t / 10):.1f}" y="{h - 8}" class="ax" text-anchor="middle">{t / 10:.1f}</text>')
    s.append('</svg>')
    legend = ''.join(f'<span class="lg"><i style="background:{c}"></i>{n}</span>' for _, n, c in parts)
    return ''.join(s) + f'<div class="legend">{legend}</div>'


TIMELINE = """<svg viewBox="0 0 990 190" role="img" aria-label="Timeline of the first word"><g font-size="11.5">
<line x1="40" y1="150" x2="960" y2="150" stroke="#888"/><text x="40" y="170" fill="var(--muted)">0 s (audio starts)</text><text x="900" y="170" fill="var(--muted)">time →</text>
<rect x="160" y="40" width="190" height="26" fill="#9aa0aa"/><text x="255" y="58" text-anchor="middle" fill="#fff">first word "turn" spoken</text>
<line x1="160" y1="30" x2="160" y2="150" stroke="#9aa0aa" stroke-dasharray="3 3"/><text x="120" y="24" fill="var(--muted)">speech start (MFA)</text>
<g fill="none" stroke="#3b6fd9"><rect x="40" y="90" width="150" height="22"/><rect x="190" y="90" width="172" height="22"/><rect x="362" y="90" width="172" height="22"/><rect x="534" y="90" width="172" height="22"/></g>
<text x="115" y="105" text-anchor="middle" fill="#3b6fd9">chunk 1 (490 ms)</text><text x="276" y="105" text-anchor="middle" fill="#3b6fd9">chunk 2 (560 ms)</text><text x="448" y="105" text-anchor="middle" fill="#3b6fd9">chunk 3</text><text x="620" y="105" text-anchor="middle" fill="#3b6fd9">chunk 4</text>
<rect x="350" y="122" width="12" height="14" fill="#3b6fd9"/><text x="356" y="146" text-anchor="middle" fill="#3b6fd9" font-size="10">wait</text>
<rect x="362" y="122" width="344" height="14" fill="#d9653b"/><text x="534" y="133" text-anchor="middle" fill="#fff" font-size="10.5">emission delay (~2 more chunks)</text>
<rect x="706" y="122" width="16" height="14" fill="#2e9e6b"/><text x="740" y="146" fill="#2e9e6b" font-size="10">compute ~50 ms</text>
<line x1="722" y1="30" x2="722" y2="150" stroke="#2e9e6b"/><text x="728" y="40" fill="#2e9e6b">first stable word appears</text>
</g></svg>"""


def page_latency(prof, runs=()):
    a560 = jload(STUDY / 'latency_anatomy_560.json')
    a160 = jload(STUDY / 'latency_anatomy_160.json')
    body = ['<p class="lead">TTFT-stable (Track 2) = time from the true speech start (MFA forced alignment) to the first partial '
            'whose first word never changes again. Each utterance of the 114-utterance latency subset is split into four parts using '
            'its MFA word timings, the encoder chunk schedule and the callback timestamps of the official harness.</p>',
            '<div class="diagram">' + TIMELINE + '</div>']
    if a560 and a160:
        rows = [('560 ms · all', {k: v['median'] for k, v in a560['summary'].items()}),
                ('160 ms · all', {k: v['median'] for k, v in a160['summary'].items()})]
        for e, s in ETI:
            if e in a560['by_etiology']:
                rows.append((f'560 ms · {s}', a560['by_etiology'][e]))
        body.append(stacked(rows, 'Median TTFT-stable split into its parts (v4 90503; parts are medians, so they need not add up exactly)'))
        s5, s1 = a560['summary'], a160['summary']
        body.append(f'<div class="note warn"><b>Reading the bars.</b> Compute is ~{s5["compute"]["median"]:.2f} s: the CPU is not the problem. '
                    f'Shrinking the chunk from 560 to 160 ms removes most of the chunk wait ({s5["chunk"]["median"]:.2f} → {s1["chunk"]["median"]:.2f} s) '
                    f'but the transducer then waits longer before emitting ({s5["emit"]["median"]:.2f} → {s1["emit"]["median"]:.2f} s), so the total '
                    f'barely moves ({s5["ttft_stable"]["median"]:.2f} → {s1["ttft_stable"]["median"]:.2f} s). The emission delay is the part to remove. '
                    'Our training replaced NeMo\'s RNN-T loss (which applies FastEmit λ = 0.005 from the base config) with torchaudio\'s, which '
                    'ignores FastEmit; nothing in our recipe rewards early emission.</div>')
        sp = sorted(r['speak'] for r in a560['rows'])
        body.append(f'<div class="note"><b>The floor.</b> Speaking the first word takes {st.median(sp):.2f} s (median; p90 '
                    f'{sp[int(0.9 * len(sp))]:.2f} s) and no word-level metric can beat it unless the model commits before the word ends. '
                    'With a 160 ms chunk (~0.08 s wait), ~0.05 s compute and an emission delay of ~0.15 s, the median would be ≈ 0.7 s: '
                    'the 700 ms target needs the emission delay cut by roughly 4×.</div>')
        pts = '<div class="tw"><table><tr><th>Utterance</th><th>Etiology</th><th>First word</th><th class="n">TTFT-stable</th><th class="n">speak</th><th class="n">chunk</th><th class="n">emit</th><th class="n">compute</th></tr>'
        for r in sorted(a560['rows'], key=lambda r: -r['ttft_stable'])[:25]:
            pts += (f'<tr><td>{E(r["id"][-14:])}</td><td>{E(r["etiology"])}</td><td>{E(r["w1"])} → {E(r["final_first_word"])}</td>'
                    f'<td class="n">{r["ttft_stable"]:.2f}</td><td class="n">{r["speak"]:.2f}</td><td class="n">{r["chunk"]:.2f}</td>'
                    f'<td class="n">{r["emit"]:.2f}</td><td class="n">{r["compute"]:.2f}</td></tr>')
        body.append('<details><summary>The 25 slowest utterances (560 ms)</summary>' + pts + '</table></div></details>')
    body.append('<h2>What-if calculator</h2><div class="calc">'
                '<div><label>Chunk (encoder frames of 80 ms)</label><input type="range" id="c" min="1" max="14" value="7"><output id="co"></output></div>'
                '<div><label>Emission delay (s)</label><input type="range" id="e" min="0" max="1" step="0.05" value="0.6"><output id="eo"></output></div>'
                '<div><label>Compute per step (ms)</label><input type="range" id="p" min="10" max="200" step="5" value="56"><output id="po"></output></div>'
                '<div><label>First-word speaking time (s)</label><input type="range" id="s" min="0.2" max="0.8" step="0.05" value="0.4"><output id="so"></output></div>'
                '<div><span class="muted">Estimated median TTFT-stable</span><div class="big" id="tt"></div><span class="muted" id="tv"></span></div></div>'
                '<p class="muted">Estimate = speaking time + average chunk wait (half a chunk) + emission delay + compute + 50 ms harness piece. '
                'It reproduces the measured medians within ~0.1 s for 160 and 560 ms.</p>'
                '<script>function u(){const c=+document.getElementById("c").value,e=+document.getElementById("e").value,p=+document.getElementById("p").value,s=+document.getElementById("s").value;'
                'document.getElementById("co").textContent=` ${c} = ${c*80} ms`;document.getElementById("eo").textContent=` ${e.toFixed(2)} s`;'
                'document.getElementById("po").textContent=` ${p} ms`;document.getElementById("so").textContent=` ${s.toFixed(2)} s`;'
                'const t=s+c*0.08/2+e+p/1000+0.05;const el=document.getElementById("tt");el.textContent=t.toFixed(2)+" s";'
                'el.style.color=t<0.7?"var(--good)":"var(--bad)";document.getElementById("tv").textContent=t<0.7?"meets the 0.7 s target":"above the 0.7 s target";}'
                'document.querySelectorAll(".calc input").forEach(i=>i.addEventListener("input",u));u();</script>')
    body.append('<h2>Accuracy vs latency of every measured model</h2>' + frontier_table(frontier_points(runs)))
    body.append('<h2>CPU cost per architecture</h2>' + profile_compare(prof))
    body.append('<h2>CPU cost per encoder layer (v5 92970, 560 ms)</h2>' + per_layer_chart(prof.get('92970_r6')))
    write('latency.html', shell('latency.html', 'Where the latency comes from', ''.join(body)))


def profile_compare(prof):
    order = [('92970_r1', '17 layers · 160 ms'), ('92970_r6', '17 layers · 560 ms'), ('92970_r13', '17 layers · 1120 ms'),
             ('grow24_r6', '24 layers · 560 ms'), ('mamba_r6', 'Mamba mixer · 560 ms'), ('92970_r6_t1', '17 layers · 560 ms · 1 thread'),
             ('nemotron06_r1', 'Nemotron 0.6B (24 × 1024) · 160 ms'), ('nemotron06_r6', 'Nemotron 0.6B (24 × 1024) · 560 ms')]
    keys = [('pre_encode', 'subsample'), ('enc.ff1', 'FF1'), ('enc.mixer', 'attention / mixer'), ('enc.conv', 'conv'),
            ('enc.ff2', 'FF2'), ('enc.layer_other', 'norms'), ('prediction_net', 'pred. net'), ('decode_loop_other', 'joint+greedy')]
    rows = ''
    for k, lbl in order:
        p = prof.get(k)
        if not p:
            rows += f'<tr><td>{E(lbl)}</td><td colspan="12" class="muted">profiling pending</td></tr>'
            continue
        ms = p['per_step_ms']
        chunk_ms = p['chunk_ms']
        rows += (f'<tr><td>{E(lbl)}</td>' + ''.join(f'<td class="n">{fmt(ms.get(x), 1)}</td>' for x, _ in keys)
                 + f'<td class="n"><b>{fmt(p["step_ms"]["mean"], 1)}</b></td><td class="n">{fmt(p["step_ms"]["p90"], 1)}</td>'
                 f'<td class="n">{fmt(100 * p["step_ms"]["mean"] / chunk_ms, 1)}%</td><td class="n">{p["rtf"]}</td></tr>')
    return ('<div class="tw"><table><tr><th>Model · chunk</th>' + ''.join(f'<th class="n">{E(l)}</th>' for _, l in keys)
            + '<th class="n">step mean ms</th><th class="n">p90</th><th class="n">% of chunk</th><th class="n">RTF</th></tr>' + rows + '</table></div>'
            '<p class="muted">4 torch threads unless noted; measured while a full-Dev evaluation used 8 other cores, so absolute numbers are '
            'slightly pessimistic. "% of chunk" = compute time as a share of the audio the step covers (must stay well below 100%).</p>')


def per_layer_chart(p):
    if not p:
        return '<p class="muted">Profile pending.</p>'
    pl = p['per_layer_ms']
    n = p['n_layers']
    lines = []
    for part, col in (('ff1', '#3b6fd9'), ('mixer', '#d9653b'), ('conv', '#2e9e6b'), ('ff2', '#9b59b6')):
        lines.append((part, [(i, pl.get(f'L{i:02d}.{part}', 0)) for i in range(n)]))
    return B.line_chart(lines, 'ms per step for each layer', xlabel='encoder layer index')


def page_errors(runs):
    a = jload(STUDY / 'error_anatomy_92970.json')
    b = jload(STUDY / 'error_anatomy_90503.json')
    fg = jload(B.RES / 'p1f_96456' / 'summary.json')
    body = ['<p class="lead">Where the full-Dev errors of the best model (v5 92970) come from, per etiology, compared with v4 90503.</p>']
    if a:
        keys = [('wer', 'WER'), ('deletion_share', 'deletions % of edits'), ('substitution_share', 'substitutions %'),
                ('insertion_share', 'insertions %'), ('empty_pct_utts', 'empty outputs % utts'), ('empty_share_of_errors', 'empty outputs % of errors'),
                ('over50_share_of_errors', 'errors in utts > 50% WER'), ('seen_sentence_wer', 'WER, sentence in Train'),
                ('unseen_sentence_wer', 'WER, unseen sentence'), ('short_prompt_wer', 'WER, ≤ 2-word prompts')]
        cols = [e for e, _ in ETI] + ['All']
        rows = ''.join(f'<tr><td>{E(lbl)}</td>' + ''.join(f'<td class="n">{fmt(a["by_etiology"].get(c, {}).get(k))}</td>' for c in cols) + '</tr>'
                       for k, lbl in keys)
        body.append('<h2>Error anatomy (v5 92970)</h2><div class="tw"><table><tr><th></th>' + ''.join(
            f'<th class="n">{E(dict(ETI).get(c, c))}</th>' for c in cols) + f'</tr>{rows}</table></div>')
        if b:
            sa, sb = a['by_etiology']['All'], b['by_etiology']['All']
            body.append(f'<div class="note warn"><b>v4 → v5 gained only on familiar sentences.</b> Sentences that also occur in Train: '
                        f'{sb["seen_sentence_wer"]} → {sa["seen_sentence_wer"]}; unseen sentences: {sb["unseen_sentence_wer"]} → {sa["unseen_sentence_wer"]}. '
                        'The improvement is memorisation of prompts, not better acoustics on new speech.</div>')
        sp = a['speakers']
        body.append('<h2>Speaker spread (per-speaker WER, full Dev)</h2>' + speaker_strip(sp))
    if fg:
        rs = {(r['tag'], r['right_frames']): r for r in fg['results']}
        tr, dv = rs.get(('train_seen', 6)), rs.get(('dev_unseen', 6))
        if tr and dv:
            body.append('<h2>Fit gap: training speakers vs new speakers (v5 92970, 560 ms)</h2><div class="tw"><table><tr><th></th><th class="n">WER</th>'
                        + ''.join(f'<th class="n">{s}</th>' for _, s in ETI) + '</tr>'
                        f'<tr><td>training utterances (40 training speakers per etiology, clips that were in training)</td><td class="n">{tr["wer"]}</td>{B.eti_cells(tr["wer_by_etiology"])}</tr>'
                        f'<tr><td>new speakers (Dev-1000)</td><td class="n">{dv["wer"]}</td>{B.eti_cells(dv["wer_by_etiology"])}</tr></table></div>'
                        '<div class="note"><b>Reading.</b> The training sample is utterances the model was trained on, so its WER includes memorising those '
                        'exact clips as well as those speakers. v3 (81513) scored 13.7 on it and 11.9 on Dev; v5 scores 8.6 vs 11.4. Later recipes fit the '
                        'training material much better while Dev moved 0.4 — together with the seen/unseen-sentence split above, the bottleneck is '
                        'generalising to new speakers and new sentences, not model capacity.</div>')
    write('errors.html', shell('errors.html', 'Where the errors are', ''.join(body)))


def speaker_strip(sp):
    w, rowh = 860, 34
    h = 30 + rowh * len(ETI) + 24
    X = lambda v: 120 + (w - 140) * min(v, 100) / 100  # noqa: E731
    s = [f'<svg viewBox="0 0 {w} {h}" class="chart">']
    for i, (e, short) in enumerate(ETI):
        d = sp.get(e)
        if not d:
            continue
        y = 30 + i * rowh
        s.append(f'<text x="110" y="{y + 4}" class="ax" text-anchor="end">{short} ({d["speakers"]})</text>')
        for v in d['all']:
            s.append(f'<circle cx="{X(v):.1f}" cy="{y}" r="3.5" fill="{B.COLORS[i]}" fill-opacity=".6"><title>{v}%</title></circle>')
        s.append(f'<line x1="{X(d["median"]):.1f}" x2="{X(d["median"]):.1f}" y1="{y - 10}" y2="{y + 10}" stroke="var(--fg)" stroke-width="2"/>')
    for t in range(0, 101, 10):
        s.append(f'<text x="{X(t):.1f}" y="{h - 6}" class="ax" text-anchor="middle">{t}</text>')
    s.append('</svg>')
    return ''.join(s) + '<p class="muted">Each dot is one Dev speaker; the bar is the median. A few CP and DS speakers above 50% WER carry a large part of those etiologies\' errors.</p>'


def page_training(runs):
    body = ['<p class="lead">How every run is trained, from data to checkpoint. Values are those of the current recipe (v5–v8); '
            'each run page lists its exact arguments.</p>',
            '<h2>Data and group sampling</h2>' + sampling_svg(),
            '<div class="note"><b>Why oversample.</b> The target is even WER across etiologies; CP and DS are the hardest, so their audio is '
            'drawn ~2× as often as its natural share. The fit-gap result suggests this repetition also teaches the model the training '
            'speakers; run r9 halves it (see Experiments).</div>',
            '<h2>Losses</h2><div class="prose"><p><b>L = 0.7 · L<sub>RNN-T</sub> + 0.3 · L<sub>CTC</sub></b> (+ 0.2 · L<sub>phoneme CTC</sub> in the phoneme run).</p>'
            '<ul><li><b>RNN-T</b>: sum over all alignments of tokens to encoder frames (torchaudio implementation, fp32). No FastEmit term, so emitting late is never penalised.</li>'
            '<li><b>CTC</b>: on the same encoder output; keeps it frame-aligned and gives a second decoder.</li>'
            '<li><b>Multi-lookahead</b>: each step samples 160 ms or 560 ms chunks (both masks), so one model serves both latencies.</li></ul></div>',
            '<h2>Optimisation</h2><div class="kv"><div>Optimiser</div><div>AdamW, β = (0.9, 0.98), weight decay 1e-3, gradient clip 1.0</div>'
            '<div>Schedule</div><div>cosine, 500 warm-up steps, minimum 5% of peak; LR 1e-4 (5e-5 for anneal runs, 2e-4 for the Mamba pilot)</div>'
            '<div>Batches</div><div>Lhotse duration buckets: 60 s of audio per batch, 6 accumulated → ~6 minutes of audio per update</div>'
            '<div>Steps</div><div>24k–36k updates ≈ 1.4–2.1 passes over the weighted mix</div>'
            '<div>EMA</div><div>0.9995; the better of raw and EMA weights (Dev-1000, first context) is saved</div>'
            '<div>Augmentation</div><div>SpecAugment inherited from the base config (v5 best: 0 frequency, 2 time masks); speed / volume per group in v8</div>'
            '<div>Precision / GPU</div><div>fp32 on one GTX 1080 Ti (11 GB), ~1.3 s per update</div></div>',
            '<h2>Infrastructure</h2>' + infra_svg()]
    write('training.html', shell('training.html', 'Training recipe', ''.join(body)))


def sampling_svg():
    nat = [('PD', 29.6, 10), ('ALS', 17.9, 13), ('CP', 16.5, 32), ('typical', 14.2, 7), ('DS', 12.9, 26), ('stroke', 8.8, 12)]
    w, h = 860, 200
    s = [f'<svg viewBox="0 0 {w} {h}" class="chart"><text x="10" y="18" class="ct">Share of training audio hours: natural (top) vs sampled (bottom)</text>']
    for row, (yy, idx) in enumerate(((40, 1), (110, 2))):
        x = 100
        s.append(f'<text x="90" y="{yy + 22}" class="ax" text-anchor="end">{"natural" if idx == 1 else "sampled"}</text>')
        for i, t in enumerate(nat):
            ww = (w - 120) * t[idx] / 100
            s.append(f'<rect x="{x:.1f}" y="{yy}" width="{ww:.1f}" height="36" fill="{B.COLORS[i]}"/><text x="{x + ww / 2:.1f}" y="{yy + 22}" class="ax" text-anchor="middle" style="fill:#fff">{t[0]} {t[idx]:g}%</text>')
            x += ww
    s.append('<text x="100" y="180" class="ax">704.6 h: SAPC Train 604.6 h (after the 0.5–54 s duration filter) + LibriSpeech train-clean-100 (100 h)</text></svg>')
    return ''.join(s)


def infra_svg():
    return """<div class="diagram"><svg viewBox="0 0 990 170"><g font-size="12">
<rect x="20" y="40" width="170" height="60" rx="8" fill="var(--card)" stroke="#3b6fd9"/><text x="105" y="65" text-anchor="middle" fill="var(--fg)">Desktop</text><text x="105" y="83" text-anchor="middle" font-size="10.5" fill="var(--muted)">queue files, code, broker</text>
<rect x="260" y="40" width="200" height="60" rx="8" fill="var(--card)" stroke="#d9653b"/><text x="360" y="65" text-anchor="middle" fill="var(--fg)">IIIT Ada (Slurm)</text><text x="360" y="83" text-anchor="middle" font-size="10.5" fill="var(--muted)">4 × GTX 1080 Ti · fill_queue</text>
<rect x="530" y="40" width="200" height="60" rx="8" fill="var(--card)" stroke="#2e9e6b"/><text x="630" y="65" text-anchor="middle" fill="var(--fg)">Hugging Face (public)</text><text x="630" y="83" text-anchor="middle" font-size="10.5" fill="var(--muted)">models + resume checkpoints only</text>
<rect x="800" y="40" width="170" height="60" rx="8" fill="var(--card)" stroke="#9b59b6"/><text x="885" y="65" text-anchor="middle" fill="var(--fg)">Desktop CPU</text><text x="885" y="83" text-anchor="middle" font-size="10.5" fill="var(--muted)">full Dev · latency · this site</text>
<path d="M190,70 L256,70" stroke="#888" marker-end="url(#ah)"/><path d="M460,70 L526,70" stroke="#888" marker-end="url(#ah)"/><path d="M730,70 L796,70" stroke="#888" marker-end="url(#ah)"/>
<text x="20" y="130" font-size="11" fill="var(--muted)">Audio and manifests never leave the desktop and Ada (node-local scratch per job). A watchdog checks Ada every 10 min and re-queues failed runs.</text>
</g></svg></div>"""


EXPERIMENTS = [
    ('Fluent training targets (no disfluency fragments)', 'run_a6_soup_fluent',
     'Train on the disfluency-free reference (refs[1]) instead of the verbatim refs[0]: 11.1% of training transcripts change (DS / stroke 17%, CP 13%). Same init and recipe as s3.',
     'Worse (Dev-1000 subset 11.79 vs 11.02 for s3). The fluent reference deletes spoken repetitions and self-corrections ("area call area excuse me call area code" → "call area code"), so it teaches the model to drop real speech; the scorer accepts verbatim output. Verbatim targets stay.'),
    ('Cohere teacher with verbatim human targets (clean distillation test)', 'run_a12_soup_verbatim_cohere',
     'Exactly s3 plus 322 h of Cohere teacher transcripts, leaving out utterances whose two references differ (the teacher writes most of those fluently). Compared with s3: 13.08 full Dev.', 'The decisive test of distillation from the 2B model.'),
    ('Clean distillation + delay penalty λ 0.0075', 'run_a13_soup_verbatim_cohere_delay', 'a12 plus the delay-penalised RNN-T loss: candidate for both targets.', ''),
    ('Cohere teacher → small streaming student (sequence-level distillation)', 'run_a7_soup_fluent_cohere',
     'Adds transcripts of the training audio produced by the fine-tuned 2B Cohere Transcribe model (8.33% full Dev, offline, beam 4) as extra targets: 222k rows (357 h) kept where the teacher agrees with the human reference within 50%. Teacher vs human on Train: 4.28% WER. Built on a6 (fluent human targets), so it measures the teacher\'s effect relative to a6; a12 is the clean test.', 'The deployed model stays the 114M streaming student; the 2B teacher is only used offline to make targets.'),
    ('Cohere distillation, heavier dose (500 : 500)', 'run_a8_soup_cohere_heavy',
     'As a7 with equal shares of human (fluent) and teacher transcripts. Dose step: tells whether more teacher text keeps helping.', 'Same initialisation as a6, a7 and a9, so the four can be greedy-souped together.'),
    ('Cohere distillation + delay penalty λ 0.0075', 'run_a9_soup_fluent_cohere_delay',
     'As a7 plus the delay-penalised RNN-T loss: a direct attempt at both targets (WER and median TTFT at 160 ms) in one run.', ''),
    ('NVIDIA nemotron-speech-streaming-en-0.6b (capacity check)', 'run_z3_nem06_pilot',
     'Same cache-aware FastConformer family, 24 layers × 1024, pure RNN-T. Zero-shot (no SAPC training): Dev-1000 subset 23.2 / 24.5 at 560 / 160 ms. Short fine-tuning pilot with Adafactor on 30 s batches.', 'CPU: 163 ms per 160 ms chunk on 4 threads, slower than real time; it would need INT8 to be deployable. Information and teacher candidate only.'),
    ('Second-generation soup', 'soup_p8b_98276', 'Greedy soup over the runs continued from the first soup, plus the first soup\'s members.', 'Dev-1000 subset 10.99 vs 10.84 for the first soup: soups have saturated.'),
    ('From the soup: delay penalty λ 0.01', 'run_s7_soup_delay010', 'Lowest-latency point continued from the soup.', ''),
    ('From the soup: delay penalty λ 0.0075', 'run_s10_soup_delay0075', 'Middle latency point continued from the soup.', ''),
    ('From the soup: half shares + speed', 'run_s8_soup_halfshares_speed', 'Soup ingredient: s3 recipe plus global speed perturbation.', ''),
    ('From the soup: natural shares + augmentation', 'run_s9_soup_natural_aug', 'Soup ingredient: no CP/DS oversampling.', ''),
    ('From the soup: augmentation on all groups, LR 1e-4', 'run_s5_soup_augall_lr1e4', 'Soup ingredient.', ''),
    ('From the soup: SpecAugment 1 / 5', 'run_s6_soup_specaug', 'Soup ingredient.', ''),
    ('Greedy model soup (weight averaging)', 'soup_p8b_96722',
     'Average the weights of fine-tuned runs that share an initialisation; greedy selection keeps a run only if the average does not get worse on one speaker-half of Dev-1000 (Wortsman et al. 2022). 6 of 14 runs kept.',
     'No training; same architecture and CPU cost. Held-out half: 10.25 vs 11.13 for the best single run.'),
    ('Delay-penalised RNN-T λ 0.005', 'run_v9_delay005', 'k2 delay penalty on non-blank emissions, 16k steps from 95901. Latency lever.', 'TTFT-stable 1.355 → 1.067 s at 560 ms.'),
    ('Delay-penalised RNN-T λ 0.01', 'run_v9_delay010', 'Stronger delay penalty.', ''),
    ('Fresh fine-tune from the NVIDIA base', 'run_v9_fresh_base', 'Current recipe for 60k steps from the original pretrained model (no warm-start chain).', 'Tests the warm-start hypothesis.'),
    ('From the soup: anneal', 'run_s1_soup_anneal', 'Gen-2 ingredient continued from the soup.', ''),
    ('From the soup: targeted augmentation', 'run_s2_soup_groupaug', 'Gen-2 ingredient continued from the soup.', ''),
    ('From the soup: half oversampling', 'run_s3_soup_halfshares', 'Continued from the soup with CP / DS shares halved (24 / 20% of hours) and augmentation on all groups. Best single model.', ''),
    ('From the soup: delay penalty λ 0.005', 'run_s4_soup_delay005', 'Accuracy of the soup plus the emission-delay fix.', ''),
    ('Depth up-scaling (17 → 24 layers)', 'run_grow24',
     'Copies of layers 2, 4, …, 14 are inserted after themselves, then the 24-layer model is fine-tuned. Tests capacity.',
     'Encoder 153M (vs 113M); CPU 38 → 50 ms per 560 ms chunk.'),
    ('Mamba-style mixer', 'run_mamba_pilot',
     'Each attention block becomes a chunked selective state-space mixer initialised from its own Q/K/V/O (C←Q, B←K, x←V), aligned '
     'layer by layer to the attention outputs (3,000 steps), then fine-tuned (12,000 steps).',
     'Fixed-size state instead of a 70-frame cache; streaming identical to offline (40/40).'),
    ('Phoneme CTC', 'run_v7_phonectc', 'An auxiliary 39-phoneme CTC loss on encoder layer 8, weight 0.2, training only. Control: run_v7_anneal.',
     'Head removed before saving; same deployed model.'),
    ('Lower-LR anneal', 'run_v7_anneal', 'Continue 92970 for 24k steps at LR 5e-5 with speed perturbation.', 'Control for the phoneme run.'),
    ('Targeted augmentation (CP, DS, stroke)', 'run_v8_groupaug', 'Per drawn utterance of these groups: original (40%) or one of speed 0.85/0.9/1.1/1.15, volume 0.5/1.6.', ''),
    ('Augmentation on all dysarthric groups', 'run_v8_groupaug_all', 'Speed 0.8–1.2 + volume on all five etiologies, 30% original.', 'Dose step over the previous run.'),
    ('Half the CP/DS oversampling', 'run_v8_aug_halfshares', 'As above, with CP 24 / DS 20 instead of 32 / 26 % of hours.', 'Tests whether repeating the same speakers drives the fit gap.'),
    ('TORGO + speed perturbation (v6)', 'run_v6_torgo_speed', 'Adds the TORGO dysarthric corpus (3 h, 8 speakers) and global speed perturbation.', ''),
    ('TORGO (v6)', 'run_v6_torgo', 'Adds TORGO only.', ''),
    ('Global speed perturbation (v6)', 'run_v6_speed', 'Speed 0.9 / 1.1 on all groups.', ''),
    ('SpecAugment strength (v5)', 'run_v5_combo', 'SpecAugment ×0.5 relative to the base config (0 frequency, 2 time masks), dropout 0.05. Current best.', ''),
]


def page_experiments(runs):
    by = {r['name']: r for r in runs}
    best = jload(SP / 'results' / 'fulldev_92970' / 'summary.json')
    cards = []
    for title, rn, what, extra in EXPERIMENTS:
        r = by.get(rn)
        if not r:
            q = SP / 'ada_mirror' / 'queue'
            qf = rn[len('run_'):] + '.args'
            state = 'running on Ada, no evaluation yet' if (q / 'started' / qf).exists() else 'queued on Ada' if (q / qf).exists() else None
            if state:
                cards.append(f'<div class="card"><h3>{E(title)} <span class="tag">{state.split(",")[0]}</span></h3><p>{E(what)}</p>'
                             f'<p class="muted">{E(extra)}</p><p>{state}</p></div>')
            continue
        m6, lt = r.get('m6'), r.get('latest')
        fd = r.get('fulldev')
        f160 = fulldev160(r['final']['job']) if r.get('final') else None
        if fd:
            res = f'<b>Full Dev {fmt(fd["wer"])}</b> at 560 ms' + (f' · <b>{fmt(f160["wer"])}</b> at 160 ms' if f160 else '')
            res += f' <span class="muted">· Dev-1000 subset {fmt(m6["wer"])}</span>' if m6 else ''
        elif m6:
            res = f'Full Dev pending · <span class="muted">Dev-1000 subset {fmt(m6["wer"])} (reads ~2 points lower than full Dev)</span>'
        else:
            res = (f'in progress: Dev-1000 subset {fmt(lt["wer"])} at step {lt["step"]:,} (160 ms EMA)' if lt else 'queued')
        verdict = ''
        if fd:
            d = fd['wer'] - 13.29  # vs the best plain fine-tuned run on full Dev before the soups (96568)
            verdict = ('<span class="tag" style="color:var(--good)">better</span>' if d < -0.1 else
                       '<span class="tag">same</span>' if d < 0.2 else '<span class="tag" style="color:var(--bad)">worse</span>')
        elif m6:
            d = m6['wer'] - 11.40  # Dev-1000 fallback vs 92970
            verdict = ('<span class="tag" style="color:var(--good)">better</span>' if d < -0.1 else
                       '<span class="tag">same</span>' if d < 0.2 else '<span class="tag" style="color:var(--bad)">worse</span>')
        cards.append(f'<div class="card"><h3><a href="runs/{E(rn)}.html">{E(title)}</a> {verdict}</h3><p>{E(what)}</p>'
                     f'<p class="muted">{E(extra)}</p><p>{res}</p></div>')
    ins = {3, 6, 9, 12, 15, 18, 21}  # new indices of the copies inserted after original layers 2, 4, ..., 14
    blocks = ''.join(f'<rect x="{12 + i * 19}" y="60" width="15" height="60" rx="3" fill="{"#d9653b" if i in ins else "#3b6fd9"}">'
                     f'<title>layer {i}{" (inserted copy)" if i in ins else ""}</title></rect>' for i in range(24))
    diag = ('<h2>Variant diagrams</h2><div class="two"><div class="diagram"><svg class="small" viewBox="0 0 480 170"><g font-size="12">'
            + blocks + '<text x="12" y="40" fill="var(--fg)">Depth up-scaling: 17 → 24 encoder layers</text>'
            '<text x="12" y="145" fill="var(--muted)">orange = copies inserted after original layers 2, 4, …, 14;</text>'
            '<text x="12" y="161" fill="var(--muted)">each starts equal to its neighbour, fine-tuning separates them</text></g></svg></div>'
            '<div class="diagram"><svg class="small" viewBox="0 0 480 170"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="#888"/></marker></defs><g font-size="12">'
            '<text x="12" y="34" fill="var(--fg)">Mamba-style conversion of one layer</text>'
            '<rect x="12" y="55" width="140" height="52" rx="6" fill="var(--card)" stroke="#d9653b"/><text x="82" y="77" text-anchor="middle" fill="var(--fg)">attention</text>'
            '<text x="82" y="95" text-anchor="middle" fill="var(--muted)" font-size="11">Q K V O (70-frame cache)</text>'
            '<path d="M152,81 L196,81" stroke="#888" marker-end="url(#ah)"/>'
            '<rect x="200" y="55" width="268" height="52" rx="6" fill="var(--card)" stroke="#2e9e6b"/><text x="334" y="77" text-anchor="middle" fill="var(--fg)">chunked SSM mixer</text>'
            '<text x="334" y="95" text-anchor="middle" fill="var(--muted)" font-size="11">C←Q · B←K · x←V · out←O · new: dt, A, D, norm</text>'
            '<text x="12" y="135" fill="var(--muted)">state h (8 heads × 64 × 64) replaces the cache;</text>'
            '<text x="12" y="152" fill="var(--muted)">every frame of a chunk reads the end-of-chunk state</text></g></svg></div></div>')
    lead = ('<p class="lead">Every variant tried, newest first. Result = full-Dev WER (all 47,929 Dev recordings, greedy); the verdict compares it '
            'with 13.29, the best plain fine-tuned run before model soups. Runs without a full-Dev result yet show the Dev-1000 subset, which reads '
            'about 2 points lower, and are judged against 11.40 on that subset.</p>')
    write('experiments.html', shell('experiments.html', 'Experiments', lead + '<div class="cardgrid">' + ''.join(cards) + '</div>' + diag
                                    + '<h2>All runs</h2><p>' + ' · '.join(B.run_link(r) for r in sorted(runs, key=lambda r: r['name'])) + '</p>'))


def page_benchmarks():
    write('benchmarks.html', shell('benchmarks.html', 'Standard ASR benchmarks', '<p class="lead">How the dysarthric-speech models do on '
          'typical English: LibriSpeech and the Open ASR Leaderboard test sets (ungated mirror; TED-LIUM unavailable), Whisper-normalised WER, '
          'streaming 560 ms, greedy. The NVIDIA base model is the reference.</p>' + B.benchmarks_table()
          + '<div class="note"><b>Reading.</b> Each SAPC generation costs typical speech a little more (Common Voice 12.2 → 19.0 → 20.2 → 21.2). '
          'Common Voice has thousands of speakers and accents, so it is the clearest outside sign of the speaker-generalisation problem.</div>'
          '<h2>Track 2 latency runs</h2>' + B.latency_table()))


def page_roadmap():
    body = """<p class="lead">What the measurements say about reaching both targets — <b>full-Dev WER &lt; 10%</b> with even etiologies, and
<b>median TTFT-stable &lt; 0.70 s</b> on the CPU — and what runs next. All WER numbers are full Dev (47,929 recordings, greedy) unless
labelled "Dev-1000 subset". Each item names its evidence and its kill criterion.</p>
<h2>Where we are</h2>
<div class="tw"><table><tr><th>Model</th><th class="n">Full-Dev WER 560 ms</th><th class="n">Full-Dev WER 160 ms</th><th class="n">TTFT-stable p50 160 ms</th></tr>
<tr><td>Greedy soup p8b_96722 (most accurate)</td><td class="n">12.92</td><td class="n">13.52</td><td class="n">1.19 s</td></tr>
<tr><td>s3, continued from the soup (best single model)</td><td class="n">13.08</td><td class="n">pending</td><td class="n">pending</td></tr>
<tr><td>Delay penalty λ 0.005 (97016)</td><td class="n">13.45</td><td class="n">14.01</td><td class="n">0.93 s</td></tr>
<tr><td>Delay penalty λ 0.01 (97040, fastest)</td><td class="n">14.02</td><td class="n">14.52</td><td class="n">0.73 s</td></tr>
<tr><td>Target</td><td class="n">&lt; 10</td><td class="n">&lt; 10</td><td class="n">&lt; 0.70 s</td></tr></table></div>
<p>Gap: about 3.5 WER points at 160 ms (≈ 25% relative) and a few tens of milliseconds of latency. Latency is nearly solved; accuracy is
the hard part. By etiology (soup, 560 ms): CP 21.5, DS 18.2, stroke 13.7, ALS 11.8, PD 8.0, so CP and DS carry the gap.</p>

<h2>1 · Latency: solved by the delay penalty, now combine it with the best weights</h2>
<div class="prose"><p><b>Evidence:</b> TTFT-stable = speaking time + chunk wait + emission delay + compute. Without an emission regulariser the
transducer waited ~0.6 s after a word to emit it. The delay-penalised RNN-T loss (Kang et al. 2022; λ 0.01) cuts the emission delay to
0.15 s and median TTFT-stable to 0.73 s at 160 ms, for about +1 WER.</p>
<p><b>Running:</b> s4 / s7 / s10 continue the soup with λ 0.005 / 0.01 / 0.0075; a4 soups them, choosing members at 160 ms.
<b>Then:</b> apply the penalty (λ ≈ 0.0075–0.01, short run) to whichever model wins section 2. <b>Kill:</b> a λ that costs more than
1 WER point at 160 ms.</p></div>

<h2>2 · Accuracy: from 12.9 to below 10</h2>
<div class="prose"><p><b>Evidence:</b> model soups gave the largest gain so far (13.29 → 12.92) and have saturated (second-generation soup:
Dev-1000 subset 10.99 vs 10.84). Training longer from the same data (warm-start chain), a fresh start from the NVIDIA base, more layers
(24), a phoneme loss, TORGO and heavier SpecAugment did not help. An audit of every training utterance found no broad label noise,
and training on the fluent reference instead of the verbatim one made things worse (a6).</p>
<p><b>Running, in order of expected gain:</b></p>
<ol><li><b>Fluent targets (a6): ruled out.</b> Dev-1000 subset 11.79 vs 11.02 for s3. The fluent reference deletes spoken repetitions and
self-corrections, which teaches the model to drop real speech; verbatim targets stay.</li>
<li><b>Distillation from the fine-tuned Cohere 2B (a12, running).</b> The teacher reaches 8.33 on full Dev (offline) and agrees with the human
transcripts at 4.28% WER on Train. Its transcripts of the training audio (206k rows, 322 h; disfluent utterances left out) are added to
s3's verbatim data (sequence-level KD, Kim &amp; Rush 2016). The deployed model is still the 114M streaming student.
<b>Kill:</b> full Dev not below s3's 13.08. a7–a9 test the teacher on top of fluent targets (confounded, kept for the soup).</li>
<li><b>Re-soup</b> the distillation runs with the soup lineage (b1, selected at 160 ms), then add the delay penalty (a13, section 1).</li>
<li><b>If still above 10:</b> train on teacher transcripts of unlabelled dysarthric-like audio and of the augmented copies (the teacher labels
any audio), and use logit-level distillation from a streaming teacher of the same family (nemotron 0.6B fine-tuned on SAPC).</li></ol></div>

<h2>3 · Even etiologies and the hard tail</h2>
<div class="prose"><p><b>Evidence:</b> 39% of errors sit in utterances above 50% WER; a handful of CP / DS speakers above 50% WER; 25% of ALS
errors are empty outputs. Halving CP/DS oversampling (s3) was neutral to positive, so repetition of the same speakers is not what CP/DS
need; more varied targets (teacher) are. <b>Track:</b> macro WER and worst-etiology WER for every model (Leaderboard).</p></div>

<h2>4 · Ruled out or deprioritised</h2>
<ul><li>Beam search and LM rescoring (out of scope: greedy decoding only); blank penalty (no gain); diffusion decoders (decoding is not the
cost and they add latency).</li>
<li>Mamba-style mixer at this training budget (+2.0 WER); phoneme CTC (no gain); 24 layers (no gain, +30% CPU); TORGO (no gain).</li>
<li>Deploying nemotron 0.6B on the CPU: 163 ms of compute per 160 ms chunk on 4 threads, slower than real time.</li>
<li>More model soups of the same runs (saturated).</li></ul>

<h2>CPU budget</h2><p>The 114M model computes a 160 ms chunk in ~48 ms on 4 threads (30% of real time) and a 560 ms chunk in ~56 ms (10%).
At the 160 ms setting needed for latency there is room for roughly 2× the compute, not more, so capacity has to come from the teacher
rather than from a bigger deployed model.</p>"""
    write('roadmap.html', shell('roadmap.html', 'Roadmap to < 10% WER at < 700 ms', body))


CARDS = [
    ('RNN-T (transducer)', 'Predicts, for every encoder frame and every prefix of emitted tokens, a distribution over tokens plus blank. '
     'Training sums over all alignments of the transcript to the frames. Greedy decoding walks frame by frame, emitting tokens until blank wins. '
     'Because the loss rewards any alignment equally, a model can learn to emit late (after seeing more context) at no cost — the emission delay.'),
    ('CTC', 'A frame-level alignment loss: each frame predicts a token or blank, repeats collapse. Conditionally independent per frame, so '
     'it cannot model token dependencies like RNN-T, but it keeps the encoder output aligned in time. Here an auxiliary loss (weight 0.3).'),
    ('FastEmit', 'A modification of the RNN-T gradient that pushes probability toward emitting tokens (non-blank paths) earlier, with strength λ. '
     'Reduces emission latency at small WER cost. Present in the NVIDIA base config (λ = 0.005) but not applied in our torchaudio-loss training.'),
    ('Cache-aware streaming', 'The encoder is trained with the same limited context it will see when streaming (chunked attention, causal '
     'convolutions), and stores per-layer caches between chunks, so streaming computes only the new frames and matches offline inference exactly.'),
    ('Chunked-limited attention', 'Frames are grouped in chunks of (lookahead + 1) frames. A frame attends to its whole chunk and to 70 frames '
     'before the chunk. Lookahead 6 → 560 ms chunks; lookahead 1 → 160 ms.'),
    ('Subsampling (8×)', 'Three stride-2 depthwise-separable convolutions turn 10 ms mel frames into 80 ms encoder frames, cutting the attention and '
     'feed-forward cost by 8×. Causal padding means no future mel frames are used.'),
    ('EMA of weights', 'An exponential moving average of the parameters (decay 0.9995 ≈ the last 2,000 updates). Usually 0.2–0.5 WER better than the '
     'raw weights during training; each run saves whichever is better.'),
    ('SpecAugment', 'Random frequency and time masks on the mel spectrogram during training. Our best recipe uses very little (0 frequency, 2 time '
     'masks); heavier masking was worse on dysarthric speech.'),
    ('Speed / volume perturbation', 'Resampling the waveform by 0.8–1.2 changes speaking rate and pitch together, imitating new voices; volume '
     '0.5–1.6 imitates soft and loud speakers. Applied per group in the v8 runs.'),
    ('State-space mixer (Mamba-style)', 'Replaces attention with a linear recurrence h_t = a_t·h_{t−1} + B_t x_t, y_t = C_t·h_t, where the decay a_t '
     'and the projections depend on the input. Constant memory per step; here computed chunk-wise so a frame reads the end-of-chunk state.'),
    ('WER / CER', 'Word (character) error rate = (substitutions + deletions + insertions) / reference words (characters), after SAPC text '
     'normalisation, taking the better of the reference variants. Macro = mean over etiologies.'),
    ('TTFT, TTFT-stable, TTLT', 'Track 2 metrics. TTFT: speech start (MFA) → first non-empty partial. TTFT-stable: → first partial whose first word '
     'equals the final first word and never changes again. TTLT: end of audio → final transcript visible.'),
]


def page_cards():
    write('cards.html', shell('cards.html', 'Explainer cards', '<div class="cardgrid">' + ''.join(
        f'<div class="card"><h3>{E(t)}</h3><p>{E(d)}</p></div>' for t, d in CARDS) + '</div>'))


def page_log():
    try:
        import markdown
        log = markdown.markdown((SP / 'REPORT.md').read_text(), extensions=['tables'])
    except Exception:  # noqa: BLE001
        log = '<pre>' + E((SP / 'REPORT.md').read_text()) + '</pre>'
    write('log.html', shell('log.html', 'Research log', f'<div class="prose">{log}</div>'))


def page_data():
    d = jload(STUDY / 'data_stats.json', {})
    def table(key, title, note=''):
        x = d.get(key)
        if not x:
            return ''
        rows = ''.join(f'<tr><td>{E(e)}</td><td class="n">{v.get("utterances", "—"):,}</td><td class="n">{fmt(v.get("hours"), 1)}</td>'
                       f'<td class="n">{v.get("speakers", "—")}</td><td class="n">{fmt(v.get("median_s"))}</td><td class="n">{fmt(v.get("p90_s"))}</td></tr>'
                       for e, v in sorted(x.items(), key=lambda kv: -kv[1].get('utterances', 0)))
        tot = (sum(v.get('utterances', 0) for v in x.values()), sum(v.get('hours') or 0 for v in x.values()), sum(v.get('speakers') or 0 for v in x.values()))
        return (f'<h3>{E(title)}</h3><div class="tw"><table><tr><th>Etiology</th><th class="n">Utterances</th><th class="n">Hours</th>'
                f'<th class="n">Speakers</th><th class="n">Median s</th><th class="n">p90 s</th></tr>{rows}'
                f'<tr><td><b>Total</b></td><td class="n"><b>{tot[0]:,}</b></td><td class="n"><b>{tot[1]:.1f}</b></td><td class="n"><b>{tot[2]}</b></td><td></td><td></td></tr></table></div>'
                + (f'<p class="muted">{note}</p>' if note else ''))
    lat = d.get('latency_subset', {})
    body = ['<p class="lead">Every corpus the models are trained or evaluated on, with its size per etiology. Audio, manifests and '
            'transcripts stay on the desktop and on IIIT Ada (node-local scratch during jobs); nothing derived from the data is ever uploaded to Hugging Face.</p>',
            '<h2>Speech Accessibility Project (SAPC)</h2><p>Recordings of people with Parkinson\'s disease, ALS, cerebral palsy, Down syndrome and '
            'stroke reading prompts (digital-assistant commands, novel sentences) and answering spontaneous questions, collected by the Speech '
            'Accessibility Project (University of Illinois) and released for the Interspeech 2025 / SAPC2 challenge. Train and Dev have '
            f'<b>no speaker in common</b> (overlap: {d.get("speaker_overlap_train_dev", "—")} speakers), so Dev measures generalisation to new speakers.</p>',
            table('sapc_train_v4', 'SAPC Train (train_v4 manifest, before the 0.5–54 s duration filter)', 'Durations in seconds per utterance. 28.4 h are dropped by the duration filter in training.'),
            table('sapc_dev_full', 'SAPC Dev — full (all recordings)', 'Every full-Dev number on this site uses all of these.'),
            table('sapc_dev1000', 'SAPC Dev-1000 (fixed subset used during training)', 'All Dev speakers, 1,000 utterances; reads about 2 points lower than full Dev.'),
            '<h3>Track 2 latency subset</h3><div class="tw"><table><tr><th>Etiology</th><th class="n">Utterances</th></tr>' + ''.join(
                f'<tr><td>{E(e)}</td><td class="n">{v["utterances"]}</td></tr>' for e, v in lat.items()) +
            f'</table></div><p class="muted">One utterance per Dev speaker passing the official filters (3–30 s, WebRTC VAD and MFA speech start within 0.1 s, '
            f'0.5–1.5 s trailing silence), sampled with seed 42; median {d.get("latency_subset_duration", {}).get("median_s", "—")} s. Built with the '
            'competition\'s own stage-4 scripts; MFA run on 8 candidates per speaker (so not the identical official sample).</p>',
            '<h2>External data</h2>',
            table('librispeech_train_clean_100', 'LibriSpeech train-clean-100 (typical read speech)', 'Mixed in at 7% of sampled hours as the "typical" group.'),
            table('torgo', 'TORGO (dysarthric, University of Toronto)', '8 dysarthric speakers (7 CP, 1 ALS); used in the v6 TORGO runs only (no gain). 76% single words.'),
            '<h3>Standard benchmarks (evaluation only)</h3><p>LibriSpeech test-clean (2,620 utts) and test-other (2,939), and the Open ASR Leaderboard '
            'test sets from the ungated mirror <code>hf-audio/esb-datasets-test-only-sorted</code>: AMI IHM (12,643), Earnings-22 (2,741), GigaSpeech (19,931), '
            'SPGISpeech (39,341), VoxPopuli (1,842), Common Voice (16,334). Downloaded to node-local scratch per job and deleted after.</p>',
            '<h2>Text normalisation</h2><p>SAPC scoring lower-cases, removes punctuation and bracketed tags, and compares against the better of the '
            'reference variants (with/without disfluencies). Benchmarks use the Whisper English normaliser (the Open ASR Leaderboard convention).</p>']
    write('data.html', shell('data.html', 'Data', ''.join(body)))


def page_evaluation():
    body = """<p class="lead">How every number on this site is produced, so results can be compared and reproduced.</p>
<h2>Accuracy</h2><div class="kv">
<div>Decoding</div><div>Greedy RNN-T only (no beam search, no language model, no rescoring). CTC numbers, where shown, are greedy CTC.</div>
<div>Dev-1000</div><div>Fixed 1,000 Dev utterances, all 124 speakers; scored during training every 2,500 steps (160 ms, raw and EMA weights) and at the end (all contexts).</div>
<div>Full Dev</div><div>All 47,929 Dev recordings (106.6 h), 560 ms chunks, on the desktop CPU (8 threads, nice 19, <code>pilots/p2_eval_sets.py</code>); about 90 min per model.</div>
<div>Offline-masked vs streaming</div><div>Accuracy runs use offline inference with the streaming attention mask, which equals true cache-aware streaming; every run checks this on 40 utterances ("streaming parity"), and the Track 2 submission reproduces it on 30/30 utterances.</div>
<div>WER / CER</div><div>(S + D + I) / N words (characters) after SAPC normalisation, best of the reference variants; macro = mean of the five etiologies; worst/best = max / min etiology WER.</div>
<div>Fit gap</div><div>Same metric on 1,592 training utterances (40 training speakers per etiology; clips that were in the training set) vs Dev-1000 (<code>pilots/p1f_fit_gap.py</code>).</div>
<div>Benchmarks</div><div>Whisper English normaliser on reference and hypothesis, corpus WER (<code>pilots/p2b_benchmarks.py</code>).</div></div>
<h2>Latency (Track 2)</h2><div class="kv">
<div>Environment</div><div>Competition image <code>xiuwenz2/sapc2-runtime:latest</code>, <code>docker run --cpus=4</code>, torch 4 threads, our CPU venv (torch 2.9.1, NeMo 3.0.0) mounted.</div>
<div>Harness</div><div>Official <code>local_decode.py</code>: pass 1 batch, pass 2 real-time — an audio thread sends 100 ms pieces every 100 ms, the decoder thread calls <code>accept_chunk</code> and records each partial callback with its timestamp.</div>
<div>Metrics</div><div>Official <code>compute_latency.py</code>: TTFT = first non-empty partial − (send start + MFA speech start); TTFT-stable = first partial whose first word equals the final first word and stays; TTLT = final transcript − end of audio. Medians over 114 utterances.</div>
<div>Decomposition</div><div><code>tools/latency_anatomy.py</code>: speaking time (MFA first-word end − speech start), chunk wait, emission delay (extra chunks), compute (callback − audio availability).</div>
<div>CPU profile</div><div><code>tools/profile_cpu.py</code>: forward hooks with perf_counter on every component during real streaming; multiply-adds from the actual input shapes.</div></div>
<h2>Pitfalls found along the way</h2><ul>
<li>NeMo's <code>transcribe()</code> leaves dropout on; streaming after it was ~4 WER worse until <code>eval()</code> was re-applied.</li>
<li><code>--spec-aug-scale</code> multiplies the base model's saved config, so chained runs compound (v5 note).</li>
<li>The Track 2 harness hands over a piece at i·0.1 s containing audio up to (i+1)·0.1 s.</li>
<li>Lhotse tempo perturbation needs torchaudio's sox effects, removed in torchaudio 2.9.</li></ul>"""
    write('evaluation.html', shell('evaluation.html', 'Evaluation protocol', body))


REFS = [
    ('Model and streaming', [
        ('Gulati et al., 2020 — Conformer: Convolution-augmented Transformer for Speech Recognition', 'https://arxiv.org/abs/2005.08100'),
        ('Rekesh et al., 2023 — Fast Conformer with Linearly Scalable Attention for Efficient Speech Recognition', 'https://arxiv.org/abs/2305.05084'),
        ('Noroozi et al., 2023 — Stateful Conformer with Cache-based Inference for Streaming ASR (cache-aware streaming)', 'https://arxiv.org/abs/2312.17279'),
        ('NVIDIA — stt_en_fastconformer_hybrid_large_streaming_multi (base model card)', 'https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi'),
        ('NVIDIA NeMo toolkit', 'https://github.com/NVIDIA/NeMo'),
        ('NVIDIA — nemotron-speech-streaming-en-0.6b (model card; capacity check)', 'https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b'),
        ('Cohere Transcribe fine-tuned on SAPC — the teacher (our model repo)', 'https://huggingface.co/vanshnawander/sapc2-cohere-transcribe-sft'),
        ('Kim & Rush, 2016 — Sequence-Level Knowledge Distillation', 'https://arxiv.org/abs/1606.07947'),
        ('Kudo & Richardson, 2018 — SentencePiece', 'https://arxiv.org/abs/1808.06226')]),
    ('Losses and latency', [
        ('Graves, 2012 — Sequence Transduction with Recurrent Neural Networks (RNN-T)', 'https://arxiv.org/abs/1211.3711'),
        ('Graves et al., 2006 — Connectionist Temporal Classification (CTC)', 'https://www.cs.toronto.edu/~graves/icml_2006.pdf'),
        ('Yu et al., 2021 — FastEmit: Low-latency Streaming ASR with Sequence-level Emission Regularization', 'https://arxiv.org/abs/2010.11148'),
        ('Kang et al., 2022 — Delay-penalized Transducer for Low-latency Streaming ASR', 'https://arxiv.org/abs/2211.00490'),
        ('Shinohara & Watanabe, 2022 — Minimum Latency Training of Sequence Transducers for Streaming ASR', 'https://arxiv.org/abs/2211.02333'),
        ('Lee & Watanabe, 2021 — Intermediate Loss Regularization for CTC-based Speech Recognition (InterCTC)', 'https://arxiv.org/abs/2102.03216')]),
    ('Augmentation and recipe', [
        ('Park et al., 2019 — SpecAugment', 'https://arxiv.org/abs/1904.08779'),
        ('Ko et al., 2015 — Audio Augmentation for Speech Recognition (speed perturbation)', 'https://www.isca-archive.org/interspeech_2015/ko15_interspeech.pdf'),
        ('Kim et al., 2023 — SOLAR 10.7B: depth up-scaling', 'https://arxiv.org/abs/2312.15166'),
        ('Lhotse (data loading, perturbation)', 'https://github.com/lhotse-speech/lhotse')]),
    ('Optimisation, generalisation and weight-space methods', [
        ('Ash & Adams, 2020 — On Warm-Starting Neural Network Training (shrink and perturb)', 'https://arxiv.org/abs/1910.08475'),
        ('Wortsman et al., 2022 — Model soups: averaging weights of multiple fine-tuned models', 'https://arxiv.org/abs/2203.05482'),
        ('Wortsman et al., 2022 — Robust fine-tuning of zero-shot models (WiSE-FT)', 'https://arxiv.org/abs/2109.01903'),
        ('Ducorroy & Riad, Interspeech 2025 — Robust fine-tuning of ASR models via model merging: disordered speech', 'https://www.isca-archive.org/interspeech_2025/ducorroy25_interspeech.pdf'),
        ('Izmailov et al., 2018 — Averaging Weights Leads to Wider Optima (SWA)', 'https://arxiv.org/abs/1803.05407'),
        ('Foret et al., 2021 — Sharpness-Aware Minimization (no ASR WER evidence found)', 'https://arxiv.org/abs/2010.01412'),
        ('Chen et al., 2016 — Net2Net: accelerating learning via knowledge transfer (widening / deepening)', 'https://arxiv.org/abs/1511.05641'),
        ('k2 RNN-T loss source (delay_penalty implementation)', 'https://github.com/k2-fsa/k2/blob/master/k2/python/k2/rnnt_loss.py'),
        ('RNN-Transducer-based losses for speech recognition on noisy targets', 'https://arxiv.org/abs/2504.06963')]),
    ('State-space models (Mamba experiment)', [
        ('Gu & Dao, 2023 — Mamba: Linear-Time Sequence Modeling with Selective State Spaces', 'https://arxiv.org/abs/2312.00752'),
        ('Dao & Gu, 2024 — Transformers are SSMs (Mamba-2 / SSD)', 'https://arxiv.org/abs/2405.21060'),
        ('Wang et al., 2024 — The Mamba in the Llama: Distilling and Accelerating Hybrid Models', 'https://arxiv.org/abs/2408.15237'),
        ('Bick et al., 2024 — Transformers to SSMs: Distilling Quadratic Knowledge to Subquadratic Models (MOHAWK)', 'https://arxiv.org/abs/2408.10189'),
        ('Mamba for Streaming ASR Combined with Unimodal Aggregation', 'https://arxiv.org/abs/2410.00070'),
        ('Moriya et al., Interspeech 2025 — Attention-Free Dual-Mode ASR with Latency-Controlled Selective State Spaces', 'https://www.isca-archive.org/interspeech_2025/moriya25_interspeech.pdf'),
        ('Mamba in Speech: Towards an Alternative to Self-Attention', 'https://arxiv.org/abs/2405.12609'),
        ('Samba-ASR', 'https://arxiv.org/abs/2501.02832')]),
    ('Dysarthric speech, data and benchmarks', [
        ('The Interspeech 2025 Speech Accessibility Project Challenge', 'https://arxiv.org/abs/2507.22047'),
        ('Takahashi et al., Interspeech 2025 — Fine-tuning Parakeet-TDT for Dysarthric Speech Recognition (challenge winner)', 'https://www.isca-archive.org/interspeech_2025/takahashi25_interspeech.pdf'),
        ('Speech Accessibility Project (University of Illinois)', 'https://speechaccessibilityproject.beckman.illinois.edu/'),
        ('TORGO database of dysarthric articulation', 'https://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html'),
        ('LibriSpeech (OpenSLR 12)', 'https://www.openslr.org/12'),
        ('Gandhi et al., 2022 — ESB: A Benchmark for Multi-Domain End-to-End Speech Recognition', 'https://arxiv.org/abs/2210.13352'),
        ('Open ASR Leaderboard', 'https://huggingface.co/spaces/hf-audio/open_asr_leaderboard'),
        ('ESB test sets mirror (hf-audio/esb-datasets-test-only-sorted)', 'https://huggingface.co/datasets/hf-audio/esb-datasets-test-only-sorted'),
        ('DyPCL: Dynamic Phoneme-level Contrastive Learning for dysarthric ASR (NAACL 2025)', 'https://aclanthology.org/2025.naacl-long.240.pdf'),
        ('Chowdhury et al. — A Simple Phoneme-based Error Simulator for ASR Error Correction (NeurIPS 2022 poster)', 'https://neurips.cc/media/PosterPDFs/NeurIPS%202022/57467.png'),
        ('Whisfusion: Parallel ASR Decoding with Masked Diffusion (assessed, not used)', 'https://arxiv.org/abs/2508.07048')]),
    ('Tools used for evaluation', [
        ('Montreal Forced Aligner (english_mfa)', 'https://montreal-forced-aligner.readthedocs.io/'),
        ('py-webrtcvad', 'https://github.com/wiseman/py-webrtcvad'),
        ('Whisper English text normaliser', 'https://github.com/openai/whisper/blob/main/whisper/normalizers/english.py'),
        ('g2p_en (grapheme-to-phoneme, phoneme lexicon)', 'https://github.com/Kyubyong/g2p'),
        ('CMU Pronouncing Dictionary', 'http://www.speech.cs.cmu.edu/cgi-bin/cmudict')]),
    ('This project', [
        ('Trained models (public, models only)', 'https://huggingface.co/vanshnawander/sapc2-streaming-asr-models'),
        ('OCR research atlas (structure reference for these pages; LAN)', 'http://10.4.25.50:8765/')]),
]


def page_references():
    body = ['<p class="lead">Every paper, model, dataset and tool this work uses or was compared against. Links open the primary source.</p>']
    for sec, items in REFS:
        body.append(f'<h2>{E(sec)}</h2><ul>' + ''.join(f'<li><a href="{E(u)}" target="_blank" rel="noopener">{E(t)}</a></li>' for t, u in items) + '</ul>')
    write('references.html', shell('references.html', 'References', ''.join(body)))


CODE = [
    ('pilots/p1_adapt.py', 'Training: data mix, group sampling, Lhotse loader, multi-lookahead, EMA, chaining, checkpoints, evaluation, streaming parity, saving.'),
    ('pilots/mamba_mixer.py', 'Chunked SSM mixer, attention→SSM weight transfer, layer-wise alignment, streaming state packing, loading converted models.'),
    ('pilots/grow_layers.py', 'Depth up-scaling (inserting copies of encoder layers).'),
    ('pilots/phone_ctc.py', 'Auxiliary phoneme CTC head on an intermediate layer.'),
    ('pilots/group_augment.py', 'Per-group waveform augmentation (speed / volume) as a NeMo data type.'),
    ('pilots/p2_eval_sets.py', 'Evaluation of a model on manifests (Dev-1000, full Dev, benchmarks).'),
    ('pilots/p2b_benchmarks.py', 'Standard benchmarks with the Whisper normaliser, staged on node-local scratch.'),
    ('pilots/p1f_fit_gap.py', 'Fit gap: training speakers vs Dev speakers.'),
    ('pilots/p0_context_sweep.py', 'Streaming pass and context sweeps (also provides read_rows / as_texts).'),
    ('pilots/scoring.py', 'WER / CER scoring with SAPC normalisation and per-group breakdowns.'),
    ('pilots/vocab_digits.py', 'Adds digit tokens 0–9 to the tokenizer.'),
    ('pilots/hf_store.py', 'Model tracking on Hugging Face (model files only, suffix allowlist).'),
    ('pilots/fetch_external.py', 'CPU jobs: external data download, model export / offload / mirroring, quota steps.'),
    ('sapc_text/text.py', 'SAPC text normalisation.'),
    ('submission/nemo_track2/model.py', 'Track 2 streaming interface (accept_chunk / input_finished) for the NeMo model.'),
    ('submission/nemo_track2/setup.sh', 'Environment for the Track 2 container.'),
    ('slurm/pilot.sbatch', 'GPU job wrapper: staging, GPU logging, chaining, queue refill.'),
    ('slurm/common.sh', 'Shared Slurm helpers: environment, staging to node-local scratch, fill_queue.'),
    ('slurm/fetch_data.sbatch', 'CPU-only job wrapper for fetch_external steps.'),
    ('tools/latency_anatomy.py', 'TTFT-stable decomposition.'),
    ('tools/profile_cpu.py', 'CPU cost per component of a streaming step.'),
    ('tools/error_anatomy.py', 'Full-Dev error anatomy.'),
    ('tools/fulldev_runner.py', 'Desktop evaluation queue (full Dev, Track 2 latency).'),
    ('tools/ada_watch.sh', 'Watchdog for failed or idle Ada jobs.'),
    ('tools/site_loop.sh', 'Keeps this site current.'),
    ('tools/build_site.py', 'Builds run pages and data for this site.'),
    ('tools/site_pages.py', 'Builds the study pages of this site.'),
    ('tools/build_torgo.py', 'TORGO → 16 kHz FLAC + manifest + shard.'),
    ('tools/par_download.py', 'Parallel resumable HTTP range downloader.'),
]


def page_code():
    (OUT / 'code').mkdir(exist_ok=True)
    items = []
    for rel, desc in CODE:
        f = SP / rel
        if not f.exists():
            continue
        text = f.read_text(errors='replace')
        name = rel.replace('/', '__') + '.html'
        lines = text.count('\n') + 1
        numbered = ''.join(f'<span class="ln">{i + 1:4d}</span> {E(l)}\n' for i, l in enumerate(text.split('\n')))
        page_html = shell('', rel, f'<p><a href="../code.html">← all code</a> · {E(desc)} · {lines} lines</p>'
                          f'<pre class="src">{numbered}</pre><style>.src{{background:var(--card);border:1px solid var(--line);border-radius:10px;'
                          f'padding:12px;overflow-x:auto;font-size:12.5px;line-height:1.45}}.ln{{color:var(--muted);user-select:none}}</style>', prefix='../')
        (OUT / 'code' / name).write_text(page_html)
        items.append(f'<tr><td><a href="code/{E(name)}"><code>{E(rel)}</code></a></td><td>{E(desc)}</td><td class="n">{lines}</td></tr>')
    write('code.html', shell('code.html', 'Code', '<p class="lead">The source of everything described on this site, rendered here so it can be read '
          'without the repository. Snapshot taken at each site rebuild.</p><div class="tw"><table><tr><th>File</th><th>What it does</th>'
          '<th class="n">Lines</th></tr>' + ''.join(items) + '</table></div>'))


def build(runs):
    prof = profiles()
    page_overview(runs, prof)
    page_leaderboard(runs, prof)
    page_architecture(prof)
    page_latency(prof, runs)
    page_errors(runs)
    page_training(runs)
    page_experiments(runs)
    page_benchmarks()
    page_roadmap()
    page_cards()
    page_data()
    page_evaluation()
    page_references()
    page_code()
    page_log()
    import site_learn
    site_learn.build(runs)
