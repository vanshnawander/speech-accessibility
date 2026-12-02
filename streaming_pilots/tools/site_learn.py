"""The "Learn" section of the results site: a course that explains the whole system in depth, for
someone who has to teach and present it. Chapters 0-5 (foundations) live here; site_learn2.py holds
time / optimisation / training / methods / TTS / teaching kit; site_models.py the model family tree.

Rules for this section:
  - every number comes from a result file at build time (model_facts.json, profile_*.json,
    latency_anatomy_*.json, opt_probe.json, run summaries) or is marked as an estimate / not measured;
  - plain language first, then the exact detail; each chapter ends with a one-minute summary and
    questions with answers.
"""
import build_site as B
import site_pages as S

E, fmt, jload = B.E, B.fmt, B.jload
SP, OUT = B.SP, B.OUT
STUDY = SP / 'results' / 'study'

CHAPTERS = [
    ('learn.html', 'Start here', 'The story in one page and the reading order.'),
    ('learn_problem.html', '1 · The task and the metrics', 'What we are building, for whom, and exactly how it is scored.'),
    ('learn_features.html', '2 · From sound to features', 'Samples, frames, the log-mel spectrogram, with shapes.'),
    ('learn_encoder.html', '3 · The encoder', 'Subsampling and the 17 Conformer layers, module by module.'),
    ('learn_streaming.html', '4 · Streaming and caches', 'Chunked attention, the caches, the chunk schedule, lookahead.'),
    ('learn_transducer.html', '5 · Transducer and decoding', 'RNN-T, the loss lattice, greedy decoding, emission delay.'),
    ('learn_time.html', '6 · Where the time goes', 'Latency split into its parts; CPU time per component.'),
    ('learn_optimize.html', '7 · Options to make it faster', 'Every lever, what it buys, what it costs, measured or not.'),
    ('learn_training.html', '8 · The training recipe', 'Every setting of a real run and what it means.'),
    ('learn_methods.html', '9 · Methods we tried', 'Each technique: idea, mechanism, result, lesson.'),
    ('learn_models.html', '10 · Model family tree', 'How every model descends from the NVIDIA base, and its strategy.'),
    ('learn_tts.html', '11 · Synthetic speech (TTS)', 'Per-disorder F5-TTS models and how they will be used.'),
    ('learn_teach.html', 'Teaching kit', 'Lecture outline, one-slide summaries, misconceptions, exam questions.'),
]

CSS = """
.viz{--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--s4:#eda100;--s5:#e87ba4;--s6:#008300;--s7:#6250d6;--s8:#e34948}
@media (prefers-color-scheme:dark){.viz{--s1:#3987e5;--s2:#d95926;--s3:#199e70;--s4:#c98500;--s5:#d55181;--s6:#0ca30c;--s7:#9085e9;--s8:#e66767}}
.chap{display:flex;gap:6px 14px;flex-wrap:wrap;margin:4px 0 18px;padding:10px 14px;background:var(--card);border:1px solid var(--line);border-radius:10px;font-size:13.5px}
.chap a{color:var(--muted);text-decoration:none;white-space:nowrap}.chap a.on{color:var(--fg);font-weight:700}.chap a:hover{color:var(--acc)}
.doc{max-width:900px}.doc p,.doc li{font-size:15.5px;line-height:1.65}.doc h2{margin-top:40px;padding-top:8px;border-top:1px solid var(--line)}
.doc h3{margin-top:26px}.doc table{font-size:14px}.wide{max-width:1200px}
.say{border:1px solid var(--good);border-left-width:4px;border-radius:8px;padding:8px 14px;margin:18px 0;background:var(--card)}
.say b.t{color:var(--good);display:block;margin-bottom:2px;font-size:13px;text-transform:uppercase;letter-spacing:.04em}
.key{border-left:4px solid var(--acc);padding:8px 14px;margin:14px 0;background:var(--card);border-radius:0 8px 8px 0}
.caution{border-left:4px solid var(--warn);padding:8px 14px;margin:14px 0;background:var(--card);border-radius:0 8px 8px 0}
.fig{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;margin:14px 0;overflow-x:auto}
.fig svg{width:100%;height:auto;min-width:700px;display:block}.fig svg.nm{min-width:0}
.fig figcaption,.cap{color:var(--muted);font-size:13px;margin-top:8px}
.dg .b{fill:var(--card);stroke:var(--acc);stroke-width:1.5}.dg .h{fill:var(--card);stroke:var(--s2);stroke-width:2}
.dg .g{fill:var(--card);stroke:var(--line);stroke-width:1.5}.dg .f{fill:rgba(42,120,214,.10);stroke:var(--acc);stroke-width:1.2}
.dg text{fill:var(--fg);font-size:12.5px}.dg .s{fill:var(--muted);font-size:11px}.dg .t{font-weight:700}
.dg .a{stroke:var(--muted);stroke-width:1.5;fill:none}.dg .ar{stroke:var(--s2);stroke-width:1.6;fill:none}
.ax{fill:var(--muted);font-size:11.5px}.lab{fill:var(--fg);font-size:12.5px}.val{fill:var(--fg);font-size:12px;font-variant-numeric:tabular-nums}
.inb{fill:#fff;font-size:11.5px;font-weight:600}.lgd{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:13px;color:var(--muted);margin:2px 2px 8px}
.lgd i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.seg:hover,.bar:hover{opacity:.82}#tip{position:fixed;pointer-events:none;background:var(--fg);color:var(--bg);padding:5px 9px;border-radius:6px;font-size:12.5px;z-index:99;display:none;max-width:320px}
pre.code{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;overflow-x:auto;font-size:13px;line-height:1.5}
.qa summary{font-weight:600}.qa p{margin:6px 0 4px}.nav2{display:flex;justify-content:space-between;margin:40px 0 0;padding-top:14px;border-top:1px solid var(--line)}
.kv2{display:grid;grid-template-columns:230px 1fr;gap:6px 16px;font-size:14.5px}.kv2>div:nth-child(odd){color:var(--muted)}
.st{font-size:11.5px;padding:1px 7px;border-radius:99px;border:1px solid var(--line);white-space:nowrap}.st.m{color:var(--good);border-color:var(--good)}.st.e{color:var(--warn);border-color:var(--warn)}.st.n{color:var(--muted)}
td.w{white-space:normal;min-width:220px}
"""
TIPJS = ("<div id='tip'></div><script>(function(){const t=document.getElementById('tip');"
         "document.querySelectorAll('[data-tip]').forEach(e=>{e.addEventListener('mousemove',v=>{t.textContent=e.dataset.tip;"
         "t.style.display='block';t.style.left=Math.min(v.clientX+14,window.innerWidth-330)+'px';t.style.top=(v.clientY+16)+'px'});"
         "e.addEventListener('mouseleave',()=>{t.style.display='none'})})})();</script>")
SERIES = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)', 'var(--s5)', 'var(--s6)', 'var(--s7)', 'var(--s8)']


def page(name, body, wide=False):
    idx = [c[0] for c in CHAPTERS].index(name)
    title = CHAPTERS[idx][1]
    bar = '<div class="chap">' + ''.join(f'<a href="{h}" class="{"on" if h == name else ""}">{E(t)}</a>' for h, t, _ in CHAPTERS) + '</div>'
    prev = f'<a href="{CHAPTERS[idx - 1][0]}">← {E(CHAPTERS[idx - 1][1])}</a>' if idx > 0 else '<span></span>'
    nxt = f'<a href="{CHAPTERS[idx + 1][0]}">{E(CHAPTERS[idx + 1][1])} →</a>' if idx + 1 < len(CHAPTERS) else '<span></span>'
    html = (f'<style>{CSS}</style>{bar}<div class="viz doc{" wide" if wide else ""}">{body}'
            f'<div class="nav2">{prev}{nxt}</div></div>{TIPJS}')
    (OUT / name).write_text(S.shell('learn.html', title, html))


# ------------------------------------------------------------------ small building blocks
def say(text):
    return f'<div class="say"><b class="t">Say it in one minute</b>{text}</div>'


def key(text):
    return f'<div class="key">{text}</div>'


def caution(text):
    return f'<div class="caution">{text}</div>'


def qa(pairs):
    return '<h2>Check yourself</h2>' + ''.join(
        f'<details class="qa"><summary>{q}</summary><p>{a}</p></details>' for q, a in pairs)


def fig(svg, caption=''):
    return f'<figure class="fig">{svg}' + (f'<figcaption>{caption}</figcaption>' if caption else '') + '</figure>'


def table(head, rows, num=()):
    th = ''.join(f'<th class="{"n" if i in num else ""}">{h}</th>' for i, h in enumerate(head))
    tr = ''.join('<tr>' + ''.join(f'<td class="{"n" if i in num else "w" if len(str(c)) > 60 else ""}">{c}</td>' for i, c in enumerate(r)) + '</tr>'
                 for r in rows)
    return f'<div class="tw"><table><tr>{th}</tr>{tr}</table></div>'


DEFS = ('<defs><marker id="m1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        '<path d="M0,0L10,5L0,10z" fill="var(--muted)"/></marker>'
        '<marker id="m2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        '<path d="M0,0L10,5L0,10z" fill="var(--s2)"/></marker></defs>')


def dg(w, h, inner, small=False):
    return f'<svg class="dg{" nm" if small else ""}" viewBox="0 0 {w} {h}" role="img">{DEFS}{inner}</svg>'


def box(x, y, w, h, title, sub='', sub2='', cls='b'):
    lines = [l for l in (title, sub, sub2) if l]
    y0 = y + h / 2 - (len(lines) - 1) * 8 + 4
    t = ''.join(f'<text x="{x + w / 2}" y="{y0 + i * 16}" text-anchor="middle" class="{"t" if i == 0 else "s"}">{E(l)}</text>'
                for i, l in enumerate(lines))
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" class="{cls}"/>{t}'


def arr(x1, y1, x2, y2, label='', cls='a', dy=-6):
    m = 'm2' if cls == 'ar' else 'm1'
    t = f'<text x="{(x1 + x2) / 2}" y="{(y1 + y2) / 2 + dy}" text-anchor="middle" class="s">{E(label)}</text>' if label else ''
    return f'<path d="M{x1},{y1} L{x2},{y2}" class="{cls}" marker-end="url(#{m})"/>{t}'


def note(x, y, text, anchor='start', cls='s'):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" class="{cls}">{E(text)}</text>'


def nice(x):
    """Round up to 1, 2, 2.5 or 5 times a power of ten, so the five axis ticks are round numbers."""
    import math
    if x <= 0:
        return 1
    e = 10 ** math.floor(math.log10(x))
    return next(m * e for m in (1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10) if m * e >= x)


def hstack(rows, keys, unit='', digits=2, width=900, label_w=230, total_label=True, xmax=None):
    """Horizontal stacked bars. rows: [(label, {key: value})]; keys: [(key, legend label)] in a fixed order."""
    bar_h, gap, top = 26, 14, 8
    xmax = xmax or nice(max(sum(v.get(k, 0) or 0 for k, _ in keys) for _, v in rows) * 1.08)
    plot_w = width - label_w - 70
    h = top + len(rows) * (bar_h + gap) + 26
    s = [f'<svg viewBox="0 0 {width} {h}" role="img">']
    ticks = 5
    for i in range(ticks + 1):
        x = label_w + plot_w * i / ticks
        s.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{h - 22}" stroke="var(--line)"/>'
                 f'<text x="{x:.1f}" y="{h - 6}" text-anchor="middle" class="ax">{xmax * i / ticks:.{digits}f}{unit}</text>')
    for r, (label, vals) in enumerate(rows):
        y = top + r * (bar_h + gap)
        s.append(f'<text x="{label_w - 10}" y="{y + bar_h / 2 + 4}" text-anchor="end" class="lab">{E(label)}</text>')
        x = label_w
        for i, (k, kl) in enumerate(keys):
            v = vals.get(k) or 0
            w = plot_w * v / xmax
            if w <= 0:
                continue
            ww = max(w - 2, 1)
            s.append(f'<rect class="seg" x="{x:.1f}" y="{y}" width="{ww:.1f}" height="{bar_h}" rx="3" fill="{SERIES[i % 8]}" '
                     f'data-tip="{E(label)} · {E(kl)}: {v:.{digits}f}{unit}"/>')
            if ww > 44:
                s.append(f'<text x="{x + ww / 2:.1f}" y="{y + bar_h / 2 + 4}" text-anchor="middle" class="inb" pointer-events="none">{v:.{digits}f}</text>')
            x += w
        if total_label:
            tot = sum(vals.get(k, 0) or 0 for k, _ in keys)
            shown = vals.get('_total', tot)
            s.append(f'<text x="{x + 6:.1f}" y="{y + bar_h / 2 + 4}" class="val">{shown:.{digits}f}{unit}</text>')
    s.append('</svg>')
    lg = '<div class="lgd">' + ''.join(f'<span><i style="background:{SERIES[i % 8]}"></i>{E(kl)}</span>' for i, (_, kl) in enumerate(keys)) + '</div>'
    return lg + ''.join(s)


def hbars(items, unit='', digits=1, width=900, label_w=260, color='var(--s1)', xmax=None):
    """One series of horizontal bars: items = [(label, value, tip)]."""
    bar_h, gap, top = 22, 10, 6
    xmax = xmax or max(v for _, v, *_ in items) * 1.15
    plot_w = width - label_w - 80
    h = top + len(items) * (bar_h + gap) + 6
    s = [f'<svg viewBox="0 0 {width} {h}" role="img">']
    for r, it in enumerate(items):
        label, v = it[0], it[1]
        tip = it[2] if len(it) > 2 else f'{label}: {v:.{digits}f}{unit}'
        y = top + r * (bar_h + gap)
        w = max(plot_w * v / xmax, 1)
        s.append(f'<text x="{label_w - 10}" y="{y + bar_h / 2 + 4}" text-anchor="end" class="lab">{E(label)}</text>'
                 f'<rect class="bar" x="{label_w}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="3" fill="{color}" data-tip="{E(tip)}"/>'
                 f'<text x="{label_w + w + 7:.1f}" y="{y + bar_h / 2 + 4}" class="val">{v:.{digits}f}{unit}</text>')
    s.append('</svg>')
    return ''.join(s)


def run_stats(runs):
    """name -> headline numbers of a run (None where not measured)."""
    out = {}
    for r in runs:
        d = {'name': r['name'], 'dev6': (r.get('m6') or {}).get('wer'), 'dev1': (r.get('m1') or {}).get('wer'),
             'fd6': (r.get('fulldev') or {}).get('wer'), 'fd1': None, 'lat6': None, 'lat1': None, 'emit1': None, 'emit6': None,
             'by6': (r.get('fulldev') or {}).get('wer_by_etiology'), 'args': r['args'], 'status': r['status']}
        if r.get('final'):
            job = r['final']['job']
            f1 = S.fulldev160(job)
            d['fd1'] = f1['wer'] if f1 else None
            s6, a6 = S.latency_for(job)
            s1, a1 = S.latency160(job)
            d['lat6'] = s6['ttft_stable_sec']['median'] if s6 else None
            d['lat1'] = s1['ttft_stable_sec']['median'] if s1 else None
            d['emit6'] = a6['summary']['emit']['median'] if a6 else None
            d['emit1'] = a1['summary']['emit']['median'] if a1 else None
            d['an1'], d['an6'] = a1, a6
            d['job'] = job
        out[r['name']] = d
    return out


def rl(name, label=None):
    return f'<a href="runs/{E(name)}.html">{E(label or name)}</a>'


def nz(v, nd=2, unit=''):
    return '—' if v is None else f'{v:.{nd}f}{unit}'


# ------------------------------------------------------------------ chapter 0: start here
def ch_start(runs, st, facts, prof):
    fd = sorted([s for s in st.values() if s['fd6'] is not None], key=lambda s: s['fd6'])
    fast = sorted([s for s in st.values() if s['lat1'] is not None and s['fd1'] is not None], key=lambda s: (s['lat1'] > 0.80, s['fd1']))
    best, bal = (fd[0] if fd else None), (fast[0] if fast else None)
    pipeline = dg(1000, 250, ''.join([
        box(10, 70, 120, 60, 'Microphone', '16,000 samples / s'),
        arr(130, 100, 160, 100),
        box(160, 70, 130, 60, 'Log-mel features', '80 numbers / 10 ms'),
        arr(290, 100, 320, 100),
        box(320, 70, 130, 60, 'Subsampling 8×', '1 frame / 80 ms'),
        arr(450, 100, 480, 100),
        box(480, 60, 170, 80, 'Encoder', '17 Conformer layers', 'reads sound, in chunks'),
        arr(650, 100, 690, 100),
        box(690, 70, 130, 60, 'Joint network', 'token or "blank"?'),
        arr(820, 100, 850, 100),
        box(850, 70, 140, 60, 'Text so far', 'grows as you speak'),
        box(690, 170, 130, 55, 'Prediction net', 'remembers last tokens'),
        arr(755, 170, 755, 132),
        '<path d="M920,130 L920,197 L822,197" class="a" marker-end="url(#m1)"/>',
        note(160, 30, 'chapter 2'), note(320, 30, 'chapter 3'), note(480, 30, 'chapters 3, 4'), note(690, 30, 'chapter 5'),
        note(10, 30, 'chapter 1'),
    ]))
    body = [
        '<p class="lead">This section is a course. It explains the whole project from the sound wave to the final number, '
        'in the order you would teach it. Every figure is read from our result files when the page is built, so the course '
        'always matches the leaderboard.</p>',
        '<h2>The story in one page</h2>',
        '<p>We are building a speech recogniser for people with <b>dysarthria</b>: speech that is slow, slurred or irregular '
        'because of cerebral palsy, Down syndrome, a stroke, ALS or Parkinson\'s disease. The recogniser has to be '
        '<b>streaming</b> (text appears while the person is still speaking) and has to run on <b>4 CPU cores</b>, with no GPU.</p>',
        '<p>Two targets must hold at the same time:</p>'
        '<ul><li><b>Accuracy:</b> fewer than 10 wrong words per 100 on the full development set (word error rate, WER &lt; 10%), '
        'and similar accuracy for all five disorders.</li>'
        '<li><b>Speed:</b> the first word must be on screen, and final, less than 0.70 s after the person started speaking '
        '(median, measured by the competition\'s own test harness).</li></ul>',
        '<p>These two pull against each other. A recogniser is more accurate when it waits and hears more before it commits; '
        'it is faster when it commits early. Most of the project is about moving that trade-off.</p>',
        fig(pipeline, 'The system. Sound goes in on the left in 100 ms pieces; text comes out on the right and grows. '
                      'Each box is explained in the chapter named above it.'),
        '<h2>Where we are today</h2>',
        table(['', 'Model', 'WER 560 ms chunks', 'WER 160 ms chunks', 'First word (median)', 'Target'],
              [['Most accurate', rl(best['name']) if best else '—', nz(best and best['fd6']), nz(best and best['fd1']),
                nz(best and best['lat1'], 2, ' s'), 'WER &lt; 10'],
               ['Best balance (fast)', rl(bal['name']) if bal else '—', nz(bal and bal['fd6']), nz(bal and bal['fd1']),
                nz(bal and bal['lat1'], 2, ' s'), '&lt; 0.70 s']], num=(2, 3, 4)),
        '<p class="cap">All WER numbers are on the full development set (47,929 recordings), greedy decoding. '
        '"Chunks" are how much new audio the model reads at a time (chapter 4).</p>',
        '<h2>The five ideas the whole project rests on</h2>',
        '<ol>'
        '<li><b>Start from a model that already understands English.</b> NVIDIA\'s 114-million-parameter streaming FastConformer was '
        'trained on thousands of hours of typical speech. We only adapt it (fine-tune) to dysarthric speech. Chapter 8.</li>'
        '<li><b>Streaming is built into the model, not bolted on.</b> During training the model is only allowed to look at the audio it '
        'will have when streaming, and at run time it keeps small memories (caches) so each new chunk costs the same. Chapter 4.</li>'
        '<li><b>A transducer may speak late.</b> Its training objective accepts any timing of the words, so by default the model '
        'waits about 0.6 s after a word before writing it. A penalty on late output removes most of this wait. Chapters 5 and 6.</li>'
        '<li><b>Average several models.</b> Averaging the weights of related fine-tuned models ("model soup") gives a better model '
        'at no run-time cost. It has been our most reliable accuracy gain. Chapter 9.</li>'
        '<li><b>Learn from a bigger teacher.</b> A 2-billion-parameter offline model (8.33% WER) writes transcripts of the training audio; '
        'the small model trains on them too. Chapter 9.</li></ol>',
        '<h2>Reading order</h2>',
        table(['Chapter', 'After it you can explain'],
              [[f'<a href="{h}">{E(t)}</a>', E(d)] for h, t, d in CHAPTERS[1:]]),
        '<h2>How to read the pages</h2>'
        '<ul><li>A green box, <i>Say it in one minute</i>, is the version for a slide or a spoken answer.</li>'
        '<li>A blue bar marks the one idea of the section. A yellow bar marks a common mistake or a limit of what we know.</li>'
        '<li>Tags on numbers: <span class="st m">measured</span> came from a run on our machines, '
        '<span class="st e">estimate</span> is calculated from measured parts, <span class="st n">not measured</span> is an idea we have not tested.</li>'
        '<li>Each chapter ends with questions and answers you can reuse.</li></ul>',
        '<p>The older pages (Leaderboard, Latency, Errors, Data, Experiments, Log) remain the reference tables; this course is the explanation.</p>',
    ]
    page('learn.html', ''.join(body))


# ------------------------------------------------------------------ chapter 1: task and metrics
def ch_problem(runs, st, facts, prof):
    d = jload(STUDY / 'data_stats.json', {})
    tr, dv = d.get('sapc_train_v4', {}), d.get('sapc_dev_full', {})
    rows = []
    for k, short in B.ETI:
        a, b = tr.get(k, {}), dv.get(k, {})
        rows.append([E(k), a.get('speakers', '—'), nz(a.get('hours'), 1), b.get('speakers', '—'), nz(b.get('hours'), 1),
                     f'{b.get("utterances", 0):,}'])
    best = min((s for s in st.values() if s['by6']), key=lambda s: s['fd6'], default=None)
    eti = ''
    if best:
        eti = fig(hbars([(short, best['by6'].get(k, 0)) for k, short in B.ETI], unit='', digits=2, label_w=120, xmax=25),
                  f'WER per disorder for the most accurate model ({E(best["name"])}, full Dev, 560 ms chunks). '
                  'Cerebral palsy and Down syndrome are about 2.5 times harder than Parkinson\'s.')
    tl = dg(1000, 210, ''.join([
        '<line x1="40" y1="120" x2="980" y2="120" class="a"/>',
        ''.join(f'<line x1="{40 + i * 94}" y1="114" x2="{40 + i * 94}" y2="126" class="a"/><text x="{40 + i * 94}" y="142" text-anchor="middle" class="s">{i * 0.2:.1f} s</text>' for i in range(11)),
        '<rect x="134" y="70" width="188" height="34" rx="5" class="f"/>', note(228, 91, '"turn"', 'middle', 't'),
        '<rect x="330" y="70" width="140" height="34" rx="5" class="f"/>', note(400, 91, '"on"', 'middle', 't'),
        '<rect x="478" y="70" width="230" height="34" rx="5" class="f"/>', note(593, 91, '"the lights"', 'middle', 't'),
        note(134, 60, 'speech starts (0.20 s)'),
        '<line x1="134" y1="40" x2="134" y2="120" class="ar"/>',
        '<line x1="510" y1="40" x2="510" y2="120" class="ar"/>', note(516, 52, 'screen shows "turn" (TTFT)'),
        '<line x1="604" y1="150" x2="604" y2="120" class="ar"/>', note(610, 166, 'first word final: "turn" never changes again (TTFT-stable)'),
        '<path d="M134,180 L604,180" class="ar" marker-end="url(#m2)"/>', note(369, 198, 'TTFT-stable = 1.00 s in this drawing', 'middle', 't'),
    ]))
    body = [
        '<p class="lead">Before any model: what exactly is the task, what data do we have, and how is a result scored? '
        'Most confusion in presentations comes from mixing up the two test sets or the three latency numbers, so this chapter is precise.</p>',
        '<h2>The speech</h2>',
        '<p>Dysarthria is a motor speech disorder: the person knows what they want to say, but the muscles that produce speech are weak, slow or '
        'poorly coordinated. For a recogniser this means long and uneven pauses, missing or blurred consonants, unusual pitch and loudness, and '
        'a lot of difference from one speaker to the next. A model trained on typical speech gets roughly one word in four wrong on this data '
        '(NVIDIA\'s larger 0.6B streaming model, untrained on our data: 23% WER on the 1,000-utterance subset).</p>',
        '<h2>The data</h2>',
        '<p>The corpus is the Speech Accessibility Project (SAPC): people with one of five diagnoses read prompts (commands to a voice assistant, '
        'book sentences) and answer open questions. Speakers in the development set never appear in the training set, so the development set '
        'measures how well the model handles <b>new people</b>.</p>',
        table(['Disorder', 'Train speakers', 'Train hours', 'Dev speakers', 'Dev hours', 'Dev recordings'], rows, num=(1, 2, 3, 4, 5)),
        '<p class="cap">Training set as used by our runs ("v4": clips up to 54 s). More detail on the <a href="data.html">Data</a> page.</p>',
        key('<b>Few speakers, many recordings.</b> There are only a few hundred training speakers. The model can learn those voices very well and '
            'still struggle with a new voice. This is the main accuracy problem of the project: measured on the same 1,000-recording scale, WER is about 8.6 on '
            'recordings the model trained on and 11.4 on new speakers.'),
        eti,
        '<h2>Accuracy: word error rate</h2>',
        '<p>Compare the model\'s text with the human transcript word by word, using the smallest number of edits that turns one into the other:</p>',
        '<pre class="code">reference :  please turn on the kitchen light\nmodel     :  please turn  *  the chicken light s\n'
        '                         D        S           I      (D = deleted, S = substituted, I = inserted)\n\n'
        'WER = (S + D + I) / words in reference = (1 + 1 + 1) / 6 = 50%</pre>',
        '<ul><li><b>CER</b> is the same on characters. It punishes "chicken" for "kitchen" less than WER does, so CER shows near-misses.</li>'
        '<li><b>Text normalisation.</b> Both texts are lower-cased, punctuation removed, numbers written in a fixed form, before comparing.</li>'
        '<li><b>Two references.</b> Each recording has a transcript with disfluencies ("the the light") and one without. The model is scored '
        'against whichever gives fewer errors. So the model is never punished for writing, or for skipping, a repeated word.</li>'
        '<li><b>Macro WER</b> is the plain average of the five per-disorder WERs. It stops Parkinson\'s (the largest and easiest group) from hiding the others.</li></ul>',
        '<h3>Two test sets, and why their numbers differ</h3>',
        table(['Name', 'Size', 'Used for', 'How to quote it'],
              [['Full Dev', '47,929 recordings, 107 hours', 'The official number. Run on the desktop CPU, about 1.5 hours per model and chunk size.', 'Always the headline.'],
               ['Dev-1000', '1,000 recordings sampled from Dev', 'Quick check during and after training on the GPU (2 minutes).', 'Say "Dev-1000 subset". It reads about 2 points lower than full Dev.']]),
        caution('Dev-1000 is a different scale, not better news: every model reads about 2 points lower on it than on full Dev. '
                'It is also small: a difference of 0.2 between two models on Dev-1000 is within noise. Decisions are made on full Dev.'),
        '<h2>Speed: three latency numbers</h2>',
        '<p>The competition (Track 2) plays each recording to the model in real time, in pieces of 100 ms, on 4 CPU cores inside a Docker container. '
        'After every piece the model may return the text so far (a "partial"). Three times are measured per recording, on 114 recordings chosen for this purpose:</p>',
        fig(tl, 'One recording on a time line. The speech start comes from a forced alignment of the reference text (MFA), not from the model.'),
        table(['Metric', 'Clock starts', 'Clock stops', 'What it tells you'],
              [['TTFT (time to first token)', 'the person starts speaking', 'the first non-empty partial appears', 'How soon anything shows.'],
               ['<b>TTFT-stable</b>', 'the person starts speaking', 'the first word on screen equals the first word of the final text, and never changes after', 'How soon the user can trust the first word. <b>This is our target: median &lt; 0.70 s.</b>'],
               ['TTLT (time to last token)', 'the audio ends', 'the final text is complete', 'How long the user waits at the end: one last step of the network.']]),
        key('<b>Why TTFT-stable can never be near zero.</b> The clock starts when the person starts the first word, and a word cannot be final before it has been spoken. '
            'Speaking the first word takes 0.40 s (median) in this test set. So 0.40 s of the 0.70 s target is used before the model has heard the whole word.'),
        '<p>"Median" (p50) means half of the recordings are faster. We also record p90 (the slow tail).</p>',
        '<h2>The fixed rules of our comparison</h2>',
        '<ul><li>Decoding is always <b>greedy</b> (chapter 5). No beam search and no language model, so every number is what the deployable system does.</li>'
        '<li>Same hardware for timing: the competition Docker image, 4 CPUs, real-time playback.</li>'
        '<li>WER and latency are quoted at the <b>same chunk size</b>. A model can be accurate with 560 ms chunks and fast with 160 ms chunks; only one of the two is deployed.</li></ul>',
        say('We recognise dysarthric speech from five disorders, live, on four CPU cores. Accuracy is word error rate on 47,929 recordings from speakers the model has never heard, '
            'target below 10. Speed is the time from the start of speech until the first word is on screen and final, target below 0.7 seconds, of which 0.4 is the person saying the word.'),
        qa([('Why do we report full Dev and not Dev-1000?', 'Dev-1000 is a 1,000-recording sample used for quick checks. It reads about 2 points lower than the full 47,929 recordings and is noisy at the 0.2 level.'),
            ('A model has TTFT 0.5 s and TTFT-stable 0.9 s. What happened in between?', 'Something appeared at 0.5 s, but the first word kept changing until 0.9 s. Typically the first word is built from several sub-word pieces that arrive one after another ("re", then "remember").'),
            ('Why can the model skip a repeated word without penalty?', 'Each recording has two references, with and without disfluencies, and the better match counts.'),
            ('What is the floor of TTFT-stable?', 'The time to speak the first word (0.40 s median here) plus the unavoidable wait for the audio piece and the computation; about 0.5 s with our design.')]),
    ]
    page('learn_problem.html', ''.join(body))


# ------------------------------------------------------------------ chapter 2: features
def ch_features(runs, st, facts, prof):
    f = facts.get('featurizer', {})
    p1 = prof.get('92970_r1', {})
    feat_ms = (p1.get('per_step_ms') or {}).get('features (per piece, whole buffer)')
    wave = ''.join(f'<line x1="{60 + i * 3}" y1="{70 - a}" x2="{60 + i * 3}" y2="{70 + a}" stroke="var(--s1)" stroke-width="1.6"/>'
                   for i, a in enumerate([abs(((i * 37) % 23) - 11) * (1.6 if 40 < i < 150 else 0.3) + 1 for i in range(200)]))
    frames = ''.join(f'<rect x="{60 + i * 60}" y="{110 + (i % 3) * 14}" width="150" height="10" rx="3" class="f"/>' for i in range(9))
    mel = ''.join(f'<rect x="{60 + c * 15}" y="{200 + r * 9}" width="14" height="8" fill="var(--s1)" opacity="{0.12 + 0.8 * (((c * 7 + r * 13) % 10) / 10) * (1 if 6 < c < 34 else 0.25):.2f}"/>'
                  for c in range(40) for r in range(10))
    d = dg(1000, 310, ''.join([
        wave, note(60, 22, 'Waveform: 16,000 numbers per second', 'start', 't'),
        note(680, 60, '1 second = 16,000 samples'),
        frames, note(620, 118, 'Windows of 25 ms (400 samples),'), note(620, 134, 'a new one every 10 ms (160 samples)'),
        mel, note(680, 220, 'Log-mel spectrogram'), note(680, 238, '1 column = 10 ms = 80 numbers'), note(680, 256, '(10 rows drawn; the real one has 80)'),
        note(680, 280, '1 second = 100 columns × 80 = 8,000 numbers'),
    ]))
    body = [
        '<p class="lead">The network never sees the raw sound wave. It sees a picture of the sound: for every 10 ms, how much energy there is in each of 80 pitch bands. '
        'This chapter explains that picture and gives the shapes you need for every later chapter.</p>',
        fig(d, 'From samples to overlapping windows to the log-mel spectrogram.'),
        '<h2>Step by step</h2>',
        '<ol>'
        f'<li><b>Samples.</b> The microphone signal is stored as 16,000 numbers per second (16 kHz). A 6-second recording is 96,000 numbers.</li>'
        f'<li><b>Pre-emphasis</b> (factor {E(f.get("preemph", "0.97"))}). Each sample has 0.97 times the previous sample subtracted. This boosts high frequencies, where consonants live and which are naturally quiet.</li>'
        f'<li><b>Windows.</b> The signal is cut into overlapping windows of 25 ms ({E(f.get("win_length", "400"))} samples), one starting every 10 ms ({E(f.get("hop_length", "160"))} samples). '
        'Each window is tapered at its ends (Hann window) so its edges do not create false frequencies.</li>'
        f'<li><b>Spectrum.</b> A Fourier transform ({E(f.get("n_fft", "512"))}-point FFT) turns each window into the energy at 257 frequencies from 0 to 8,000 Hz.</li>'
        f'<li><b>Mel bands.</b> The 257 energies are summed into {E(f.get("nfilt", "80"))} overlapping bands spaced like human hearing: narrow at low pitch, wide at high pitch. '
        'This is where the name "mel" comes from.</li>'
        '<li><b>Logarithm.</b> The log of each band energy is taken, because loudness is perceived on a log scale and because it makes a quiet and a loud speaker look more alike.</li></ol>',
        '<p>The result is a matrix with 80 rows and one column per 10 ms. The columns are called <b>frames</b>.</p>',
        table(['Quantity', 'Value', 'Why it matters later'],
              [['Sample rate', '16,000 Hz', 'All timings in samples divide by 16,000.'],
               ['Frame step (hop)', '10 ms = 160 samples', 'The unit of the chunk sizes: "16 frames" = 160 ms.'],
               ['Window', '25 ms = 400 samples', 'A frame needs audio 15 ms past its start, a small built-in delay.'],
               ['Features per frame', '80', 'Input width of the network.'],
               ['Normalisation', E(f.get('normalize', 'NA')) + ' (none)', 'Nothing depends on the whole recording, so features can be computed while audio is still arriving.'],
               ['Dither', 'tiny noise in training, 0 at test time', 'Avoids log(0) on digital silence during training; switched off so that results are repeatable.']]),
        key('<b>No per-recording normalisation.</b> Many offline recognisers subtract the mean of the whole recording from every frame. A streaming model cannot: '
            'the end of the recording has not happened yet. This model was trained without it, which is one reason it can stream without loss.'),
        '<h2>Cost</h2>',
        f'<p>Computing the features is cheap: {nz(feat_ms, 1)} ms per incoming piece of audio <span class="st m">measured</span>, a few percent of one step of the network (chapter 6). '
        'Our streaming wrapper recomputes the features of the whole recording so far at every piece, which is simple and exact; for very long recordings one would compute only the new frames.</p>',
        '<h2>What dysarthria looks like in this picture</h2>',
        '<ul><li><b>Stretched in time:</b> slow speech makes every sound cover more columns. A word that takes 30 frames for a typical speaker can take 80.</li>'
        '<li><b>Blurred consonants:</b> the sharp vertical edges of "t", "k", "p" are weak or missing.</li>'
        '<li><b>Long pauses inside words and sentences.</b></li>'
        '<li><b>Unusual loudness and pitch,</b> which shift energy between rows.</li></ul>'
        '<p>Two of our training tricks act directly on this picture or on the wave before it: changing the speed of the recording (0.8× to 1.2×) and its loudness, '
        'and hiding random vertical stripes of the picture (SpecAugment). Chapter 8.</p>',
        say('The sound is cut into 25-millisecond windows every 10 milliseconds. For each window we measure the energy in 80 pitch bands and take the logarithm. '
            'That gives 100 columns of 80 numbers per second, and nothing in it depends on the future, so it works while the person is still speaking.'),
        qa([('How many frames is a 5-second recording?', 'About 500 (one per 10 ms).'),
            ('Why 80 mel bands and not the 257 raw frequencies?', 'Fewer inputs, spaced like human hearing, and smoother, so the same sound from two speakers looks more alike.'),
            ('What would break if we normalised by the mean of the whole recording?', 'Streaming: the mean is only known at the end. We would have to use a running estimate, which the model was not trained with.')]),
    ]
    page('learn_features.html', ''.join(body))


# ------------------------------------------------------------------ chapter 3: encoder
def ch_encoder(runs, st, facts, prof):
    lp = facts.get('layer_parts', {})
    tot, enc, pre, layer = facts.get('total', 0), facts.get('encoder', 0), facts.get('pre_encode', 0), facts.get('layer', 0)
    M = lambda v: f'{v / 1e6:.2f}M'  # noqa: E731
    p6 = prof.get('92970_r6', {})
    sub = dg(1000, 230, ''.join([
        box(10, 80, 130, 64, 'Log-mel', '80 × T', '(1 channel)'),
        arr(140, 112, 170, 112),
        box(170, 70, 150, 84, 'Conv 3×3, stride 2', '1 → 256 channels', '41 × T/2'),
        arr(320, 112, 350, 112),
        box(350, 70, 170, 84, 'Depthwise 3×3 s2', '+ pointwise 1×1', '21 × T/4'),
        arr(520, 112, 550, 112),
        box(550, 70, 170, 84, 'Depthwise 3×3 s2', '+ pointwise 1×1', '11 × T/8'),
        arr(720, 112, 750, 112),
        box(750, 70, 110, 84, 'Flatten', '256 × 11', '= 2,816'),
        arr(860, 112, 885, 112),
        box(885, 70, 105, 84, 'Linear', '2,816 → 512', '× √512'),
        note(10, 30, 'time resolution:', 'start', 't'), note(75, 200, '10 ms', 'middle'), note(245, 200, '20 ms', 'middle'),
        note(435, 200, '40 ms', 'middle'), note(635, 200, '80 ms', 'middle'), note(937, 200, '512 numbers / 80 ms', 'middle'),
    ]))
    lay = dg(1000, 300, ''.join([
        box(10, 110, 80, 60, 'x', '512'),
        arr(90, 140, 120, 140),
        box(120, 95, 150, 90, 'Feed-forward 1', '512 → 2048 → 512', 'added × 0.5'),
        arr(270, 140, 300, 140),
        box(300, 95, 170, 90, 'Self-attention', '8 heads × 64', 'looks back 70 frames', 'h'),
        arr(470, 140, 500, 140),
        box(500, 95, 160, 90, 'Convolution', 'depthwise, 9 frames', 'causal (past only)'),
        arr(660, 140, 690, 140),
        box(690, 95, 150, 90, 'Feed-forward 2', '512 → 2048 → 512', 'added × 0.5'),
        arr(840, 140, 870, 140),
        box(870, 110, 120, 60, 'LayerNorm', 'x′  (512)'),
        '<path d="M50,110 L50,50 L930,50 L930,108" class="a" stroke-dasharray="5 4" marker-end="url(#m1)"/>',
        note(490, 40, 'residual path: every block ADDS its result to x (after a LayerNorm of its input)', 'middle'),
        note(195, 215, f'{M(lp.get("feed_forward1", 0))} parameters', 'middle'), note(385, 215, f'{M(lp.get("self_attn", 0))}', 'middle'),
        note(580, 215, f'{M(lp.get("conv", 0))}', 'middle'), note(765, 215, f'{M(lp.get("feed_forward2", 0))}', 'middle'),
        note(385, 240, 'the only block that sees far', 'middle'), note(580, 240, 'sees 0.72 s of past', 'middle'),
        note(195, 240, 'per frame, no context', 'middle'), note(765, 240, 'per frame, no context', 'middle'),
        note(490, 280, f'one layer = {M(layer)} parameters;  17 layers = {M(17 * layer)}', 'middle', 't'),
    ]))
    par = p6.get('params', {})
    mac = p6.get('macs_per_step_M', {})
    comp_rows = [
        ['Subsampling', M(pre), f'{100 * pre / tot:.1f}%', 'Shrinks time 8×. Almost all of it is the last Linear layer.'],
        ['17 × feed-forward 1', M(par.get('enc.ff1', 0)), f'{100 * par.get("enc.ff1", 0) / tot:.1f}%', 'Per-frame processing.'],
        ['17 × self-attention', M(par.get('enc.mixer', 0)), f'{100 * par.get("enc.mixer", 0) / tot:.1f}%', 'Context from up to 5.6 s back.'],
        ['17 × convolution', M(par.get('enc.conv', 0)), f'{100 * par.get("enc.conv", 0) / tot:.1f}%', 'Local patterns over 9 frames.'],
        ['17 × feed-forward 2', M(par.get('enc.ff2', 0)), f'{100 * par.get("enc.ff2", 0) / tot:.1f}%', 'Per-frame processing.'],
        ['Prediction network', M(facts.get('decoder', 0)), f'{100 * facts.get("decoder", 0) / tot:.1f}%', 'Chapter 5.'],
        ['Joint network', M(facts.get('joint', 0)), f'{100 * facts.get("joint", 0) / tot:.1f}%', 'Chapter 5.'],
        ['CTC head', M(facts.get('ctc', 0)), f'{100 * facts.get("ctc", 0) / tot:.1f}%', 'Training aid only (chapter 5).'],
        ['<b>Whole model</b>', f'<b>{M(tot)}</b>', '100%', ''],
    ]
    body = [
        '<p class="lead">The encoder turns the spectrogram into a sequence of vectors that say "what sound is here, given what came before". '
        f'It holds {100 * enc / tot:.0f}% of the model\'s {tot / 1e6:.1f} million parameters and almost all of its computing time. '
        'It has two parts: a subsampling front end and 17 identical Conformer layers.</p>',
        '<h2>Part 1: subsampling, from 10 ms to 80 ms</h2>',
        '<p>One hundred frames per second is far more than speech needs: a speech sound lasts 50 to 200 ms. The front end merges 8 neighbouring frames into one, '
        'so the expensive layers after it run 12.5 times per second instead of 100.</p>',
        fig(sub, 'Three stride-2 convolutions halve the time axis three times (10 → 20 → 40 → 80 ms) and the frequency axis from 80 to 11. '
                 'The 256 channels × 11 bands are then flattened and mapped to 512 numbers.'),
        '<ul><li><b>"Depthwise + pointwise"</b> is a cheap way to do a convolution: first each channel is filtered on its own (depthwise, 3×3), '
        'then the channels are mixed at each position (pointwise, 1×1). It needs about 9 times fewer multiplications than a full 3×3 convolution. '
        'This choice, together with 8× instead of 4× reduction, is what the "Fast" in FastConformer refers to.</li>'
        '<li><b>Causal.</b> Each convolution is padded so that an output only depends on the present and the past in time. No future frames are needed, which is required for streaming.</li>'
        '<li><b>× √512.</b> The 512-number vector is multiplied by 22.6 so that it is not drowned by the position information added inside the attention.</li>'
        f'<li><b>Size:</b> {M(pre)} parameters, of which 1.44M are the final Linear layer.</li></ul>',
        key('<b>From here on, "a frame" means 80 ms.</b> Chunk sizes, the attention context of 70 frames (5.6 s) and the 9-frame convolution (0.72 s) are all counted in these 80 ms encoder frames.'),
        '<h2>Part 2: one Conformer layer</h2>',
        '<p>A Conformer layer combines the two classic ways of using context: <b>attention</b>, which can look far away and decides what to look at from the content, '
        'and <b>convolution</b>, which looks at a fixed small neighbourhood and is good at local shapes. Two small feed-forward networks sit around them.</p>',
        fig(lay, 'One Conformer layer, in the order the code runs it. Orange: the block that makes streaming hard, because it wants to look at other frames.'),
        '<h3>Feed-forward blocks</h3>',
        '<p>Each frame goes, on its own, through Linear(512→2048), a smooth activation (Swish), and Linear(2048→512). The two feed-forward blocks hold two thirds of the layer\'s parameters. '
        'Their result is added at half weight ("× 0.5"): the Conformer design splits one feed-forward step into two half steps, one before and one after the context blocks.</p>',
        '<h3>Self-attention with relative positions</h3>',
        '<p>For each new frame the layer asks: which earlier frames are relevant to me? It does this with three learned projections of every frame:</p>'
        '<ul><li>a <b>query</b> (what am I looking for),</li><li>a <b>key</b> (what do I offer),</li><li>a <b>value</b> (what I pass on if selected).</li></ul>'
        '<p>The match between a query and a key is a dot product. A softmax turns the matches into weights that sum to 1, and the output is the weighted sum of the values. '
        'This is done 8 times in parallel with different projections ("8 heads" of 64 numbers each), so one head can track, say, the previous vowel and another the start of the word.</p>'
        '<p><b>Relative positions.</b> Attention on its own does not know the order of the frames. Here the score between two frames gets an extra term that depends only on '
        'how far apart they are ("3 frames back"), not on where they are in the recording. That is essential for streaming: the model behaves the same at second 2 and at second 200.</p>'
        '<pre class="code">score(i, j) = (q_i + u) · k_j  +  (q_i + v) · p_(i−j)          u, v: learned vectors,  p: projection of the distance i−j\n'
        'weights     = softmax over the allowed j                       allowed j: this chunk and the 70 frames before it (chapter 4)\n'
        'output_i    = Σ_j weights(i, j) · value_j</pre>',
        '<h3>Convolution block</h3>',
        '<p>Pointwise expansion to 1,024 channels, a gate that halves it back to 512 (GLU), a depthwise convolution over 9 frames, a normalisation, Swish, and a pointwise convolution. '
        'In this streaming model the 9 frames are the current frame and the <b>8 before it</b>, never later ones. '
        'The original Conformer uses 31 frames centred on the current one; FastConformer uses 9 because each frame already covers 80 ms.</p>',
        '<h3>Residual connections and normalisation</h3>',
        '<p>Every block first normalises its input (LayerNorm) and then <b>adds</b> its result to what came in. A layer therefore only has to learn a correction. '
        'This is why 17 layers can be trained at all, why a layer can be duplicated without breaking the model (the "depth up-scaling" experiment), and why averaging the weights of '
        'two fine-tuned models still gives a working model (chapter 9).</p>',
        '<h2>Seventeen of them</h2>',
        '<p>The 17 layers are identical in structure and have different weights. Lower layers react to sounds, higher layers to pieces of words. '
        'Through 17 layers the convolutions alone give each output frame a view of 17 × 8 = 136 frames (10.9 s) of past audio, and every attention block adds a direct view of the last 5.6 s.</p>',
        '<h2>Where the parameters are</h2>',
        table(['Component', 'Parameters', 'Share', 'Role'], comp_rows, num=(1, 2)),
        '<p>Parameters decide the size of the file (about 460 MB in 32-bit floats) and how much the model can learn. They do <b>not</b> tell you how long a step takes. '
        'That depends on how many frames each parameter is applied to, and on overheads; chapter 6 measures it.</p>',
        say('The encoder first shrinks the spectrogram eight times in time, to one 512-number vector per 80 milliseconds. Then 17 Conformer layers refine each vector. '
            'In every layer, attention lets a frame look at the last 5.6 seconds, a convolution looks at the last 0.7 seconds, and two feed-forward blocks process each frame alone. '
            'Everything looks backwards only, so it can run while the person is speaking.'),
        qa([('Why reduce to 80 ms frames?', 'Speech sounds last 50–200 ms, so 80 ms loses little, and every later layer does 8 times less work. Attention cost grows with the number of frames it looks at, so it gains most.'),
            ('Which block gives the model long-range context?', 'Self-attention: up to 70 frames (5.6 s) back in each layer. The convolution sees 8 frames back.'),
            ('Where are most parameters?', f'In the feed-forward blocks: {100 * (par.get("enc.ff1", 0) + par.get("enc.ff2", 0)) / tot:.0f}% of the model.'),
            ('Why do relative positions matter for streaming?', 'The score depends on the distance between frames, not their absolute index, so the model works the same at any point of an endless stream.')]),
    ]
    page('learn_encoder.html', ''.join(body))


# ------------------------------------------------------------------ chapter 4: streaming
def ch_streaming(runs, st, facts, prof):
    sc = facts.get('stream', {})
    s1, s6 = sc.get('1', {}), sc.get('6', {})
    best = min((s for s in st.values() if s['fd6'] is not None and s['fd1'] is not None), key=lambda s: s['fd6'], default=None)
    cache = dg(1000, 300, ''.join([
        note(20, 24, 'One streaming step in one layer (160 ms chunk = 2 new frames)', 'start', 't'),
        ''.join(f'<rect x="{30 + i * 9}" y="60" width="8" height="34" rx="2" class="g"/>' for i in range(70)),
        note(345, 52, 'attention cache: the last 70 inputs of this layer (5.6 s)', 'middle'),
        '<rect x="672" y="60" width="16" height="34" rx="2" class="h"/><rect x="692" y="60" width="16" height="34" rx="2" class="h"/>',
        note(690, 52, '2 new frames', 'middle'),
        arr(345, 96, 470, 150), arr(690, 96, 560, 150),
        box(420, 152, 190, 54, 'Self-attention', 'queries: the 2 new frames', 'keys / values: all 72'),
        arr(515, 206, 515, 240),
        box(420, 242, 190, 44, 'Convolution', 'new 2 frames + 8 cached'),
        ''.join(f'<rect x="{640 + i * 14}" y="250" width="12" height="28" rx="2" class="g"/>' for i in range(8)),
        note(700, 244, 'conv cache: last 8 frames', 'middle'),
        note(760, 80, 'after the step:'), note(760, 98, 'drop the 2 oldest cached frames,'), note(760, 116, 'append the 2 new ones'),
    ]))
    sched = dg(1000, 250, ''.join([
        note(20, 22, 'Audio arrives in 100 ms pieces; the model runs when a chunk of 160 ms is complete', 'start', 't'),
        ''.join(f'<rect x="{40 + i * 90}" y="50" width="86" height="26" rx="4" class="g"/><text x="{83 + i * 90}" y="68" text-anchor="middle" class="s">piece {i + 1}</text>' for i in range(10)),
        '<rect x="40" y="110" width="81" height="26" rx="4" class="f"/>', note(80, 128, 'chunk 1', 'middle'), note(80, 152, '9 frames (90 ms)', 'middle'),
        ''.join(f'<rect x="{121 + i * 144}" y="110" width="142" height="26" rx="4" class="f"/><text x="{192 + i * 144}" y="128" text-anchor="middle" class="s">chunk {i + 2}</text>' for i in range(5)),
        note(192, 152, '16 frames (160 ms)', 'middle'),
        ''.join(f'<line x1="{x}" y1="140" x2="{x}" y2="196" class="ar" marker-end="url(#m2)"/>' for x in (130, 310, 490, 580, 760, 850)),
        note(40, 216, 'orange arrows: the model runs here, at the first piece boundary after the chunk is complete.'),
        note(40, 236, 'Steps alternate between 100 and 200 ms apart, so a word waits 0.08 s on average for its chunk to fill ("chunk wait").'),
    ]))
    body = [
        '<p class="lead">An offline recogniser reads the whole recording and then answers. A streaming recogniser must answer while audio is still arriving, '
        'and must do a fixed, small amount of work per new piece. This chapter explains how this model does both without losing accuracy relative to its own offline form.</p>',
        '<h2>The problem with attention</h2>',
        '<p>In a normal Transformer every frame may attend to every other frame, including later ones. Two things go wrong when streaming: later frames do not exist yet, '
        'and looking at the entire past makes each step slower as the recording grows.</p>',
        '<h2>The fix: chunked, limited-context attention</h2>',
        '<p>Frames are grouped in <b>chunks</b>. A frame may attend to (a) every frame of its own chunk and (b) the 70 frames before the chunk. Nothing later, nothing older.</p>',
        fig(S.mask_svg(6, 3, 12), 'Rows: the frame that is looking. Columns: the frame it looks at. Filled = allowed. Drawing with a left context of 6 and chunks of 3 '
                                  '(the real model: 70 and 2 or 7).'),
        '<p>The <b>chunk size is the lookahead</b>. Inside a chunk the first frame can see the later frames of the same chunk, so it has "a little future". '
        'With bigger chunks every frame sees more future on average and accuracy goes up; but nothing can be output until the chunk is complete, so latency goes up too.</p>',
        table(['Setting ("right context")', 'Chunk', 'Mel frames per step (first / later)', 'Encoder frames out per step', 'Typical use'],
              [['1', '2 frames = 160 ms', f'{(s1.get("chunk_size") or ["?", "?"])[0]} / {(s1.get("chunk_size") or ["?", "?"])[1]}', s1.get('valid_out_len', '—'), 'Low latency. What we would deploy.'],
               ['6', '7 frames = 560 ms', f'{(s6.get("chunk_size") or ["?", "?"])[0]} / {(s6.get("chunk_size") or ["?", "?"])[1]}', s6.get('valid_out_len', '—'), 'More accurate, slower to respond.'],
               ['13', '14 frames = 1,120 ms', '105 / 112', '14', 'Reference only.']], num=(3,)),
        (f'<p>Measured cost of the smaller chunk on the same model ({rl(best["name"])}, full Dev): WER {best["fd6"]:.2f} with 560 ms chunks, {best["fd1"]:.2f} with 160 ms chunks, '
         f'so <b>{best["fd1"] - best["fd6"]:+.2f} WER</b> for responding 400 ms sooner. <span class="st m">measured</span></p>' if best else ''),
        '<h2>"Cache-aware": train exactly as you will run</h2>',
        '<p>Two things make this model lose nothing when it streams:</p>'
        '<ol><li><b>Same view in training.</b> During training the whole recording is in memory, but a mask hides everything a streaming model would not have (the picture above). '
        'The convolutions and the subsampling are causal. So the model never learns to rely on audio it will not get.</li>'
        '<li><b>Caches at run time.</b> Instead of re-reading the past at every step, each layer keeps what it needs of the past in a small memory.</li></ol>',
        fig(cache, 'What one layer does in one step. Only the 2 new frames are processed; the past comes from the caches.'),
        table(['Cache', 'Shape', 'Content', 'Size'],
              [['Attention cache', E(str((s1.get("cache_shapes") or [[]])[0])), 'For each of the 17 layers: its last 70 input frames (5.6 s), 512 numbers each.', '2.4 MB'],
               ['Convolution cache', E(str((s1.get("cache_shapes") or [[], []])[1])), 'For each of the 17 layers: the last 8 frames before the convolution.', '0.3 MB'],
               ['Subsampling cache', f'{(s1.get("pre_encode_cache_size") or [0, 9])[1]} mel frames', 'The last 9 spectrogram columns, fed again so that the convolutions at the chunk edge see their left neighbours.', 'tiny'],
               ['Decoder state', 'LSTM state + last token', 'What the transducer has written so far (chapter 5).', 'tiny']]),
        key('<b>Streaming equals offline.</b> Because of (1) and (2), running the model chunk by chunk gives the same output as running it once over the whole recording with the mask. '
            'We test this for every model ("streaming parity" on its run page: typically 40 of 40 transcripts identical).'),
        '<h3>A detail that confuses people: the 9 + 16 frames</h3>',
        f'<p>At each step the model receives the 16 new mel frames <b>plus the 9 before them</b> (25 in total). The subsampling turns 25 mel frames into 4 encoder frames, '
        f'and the first {s1.get("drop_extra_pre_encoded", 2)} are thrown away, because they belong to audio that was already processed in the previous step. '
        'They were only recomputed to give the convolutions correct left context. The very first chunk has no past and is 9 frames long.</p>',
        '<h2>When does a step run?</h2>',
        fig(sched, 'The chunk schedule against the 100 ms pieces of the test harness.'),
        '<p>The harness delivers audio in 100 ms pieces. A chunk needs 160 ms of new audio, so steps run after every second piece or so. '
        'A word that ends just after a chunk boundary waits for the next chunk to fill. Averaged over the test recordings this <b>chunk wait</b> is 0.08 s with 160 ms chunks and 0.25 s with 560 ms chunks (chapter 6).</p>',
        '<h2>One model, several chunk sizes</h2>',
        '<p>During fine-tuning each training step picks a chunk size at random from a list (we use 160 ms and 560 ms). The same weights therefore work at both, '
        'and the chunk size becomes a switch at run time. We tested training at 160 ms only: it did not help at 160 ms (chapter 9).</p>',
        '<h2>What limits what</h2>',
        table(['Design choice', 'Value here', 'If you increase it'],
              [['Chunk size', '160 or 560 ms', 'More accuracy (more lookahead), more latency, fewer steps per second (less CPU).'],
               ['Left context', '70 frames = 5.6 s', 'More context for attention, larger cache, more work per step. The model was trained with 70; changing it at run time is out of distribution (chapter 7 measures it).'],
               ['Convolution kernel', '9 frames, causal', 'Fixed by the pretrained model.'],
               ['Subsampling', '8× (80 ms frames)', 'Fixed by the pretrained model. It sets the smallest possible chunk: 1 frame = 80 ms.']]),
        say('The model reads audio in chunks of 160 milliseconds. In each layer a frame can look at its own chunk and at the 5.6 seconds before it, never further into the future. '
            'It was trained with exactly this view, and at run time each layer keeps the last 5.6 seconds in a cache, so every step costs the same and the result is identical to offline processing. '
            'A bigger chunk gives more lookahead and better accuracy, but the text appears later.'),
        qa([('What is the "lookahead" of this model?', 'The rest of the current chunk. With 160 ms chunks a frame sees at most 80 ms of future; with 560 ms chunks up to 480 ms.'),
            ('Why does a step not get slower as the recording gets longer?', 'Each layer only processes the new frames and reads a fixed-size cache (70 frames for attention, 8 for the convolution).'),
            ('Why are streaming and offline results identical?', 'Training used the same mask the streaming run has, and the caches hold exactly what the mask would let the layer see.'),
            ('What is the smallest chunk this architecture allows?', 'One encoder frame, 80 ms, because of the 8× subsampling. Our fine-tuned models were trained for 160 and 560 ms.')]),
    ]
    page('learn_streaming.html', ''.join(body))


# ------------------------------------------------------------------ chapter 5: transducer
def ch_transducer(runs, st, facts, prof):
    vocab = facts.get('vocab', 1041)
    p6 = prof.get('92970_r6', {})
    calls = (p6.get('calls') or {}).get('prediction_net_calls_per_step')
    # lattice: T=8 frames, U=3 tokens
    gx, gy, cw, chh = 120, 60, 80, 56
    grid = ''.join(f'<circle cx="{gx + t * cw}" cy="{gy + (3 - u) * chh}" r="5" fill="var(--line)"/>' for t in range(9) for u in range(4))
    def path(points, color):
        return '<path d="M' + ' L'.join(f'{gx + t * cw},{gy + (3 - u) * chh}' for t, u in points) + f'" style="stroke:{color};stroke-width:3;fill:none"/>'
    early = path([(0, 0), (1, 0), (1, 1), (2, 1), (3, 1), (3, 2), (4, 2), (5, 2), (5, 3), (6, 3), (7, 3), (8, 3)], 'var(--s3)')
    late = path([(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (4, 1), (5, 1), (6, 1), (6, 2), (7, 2), (7, 3), (8, 3)], 'var(--s2)')
    lat = dg(1000, 300, ''.join([
        grid, early, late,
        ''.join(f'<text x="{gx + t * cw + cw / 2}" y="{gy + 3 * chh + 30}" text-anchor="middle" class="s">frame {t + 1}</text>' for t in range(8)),
        ''.join(f'<text x="{gx - 20}" y="{gy + (3 - u) * chh - chh / 2 + 4}" text-anchor="end" class="s">{w}</text>' for u, w in ((0, '"turn"'), (1, '"on"'), (2, '"lights"'))),
        note(gx + 8 * cw + 16, gy + 4, 'all written'), note(gx - 16, gy + 3 * chh + 4, 'start', 'end'),
        note(790, 120, 'green: writes each word soon'), note(790, 138, 'after it was spoken'),
        note(790, 176, 'orange: waits, then writes'), note(790, 194, 'the words late'),
        note(790, 232, 'Both end in the same text, so the'), note(790, 250, 'plain loss scores them the same.'),
        note(gx, 28, 'right = "blank": move to the next frame.   up = write the next token.', 'start', 't'),
    ]))
    # measured delay-penalty table: soup lineage without teacher data
    names = [('soup_p8b_96722', 'none (0)'), ('run_s4_soup_delay005', '0.005'), ('run_s10_soup_delay0075', '0.0075'), ('run_s7_soup_delay010', '0.01')]
    rows = [[lam, rl(n), nz(st[n]['emit1'], 2, ' s'), nz(st[n]['lat1'], 2, ' s'), nz(st[n]['fd1'])] for n, lam in names if n in st]
    body = [
        '<p class="lead">The encoder produces one vector per 80 ms. Something has to turn those vectors into words. In this model that is a <b>transducer</b> '
        '(also written RNN-T). It decides, frame by frame, whether to write a piece of a word or to wait. Its way of deciding explains the single largest part of our latency.</p>',
        '<h2>The output alphabet: sub-word tokens</h2>',
        f'<p>The model does not write letters or whole words. It writes <b>tokens</b>: {vocab:,} frequent pieces of English words, learned from text (SentencePiece). '
        'A token that starts a word begins with "▁". Common words are one token ("▁the"), rare words are several ("▁re" + "mem" + "ber").</p>'
        f'<p>The original model had 1,024 tokens and none for digits. Our transcripts contain "20%" and "3 pm", so we appended 17 tokens (the digits and a few symbols such as % and $), '
        f'giving {vocab:,}. One more output, number {vocab + 1:,}, is special: <b>blank</b>, which means "write nothing now".</p>',
        '<h2>Three small networks</h2>',
        fig(dg(1000, 230, ''.join([
            box(20, 30, 180, 60, 'Encoder output', 'frame t: 512 numbers'),
            box(20, 140, 180, 60, 'Prediction network', 'LSTM, 640', 'input: tokens written so far'),
            arr(200, 60, 290, 60, 'Linear → 640'), arr(200, 170, 290, 170, 'Linear → 640'),
            box(290, 80, 130, 70, 'add', 'then ReLU'),
            '<path d="M355,60 L355,78" class="a" marker-end="url(#m1)"/><path d="M355,170 L355,152" class="a" marker-end="url(#m1)"/>',
            arr(420, 115, 480, 115),
            box(480, 80, 170, 70, 'Linear', f'640 → {vocab + 1:,}'),
            arr(650, 115, 710, 115),
            box(710, 70, 270, 90, 'Scores', f'{vocab:,} tokens + blank', 'take the highest (greedy)'),
            '<path d="M845,160 L845,200 L202,200" class="a" stroke-dasharray="5 4" marker-end="url(#m1)"/>',
            note(520, 218, 'if a token was written, it is fed back to the prediction network', 'middle'),
        ])), 'The joint network (the three Linear layers) combines "what do I hear now" with "what have I written so far".'),
        table(['Part', 'What it is', 'Parameters', 'Job'],
              [['Prediction network', 'Embedding of the last token + one LSTM layer of 640', f'{facts.get("decoder", 0) / 1e6:.2f}M', 'A small language memory: given the tokens written so far, what could come next.'],
               ['Joint network', 'Linear(512→640) + Linear(640→640), ReLU, Linear(640→1,042)', f'{facts.get("joint", 0) / 1e6:.2f}M', 'Scores every token and blank for this frame and this history.']], num=(2,)),
        '<h2>Greedy decoding</h2>',
        '<pre class="code">for each new encoder frame:\n    repeat (at most 10 times):\n        scores = joint(frame, prediction_state)\n        best   = token with the highest score\n'
        '        if best is blank:\n            break                      # nothing more to write for this frame; go to the next frame\n'
        '        write best\n        prediction_state = prediction_network(best)</pre>',
        '<p>That is the whole decoder. It never revises a token it has written, so the text only grows. It is cheap: most frames give blank on the first try, '
        f'and the prediction network runs only when a token is written ({nz(calls, 1)} times per 560 ms step, measured).</p>',
        caution('<b>Greedy vs beam search.</b> Beam search keeps several candidate texts and can gain a few tenths of WER, and a language model can gain more. '
                'We deliberately do not use either: all our numbers are greedy, which is what runs within the CPU and latency budget.'),
        '<h2>How it is trained: all alignments at once</h2>',
        '<p>For a training recording we know the text but not <i>when</i> each token was spoken. The transducer loss avoids needing that. '
        'Picture a grid: frames from left to right, tokens of the transcript from bottom to top. Any path from the bottom-left to the top-right corner that only moves right (blank) or up (write the next token) '
        'is one valid way to output the transcript. The loss is the negative log of the <b>total probability of all such paths</b>, computed efficiently with dynamic programming.</p>',
        fig(lat, 'Two of the many valid paths for a three-token transcript over eight frames.'),
        key('<b>The loss does not care when a token is written.</b> Every path that produces the right text counts. A streaming model then learns that waiting is safer: '
            'a few frames later it has heard more and is surer of the word. Nothing rewards being early. The result is an <b>emission delay</b>: on our data the unregularised model '
            'wrote a word about 0.6 to 0.7 s after it was spoken.'),
        '<h2>Pushing the model to write earlier</h2>',
        '<h3>FastEmit (in the NVIDIA base model)</h3>',
        '<p>FastEmit scales up the gradient that flows through "write a token" moves relative to "blank" moves by a factor (1 + λ), with λ = 0.005 in the base configuration. '
        'It is part of NVIDIA\'s loss implementation. Our fine-tuning uses a different, GPU-compatible implementation of the transducer loss (torchaudio) that has no FastEmit, '
        'so for the first weeks of the project nothing encouraged early output.</p>',
        '<h3>Delay penalty (what we use)</h3>',
        '<p>Before the loss is computed, we add a bonus to the score of every non-blank token that is larger at early frames and negative at late frames:</p>'
        '<pre class="code">bonus(t) = λ · ( (T − 1) / 2  −  t )          t: frame index, T: number of frames, λ: strength\n\n'
        '# pilots/p1_adapt.py, inside the loss\nlogp   = log_softmax(logits)\npenalty = λ * (centre - t)                       # centre = (T-1)/2, one value per frame\n'
        'logits = logp + penalty * is_not_blank           # blank scores are left unchanged</pre>',
        '<p>A path that writes its tokens early collects positive bonuses and gets a higher score; a late path collects negative ones. '
        'Maximising the total therefore shifts probability towards early paths. The bonus exists only in training. At run time nothing changes and nothing is slower. '
        'The formula is the one used in the k2/icefall toolkit (Kang et al., 2022).</p>',
        '<h3>What it does, measured</h3>',
        (table(['Strength λ', 'Model', 'Emission delay (median)', 'First word (TTFT-stable, median)', 'WER full Dev'], rows, num=(2, 3, 4))
         + '<p class="cap">All four start from the same averaged model and use 160 ms chunks. Emission delay = time between the chunk that contains the end of the first word and the chunk at which the word appears.</p>'
         if rows else ''),
        '<p>The pattern is the central trade-off of the project: a stronger penalty removes most of the wait, and costs accuracy because the model commits with less evidence.</p>',
        '<h2>The CTC head: a training aid</h2>',
        '<p>The model has a second, much simpler output: one Linear layer on the encoder that predicts a token or blank for each frame <i>independently</i> (CTC). '
        'It is trained together with the transducer, with weight 0.3 (loss = 0.7 × transducer + 0.3 × CTC). It forces the encoder output itself to be aligned with the words, which stabilises training. '
        'We never use it to produce text, because it cannot use the history of written tokens and is a few points worse.</p>',
        '<h2>Why the first word can still change</h2>',
        '<p>Tokens are never taken back, but a <i>word</i> can grow: "▁re" is on screen first, then "member" arrives and the first word becomes "remember". '
        'TTFT counts the first appearance, TTFT-stable the moment the first word stops changing. That is why the two differ by a few hundredths of a second.</p>',
        say('A transducer looks at one frame at a time and either writes a piece of a word or says "blank, next frame". It is trained by adding up the probability of every possible timing that gives the right text, '
            'so it is never told to be quick, and a streaming model learns to wait about 0.6 seconds. We add a bonus in training for writing early. That cuts the wait to about 0.2 seconds and costs about half a point of accuracy.'),
        qa([('What does "blank" mean?', 'Write nothing for this frame and move to the next one. Most frames end in blank.'),
            ('Why is there an emission delay at all?', 'The loss sums over all alignments, early and late, so being late costs nothing, and later frames give more evidence.'),
            ('Does the delay penalty slow down the model at run time?', 'No. It only changes the training objective. The run-time computation is identical.'),
            ('What is the prediction network for?', 'It summarises the tokens written so far, so the joint network can prefer continuations that make sense ("▁re" → "member").'),
            ('Why keep a CTC head we never decode with?', 'As an auxiliary loss (weight 0.3) it keeps the encoder output aligned in time and makes training more stable.')]),
    ]
    page('learn_transducer.html', ''.join(body))


def build(runs):
    import site_learn2
    import site_models
    facts = jload(STUDY / 'model_facts.json', {})
    prof = S.profiles()
    st = run_stats(runs)
    for fn in (ch_start, ch_problem, ch_features, ch_encoder, ch_streaming, ch_transducer):
        fn(runs, st, facts, prof)
    site_learn2.build(runs, st, facts, prof)
    site_models.build(runs, st, facts, prof)
