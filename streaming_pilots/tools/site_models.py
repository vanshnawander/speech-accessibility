"""Model lineage and "training strategy, explained" for the results site.

  - lineage(): for every run, its parent (the model it started from) resolved from the queued
    --base-model (args.base_model_spec, the mirrored queue file, or the staged path).
  - explain_strategy(): every training setting of a run in plain language, grouped, with the
    differences from its parent highlighted. Used on each run page and in chapter 8.
  - chapter 10 (learn_models.html): the family tree and one row per finished model.
"""
import re

import build_site as B
import site_learn as L
import site_pages as S

E = B.E
NVIDIA = 'NVIDIA base (114M)'
GROUP_NAMES = {'cp': 'cerebral palsy', 'ds': 'Down syndrome', 'als': 'ALS', 'stroke': 'stroke', 'pd': "Parkinson's", 'typical': 'typical speech'}
MANIFESTS = {
    'train_v4_flac.jsonl': 'SAPC training set, human transcripts with disfluencies (verbatim)',
    'train_v4_fluent_flac.jsonl': 'SAPC training set, human transcripts without disfluencies (fluent)',
    'train_v4_cohere_flac.jsonl': 'SAPC training audio with transcripts written by the Cohere 2B teacher (all kept rows)',
    'train_v4_cohere_verb_flac.jsonl': 'SAPC training audio with transcripts written by the Cohere 2B teacher (disfluent utterances left out)',
    'libri_train_clean_100.jsonl': 'LibriSpeech train-clean-100: typical read English, so the model does not forget typical speech',
    'torgo_flac.jsonl': 'TORGO: a small public dysarthric corpus (8 speakers)',
    'train_v2_flac.jsonl': 'SAPC training set, earlier selection (clips up to 20 s)',
    'train_all_flac.jsonl': 'SAPC training set, all clips up to 20 s',
    'train_100h_flac.jsonl': 'a 100-hour sample of the SAPC training set',
}


def _queue_specs():
    specs = {}
    for f in (B.MIR / 'queue').glob('**/*.args'):
        lines = [x.strip() for x in f.read_text().splitlines()]
        get = lambda k: lines[lines.index(k) + 1] if k in lines and lines.index(k) + 1 < len(lines) else None  # noqa: E731
        if get('--run-dir'):
            specs[get('--run-dir')] = get('--base-model') or ''
    return specs


def lineage(runs):
    """name -> {'parent': run name | NVIDIA | None, 'members': [...], 'note': str}"""
    specs = _queue_specs()
    job2run = {j['job']: r['name'] for r in runs for j in r['jobs']}
    out = {}
    for r in runs:
        a = r['args']
        if a.get('soup_members'):
            out[r['name']] = {'parent': None, 'members': [job2run.get(x, x) for x in a['soup_members']], 'note': 'weight average'}
            continue
        spec = a.get('base_model_spec') or specs.get(a.get('run_dir') or '') or str(a.get('base_model', ''))
        m = re.search(r'(p8b_\d+)|p1_(\d+)', spec)
        if m:
            out[r['name']] = {'parent': job2run.get(m.group(1) or m.group(2)), 'members': [], 'note': ''}
        elif spec.startswith('best:'):
            cands = [job2run.get(x.strip()) for x in spec[5:].split(',')]
            cands = [c for c in cands if c]
            m6 = {x['name']: (x.get('m6') or {}).get('wer', 99) for x in runs}
            cands.sort(key=lambda c: m6.get(c, 99))
            out[r['name']] = {'parent': cands[0] if cands else None, 'members': [],
                              'note': 'started from the best of ' + ', '.join(cands) + ' on Dev-1000 (the best is shown as parent)'}
        elif 'nemotron' in spec:
            out[r['name']] = {'parent': 'NVIDIA nemotron 0.6B', 'members': [], 'note': ''}
        elif 'medium' in spec:
            out[r['name']] = {'parent': 'NVIDIA medium base (32M)', 'members': [], 'note': ''}
        elif 'nvidia' in spec or 'stt_en' in spec:
            out[r['name']] = {'parent': NVIDIA, 'members': [], 'note': ''}
        else:
            out[r['name']] = {'parent': None, 'members': [], 'note': ''}
    return out


def ancestors(name, lin, limit=12):
    chain, cur = [], name
    while cur in lin and len(chain) < limit:
        par = lin[cur]['parent']
        if par is None:
            if lin[cur]['members']:
                chain.append('average of ' + str(len(lin[cur]['members'])) + ' models')
            break
        chain.append(par)
        cur = par
    return chain


# ------------------------------------------------------------------ plain-language explanation of settings
def _mix(v, a):
    parts = []
    for item in str(v).split(','):
        man, _, hrs = item.partition(':')
        parts.append(f'<li><b>up to {E(hrs)} h</b> of <code>{E(man)}</code>: {E(MANIFESTS.get(man, "see the Data page"))}</li>')
    return 'The training pool. Each source is listed with the number of hours taken from it:<ul>' + ''.join(parts) + '</ul>'


def _shares(v, a):
    if not v:
        return 'No re-weighting: each disorder is drawn in proportion to its hours in the pool ("natural shares").'
    items = [x.split(':') for x in str(v).split(',')]
    txt = ', '.join(f'{GROUP_NAMES.get(k, k)} {s}%' for k, s in items)
    return (f'Share of the audio the model sees, by group: {E(txt)}. Recordings are sampled so that these shares hold, whatever the size of each group. '
            'Hard groups (CP, DS) can be shown more often than their natural share; the price is that the same speakers repeat more.')


def _aug(v, a):
    if not v:
        return 'No waveform augmentation.'
    groups, _, rest = str(v).partition(';')
    opts = dict(x.split('=') for x in rest.split(';') if '=' in x)
    return (f'For recordings of {E(", ".join(GROUP_NAMES.get(g, g) for g in groups.split(",")))}: each time one is drawn it is kept unchanged with probability '
            f'{E(opts.get("orig", "0.4"))}, otherwise one change is applied: speed × {E(opts.get("speed", "0.85–1.15"))} (resampling, so pitch moves too and it sounds like a different, '
            f'slower or faster speaker) or volume × {E(opts.get("volume", "0.5, 1.6"))}. This makes repeats of the same recording differ.')


def _ctx(v, a):
    ms = [f'{(int(x.split(",")[1]) + 1) * 80} ms' for x in str(v).split(';')]
    one = 'Only one chunk size is trained.' if len(ms) == 1 else 'Each step picks one at random, so the same weights work at every listed chunk size.'
    return f'Chunk sizes used in training: {", ".join(ms)} (left context {str(v).split(",")[0]} frames = 5.6 s). {one}'


def _delay(v, a):
    if not v:
        return 'Off. Nothing rewards early output, so the model writes words about 0.6 s after they are spoken.'
    return (f'On, strength λ = {v}. In training, every non-blank token gets a bonus for early frames and a malus for late frames, which moves the model towards writing words sooner '
            '(chapter 5). Larger λ: lower latency, slightly higher WER.')


def _specaug(v, a):
    if a.get('spec_aug_masks'):
        f, t = str(a['spec_aug_masks']).split(',')
        return f'{f} frequency mask(s) and {t} time mask(s) per recording: random stripes of the spectrogram are hidden during training.'
    scale = a.get('spec_aug_scale', 1.0)
    return ('Inherited from the starting model (0 frequency masks, 2 time masks of up to 5% of the recording).' if scale == 1.0 else
            f'Number of masks scaled by {scale} relative to the starting model.')


def _steps(v, a):
    acc, bd = a.get('accumulate') or 1, a.get('batch_duration') or 0
    if bd:
        hours = v * acc * bd / 3600
        return (f'{v:,} weight updates. Each update uses {acc} batches of up to {bd:.0f} s of audio ({acc * bd / 60:.0f} minutes per update), '
                f'so the run hears about {hours:,.0f} hours of audio in total.')
    return f'{v:,} weight updates.'


ARG_DOC = [
    # (group, key, label, explain(value, args) -> html)
    ('Starting point', 'base_model', 'Starts from', None),
    ('Data', 'mix', 'Training data', _mix),
    ('Data', 'group_shares', 'Group sampling', _shares),
    ('Data', 'group_augment', 'Waveform augmentation', _aug),
    ('Data', 'perturb_speed', 'Global speed perturbation', lambda v, a: 'Every recording is drawn at 0.9×, 1.0× or 1.1× speed.' if v else None),
    ('Data', 'max_duration', 'Longest clip', lambda v, a: f'Recordings longer than {v:.0f} s are left out (they do not fit in GPU memory with the others).'),
    ('Data', 'add_digit_tokens', 'Digit tokens', lambda v, a: 'The vocabulary was extended with digits and a few symbols so transcripts such as "20%" can be learned.' if v else None),
    ('Batches and optimiser', 'steps', 'Length', _steps),
    ('Batches and optimiser', 'batch_duration', 'Batch', lambda v, a: (f'Batches are filled by duration: up to {v:.0f} s of audio each, with recordings of similar length grouped together so little padding is wasted.' if v else f'{a.get("batch_size")} recordings per batch.')),
    ('Batches and optimiser', 'accumulate', 'Gradient accumulation', lambda v, a: f'Gradients of {v} batches are added before one weight update. This imitates a {v}× larger batch on an 11 GB GPU.'),
    ('Batches and optimiser', 'lr', 'Learning rate', lambda v, a: f'Peak {v:g}, reached after {a.get("warmup")} warm-up updates, then lowered along a cosine curve to 5% of the peak. '
                                                               + ('This is a gentle rate: the model is adjusted, not retrained.' if v <= 5e-5 else 'Twice the gentle rate used in most later runs: moves further from the starting model.')),
    ('Batches and optimiser', 'optim_name', 'Optimiser', lambda v, a: 'AdamW (β 0.9 / 0.98, weight decay 0.001).' if v == 'adamw' else 'Adafactor: an optimiser with a very small memory footprint, needed for the 0.6B model on 11 GB.'),
    ('Batches and optimiser', 'ema_decay', 'Weight averaging (EMA)', lambda v, a: (f'A running average of the weights is kept (decay {v}: roughly the last {1 / (1 - v):,.0f} updates). At the end both the raw and the averaged weights are scored on Dev-1000 and the better one is saved.' if v else 'Off.')),
    ('Model and regularisation', 'train_contexts', 'Streaming contexts', _ctx),
    ('Model and regularisation', 'spec_aug_scale', 'SpecAugment', _specaug),
    ('Model and regularisation', 'dropout', 'Dropout', lambda v, a: (f'All encoder dropout probabilities set to {v}.' if v is not None and v >= 0 else 'Inherited from the starting model (0.05 in the encoder, 0.2 in the prediction and joint networks).')),
    ('Model and regularisation', 'grow_layers', 'Extra layers', lambda v, a: f'Encoder layers {v} are duplicated before training (17 → {17 + len(str(v).split(","))} layers).' if v else None),
    ('Model and regularisation', 'mamba_mixer', 'Attention replaced', lambda v, a: 'Every self-attention block is replaced by a state-space ("Mamba-style") mixer initialised from the attention weights.' if v else None),
    ('Model and regularisation', 'freeze_layers', 'Frozen layers', lambda v, a: f'The subsampling and the lowest {v} encoder layers are not updated.' if v else None),
    ('Loss', 'ctc_weight', 'Loss', lambda v, a: f'{1 - v:.1f} × transducer loss + {v} × CTC loss (the CTC head is a training aid; chapter 5).'),
    ('Loss', 'delay_penalty', 'Delay penalty', _delay),
    ('Loss', 'phone_ctc_layer', 'Phoneme loss', lambda v, a: (f'An extra CTC loss on 39 phonemes at encoder layer {v} (weight {a.get("phone_ctc_weight")}), removed after training.' if v is not None and v >= 0 else None)),
    ('Checks during the run', 'eval_every_steps', 'Evaluation', lambda v, a: (f'Every {v:,} updates the model is scored on Dev-1000 (160 ms chunks, raw and averaged weights): the learning curve below.' if v else None)),
    ('Checks during the run', 'checkpoint_minutes', 'Checkpoints', lambda v, a: (f'A resume point is saved every {v:.0f} minutes, so a node failure costs at most that much training.' if v else None)),
]
COMPARE_KEYS = ['mix', 'group_shares', 'group_augment', 'perturb_speed', 'steps', 'lr', 'accumulate', 'batch_duration', 'train_contexts',
                'spec_aug_scale', 'spec_aug_masks', 'dropout', 'delay_penalty', 'ctc_weight', 'ema_decay', 'grow_layers', 'mamba_mixer',
                'phone_ctc_layer', 'optim_name', 'max_duration', 'freeze_layers']


def diff_from_parent(a, pa):
    out = []
    for k in COMPARE_KEYS:
        if a.get(k) != pa.get(k) and not (a.get(k) in (None, '', False, 0, 0.0, -1, -1.0) and pa.get(k) in (None, '', False, 0, 0.0, -1, -1.0)):
            out.append((k, pa.get(k), a.get(k)))
    return out


def explain_strategy(r, lin, by, prefix=''):
    """HTML: lineage chain, what changed vs the parent, and every setting in plain language."""
    a = r['args']
    name = r['name']
    info = lin.get(name, {'parent': None, 'members': [], 'note': ''})
    link = lambda n: f'<a href="{prefix}runs/{E(n)}.html">{E(n)}</a>' if n in by else E(n)  # noqa: E731
    sec = []
    if a.get('soup_members'):
        mem = info['members']
        kind = 'uniform average of all candidates' if str(a.get('base_model', '')).startswith('uniform') else 'greedy selection'
        sec.append('<p><b>This model was not trained.</b> Its weights are the plain average of the weights of '
                   f'{len(mem)} fine-tuned models that share a starting point ({kind}): ' + ', '.join(link(m) for m in mem) + '. '
                   'Averaging works because models fine-tuned from the same start stay close to each other in weight space; the average usually sits in a flatter, better region than any member. '
                   f'Same architecture, same run-time cost. See <a href="{prefix}learn_methods.html#soup">chapter 9</a>.</p>')
        tr = (r['final'] or {}).get('summary', {}).get('soup_trace') if r.get('final') else None
        if tr and 'greedy' in kind:
            rows = ''.join(f'<tr><td>{link(by_job(by, t["add"]))}</td><td class="n">{t["wer"]:.2f}</td><td>{"kept" if t["kept"] else "rejected"}</td></tr>' for t in tr)
            sec.append('<p>Greedy selection, in order (WER of the running average on the selection half of Dev-1000 after adding each candidate):</p>'
                       f'<div class="tw"><table><tr><th>Candidate added</th><th class="n">WER after adding</th><th>Decision</th></tr>{rows}</table></div>')
        return ''.join(sec)
    chain = ancestors(name, lin)
    if chain:
        sec.append('<p><b>Lineage:</b> ' + ' ← '.join([E(name)] + [link(c) for c in chain]) + '</p>')
    if info.get('note'):
        sec.append(f'<p class="muted">{E(info["note"])}</p>')
    par = by.get(info.get('parent'))
    if par and not par['args'].get('soup_members'):
        d = diff_from_parent(a, par['args'])
        if d:
            show = lambda v: 'not set' if v in (None, '') else str(v)  # noqa: E731
            rows = ''.join(f'<tr><td><code>{E(k)}</code></td><td>{E(show(o))}</td><td><b>{E(show(n))}</b></td></tr>' for k, o, n in d)
            sec.append(f'<h3>What is different from its parent ({link(par["name"])})</h3><div class="tw"><table><tr><th>Setting</th><th>Parent</th><th>This run</th></tr>{rows}</table></div>')
        else:
            sec.append(f'<p>Same settings as its parent {link(par["name"])}: a continuation or a repeat with a different data order.</p>')
    elif par:
        sec.append(f'<p>Its parent {link(par["name"])} is an averaged model (no training settings of its own), so the full recipe is listed below.</p>')
    groups = {}
    for g, k, label, fn in ARG_DOC:
        if fn is None:
            continue
        try:
            txt = fn(a.get(k), a)
        except Exception:  # noqa: BLE001
            txt = None
        if txt:
            groups.setdefault(g, []).append((label, txt))
    for g, items in groups.items():
        sec.append(f'<h3>{E(g)}</h3><div class="kv2">' + ''.join(f'<div>{E(l)}</div><div>{t}</div>' for l, t in items) + '</div>')
    return ''.join(sec)


def by_job(by, job):
    for n, r in by.items():
        if any(j['job'] == job for j in r['jobs']):
            return n
    return job


def one_line(r, lin, by):
    """A short human sentence: what this run changed."""
    a = r['args']
    if a.get('soup_members'):
        kind = 'Uniform' if str(a.get('base_model', '')).startswith('uniform') else 'Greedy'
        return f'{kind} weight average of {len(a["soup_members"])} models (no training).'
    desc = (r.get('desc') or {}).get('comment')
    if desc:
        return desc[:260]
    par = by.get(lin.get(r['name'], {}).get('parent'))
    if par and not par['args'].get('soup_members'):
        d = diff_from_parent(a, par['args'])
        if d:
            return 'Changed vs parent: ' + '; '.join(human_diff(k, o, n) for k, o, n in d[:5])
    return B.key_changes(a)


def human_diff(k, old, new):
    unset = lambda v: v in (None, '', False, -1, -1.0)  # noqa: E731
    if k == 'mix':
        o = {x.split(':')[0] for x in str(old or '').split(',')}
        n = {x.split(':')[0] for x in str(new or '').split(',')}
        add, rem = sorted(n - o), sorted(o - n)
        if not add and not rem:
            return 'different hours per data source'
        return 'data: ' + ', '.join(['adds ' + x.replace('.jsonl', '') for x in add] + ['drops ' + x.replace('.jsonl', '') for x in rem])
    names = {'group_shares': 'group shares', 'steps': 'updates', 'lr': 'learning rate', 'spec_aug_scale': 'SpecAugment scale', 'dropout': 'dropout',
             'delay_penalty': 'delay penalty λ', 'perturb_speed': 'global speed perturbation', 'group_augment': 'waveform augmentation',
             'train_contexts': 'training chunk contexts', 'accumulate': 'batches per update', 'batch_duration': 'seconds per batch', 'ema_decay': 'weight averaging',
             'grow_layers': 'duplicated layers', 'mamba_mixer': 'state-space mixer', 'phone_ctc_layer': 'phoneme loss at layer', 'max_duration': 'longest clip (s)',
             'spec_aug_masks': 'SpecAugment masks', 'optim_name': 'optimiser', 'ctc_weight': 'CTC weight', 'freeze_layers': 'frozen layers'}
    label = names.get(k, k)
    if unset(old):
        return f'{label}: {new}'
    if unset(new):
        return f'{label}: off (was {old})'
    return f'{label} {old} → {new}'


# ------------------------------------------------------------------ chapter 10
GENERATIONS = [
    ('Base', ['NVIDIA base (114M)'], 'Pretrained on typical English. Never saw dysarthric speech.'),
    ('First fine-tunes', ['run_large_all', 'run_v2'], 'Adapt the whole network to SAPC. Dev-1000 subset: 15.0, then 13.6 (no full-Dev run for these two).'),
    ('Balancing', ['run_v3b2', 'run_v4b', 'run_v4bl'], 'v3: sample CP and DS more often, keep averaged weights. v4: half the SpecAugment, dropout 0.05. Full Dev 14.15 → 13.57.'),
    ('Stronger shares', ['run_v5_combo', 'run_v5_control', 'run_v5_reg025'], 'CP 32% and DS 26% of the audio: 13.40.'),
    ('Variants', ['run_v7_anneal', 'run_v7_phonectc', 'run_v8_groupaug', 'run_v8_aug_halfshares'], 'Augmentation, phoneme loss, lower LR: all within 0.1.'),
    ('First soup', ['soup_p8b_96722'], 'Average six of the above: 12.92. The largest single gain.'),
    ('From the soup', ['run_s3_soup_halfshares', 'run_s4_soup_delay005', 'run_a14_soup_verbatim_cohere_heavy', 'run_a22_soup_verbatim_cohere_heavy_delay'],
     'Continue from the soup with one change each: delay penalty, teacher transcripts.'),
    ('Second soups', ['soup_p8b_99147', 'soup_p8b_100646'], 'Average the continuations: most accurate (12.69) and best fast model (13.45 at 0.76 s).'),
]


def tree_svg(st):
    colw, top = 150, 70
    w = 30 + len(GENERATIONS) * colw
    s, pos = [], {}
    maxn = max(len(g[1]) for g in GENERATIONS)
    h = top + maxn * 74 + 20
    for gi, (title, names, _) in enumerate(GENERATIONS):
        x = 20 + gi * colw
        s.append(L.note(x + 65, 26, title, 'middle', 't'))
        s.append(L.note(x + 65, 44, f'step {gi}', 'middle'))
        for ni, n in enumerate(names):
            y = top + ni * 74
            d = st.get(n, {})
            sub = (f'{d["fd6"]:.2f}' + (f' / {d["fd1"]:.2f}' if d.get('fd1') else '') if d.get('fd6') else
                   ('typical speech only' if gi == 0 else f'subset {d["dev6"]:.1f}' if d.get('dev6') else 'no full Dev'))
            short = n.replace('run_', '').replace('soup_p8b_', 'soup ').replace('_soup_', ' ').replace('verbatim_cohere', 'KD').replace('_', ' ')[:19]
            cls = 'h' if n.startswith('soup') else 'b'
            s.append(L.box(x, y, 130, 54, short, sub, cls=cls))
            pos[n] = (x, y)
    edges = [('NVIDIA base (114M)', 'run_large_all'), ('run_large_all', 'run_v2'), ('run_v2', 'run_v3b2'), ('run_v3b2', 'run_v4b'), ('run_v3b2', 'run_v4bl'),
             ('run_v4bl', 'run_v5_combo'), ('run_v4bl', 'run_v5_control'), ('run_v4bl', 'run_v5_reg025'), ('run_v5_combo', 'run_v7_anneal'),
             ('run_v5_combo', 'run_v7_phonectc'), ('run_v5_combo', 'run_v8_groupaug'), ('run_v5_combo', 'run_v8_aug_halfshares'),
             ('run_v7_anneal', 'soup_p8b_96722'), ('run_v7_phonectc', 'soup_p8b_96722'), ('run_v8_groupaug', 'soup_p8b_96722'),
             ('soup_p8b_96722', 'run_s3_soup_halfshares'), ('soup_p8b_96722', 'run_s4_soup_delay005'), ('soup_p8b_96722', 'run_a14_soup_verbatim_cohere_heavy'),
             ('soup_p8b_96722', 'run_a22_soup_verbatim_cohere_heavy_delay'), ('run_s3_soup_halfshares', 'soup_p8b_99147'),
             ('run_a22_soup_verbatim_cohere_heavy_delay', 'soup_p8b_100646'), ('run_s4_soup_delay005', 'soup_p8b_100646')]
    for a, b in edges:
        if a in pos and b in pos:
            (x1, y1), (x2, y2) = pos[a], pos[b]
            if x2 > x1:
                s.append(L.arr(x1 + 130, y1 + 27, x2, y2 + 27))
            else:
                s.append(f'<path d="M{x1 + 65},{y1 + 54} L{x2 + 65},{y2}" class="a" marker-end="url(#m1)"/>')
    return L.dg(w, h, ''.join(s))


def ch_models(runs, st, facts, prof):
    lin = lineage(runs)
    by = {r['name']: r for r in runs}
    fin = [r for r in runs if r.get('m6') or r['args'].get('soup_members')]
    fin.sort(key=lambda r: (st[r['name']]['fd1'] is None and st[r['name']]['fd6'] is None, st[r['name']]['fd6'] or 99, st[r['name']]['dev6'] or 99))
    rows = []
    for r in fin:
        d = st[r['name']]
        info = lin.get(r['name'], {})
        par = info.get('parent') or (f'average of {len(info.get("members", []))}' if info.get('members') else '—')
        par_html = L.rl(par) if par in by else E(par)
        rows.append([L.rl(r['name']), par_html, E(one_line(r, lin, by)), L.nz(d['fd6']), L.nz(d['fd1']), L.nz(d['lat1'], 2, ' s'), L.nz(d['dev6'])])
    gen_rows = [[f'<b>{E(t)}</b>', ', '.join((L.rl(n) if n in by else E(n)) for n in names), E(txt)] for t, names, txt in GENERATIONS]
    body = [
        '<p class="lead">Every model on the leaderboard descends from one pretrained network. This chapter shows the path, and gives, for every finished model, '
        'the model it started from and the one thing it changed. Click a model for its full recipe in plain language.</p>',
        '<h2>The main line</h2>',
        L.fig(tree_svg(st), 'The path from the NVIDIA base to today\'s best models. Blue: trained. Orange: weight averages. Under each name: full-Dev WER at 560 ms / 160 ms chunks. '
                            'Only the main line is drawn; the table below lists every model.'),
        L.table(['Step', 'Models', 'What happened'], gen_rows),
        L.key('<b>How to read a model\'s name.</b> <code>v2…v9</code>: generations of plain fine-tuning. <code>s…</code>: runs continued from the first soup. '
              '<code>a…</code>: runs with teacher transcripts and/or the delay penalty. <code>soup p8b_…</code>: weight averages. '
              'The number at the end of a page title is the cluster job that produced the saved weights.'),
        '<h2>Three patterns worth teaching</h2>',
        '<ol><li><b>Each plain fine-tuning generation gave less.</b> From v3 to v5 full-Dev WER fell from 14.15 to 13.40; the next variants (v7, v8) all landed between 13.29 and 13.38. '
        'More of the same training had stopped helping.</li>'
        '<li><b>Averaging the near-identical variants gave more than any of them.</b> Six models at 13.3–13.7 averaged to 12.92.</li>'
        '<li><b>Fine-tuning an averaged model gives part of the gain back.</b> Runs continued from a soup score 13.1–13.4 on their own, and have to be averaged again. '
        'The pattern "average → continue with a variation → average again" produced both of today\'s best models.</li></ol>',
        '<h2>Every finished model</h2>',
        '<p class="cap">Sorted by full-Dev WER at 560 ms. WER 160 ms and latency are measured for the key models only; "—" = not measured. '
        'Dev-1000 is the 1,000-recording subset (reads about 2 points lower).</p>',
        L.table(['Model', 'Started from', 'What it changed', 'WER 560 ms', 'WER 160 ms', 'First word, 160 ms', 'Dev-1000'], rows, num=(3, 4, 5, 6)),
        L.say('All models descend from one NVIDIA network. Plain fine-tuning took it to about 13.4 and then stalled. '
              'Averaging the weights of six near-identical fine-tunes gave 12.9. Continuing from that average with teacher transcripts and a penalty on late output, '
              'and averaging again, gave the two current best models: 12.7 for accuracy, and 13.45 at 0.76 seconds for speed.'),
    ]
    L.page('learn_models.html', ''.join(body), wide=True)


def build(runs, st, facts, prof):
    ch_models(runs, st, facts, prof)
