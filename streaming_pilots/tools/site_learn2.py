"""Learn section, chapters 6-9, 11 and the teaching kit (see site_learn.py for the rules)."""
import build_site as B
import site_learn as L
import site_models as M

E, jload = B.E, B.jload
SP, STUDY = B.SP, B.SP / 'results' / 'study'
nz, rl, table, fig, say, key, caution, qa = L.nz, L.rl, L.table, L.fig, L.say, L.key, L.caution, L.qa
MEAS, EST, NOT = '<span class="st m">measured</span>', '<span class="st e">estimate</span>', '<span class="st n">not measured</span>'
CPU_KEYS = [('pre_encode', 'subsampling'), ('enc.ff1', 'feed-forward 1'), ('enc.mixer', 'self-attention'), ('enc.conv', 'convolution'),
            ('enc.ff2', 'feed-forward 2'), ('enc.layer_other', 'norms + residuals'), ('prediction_net', 'prediction network'),
            ('decode_loop_other', 'joint + greedy loop')]


def res_rows(st, names):
    rows = []
    for n, what in names:
        d = st.get(n)
        if not d:
            continue
        rows.append([rl(n), what, nz(d['fd6']), nz(d['fd1']), nz(d['lat1'], 2, ' s'), nz(d['dev6']), nz(d['dev1'])])
    return rows


def res_table(st, names):
    rows = res_rows(st, names)
    if not rows:
        return ''
    return table(['Model', 'What it tests', 'Full Dev 560 ms', 'Full Dev 160 ms', 'First word 160 ms', 'Dev-1000 560', 'Dev-1000 160'], rows, num=(2, 3, 4, 5, 6)) + \
        '<p class="cap">"—" = not measured. Dev-1000 is the 1,000-recording subset, about 2 points lower than full Dev.</p>'


def probe():
    p = jload(STUDY / 'opt_probe.json', {})
    return {v['name']: v for v in p.get('variants', [])}, p


# ------------------------------------------------------------------ chapter 6
def ch_time(runs, st, facts, prof):
    pick = [('soup_p8b_96722', 'an6', 'Averaged model, no penalty · 560 ms chunks'), ('soup_p8b_96722', 'an1', 'Same model · 160 ms chunks'),
            ('run_s4_soup_delay005', 'an1', 'Delay penalty λ 0.005 · 160 ms'), ('soup_p8b_100646', 'an1', 'Best fast model (λ 0.0075–0.01) · 160 ms')]
    lat_rows, lat_tab = [], []
    for n, k, label in pick:
        an = (st.get(n) or {}).get(k)
        if not an:
            continue
        s = {x: an['summary'][x]['median'] for x in ('speak', 'chunk', 'emit', 'compute', 'ttft_stable')}
        rest = max(s['ttft_stable'] - s['speak'] - s['chunk'] - s['emit'] - s['compute'], 0)
        lat_rows.append((label, {'speak': s['speak'], 'chunk': s['chunk'], 'emit': s['emit'], 'compute': s['compute'], 'rest': rest, '_total': s['ttft_stable']}))
        lat_tab.append([E(label), f'{s["speak"]:.2f}', f'{s["chunk"]:.2f}', f'{s["emit"]:.2f}', f'{s["compute"]:.2f}', f'{rest:.2f}', f'<b>{s["ttft_stable"]:.2f}</b>'])
    lat_keys = [('speak', 'saying the first word'), ('chunk', 'waiting for the chunk to fill'), ('emit', 'emission delay (model waits)'), ('compute', 'computing'), ('rest', 'rest (rounding to 100 ms pieces)')]
    cpu_rows, per_tab = [], []
    for k, label in (('92970_r1', '160 ms chunks · 4 threads'), ('92970_r6', '560 ms chunks · 4 threads'), ('92970_r13', '1,120 ms chunks · 4 threads'), ('92970_r6_t1', '560 ms chunks · 1 thread')):
        p = prof.get(k)
        if not p:
            continue
        cpu_rows.append((label, {**{kk: p['per_step_ms'].get(kk, 0) for kk, _ in CPU_KEYS}, '_total': p['step_ms']['mean']}))
        steps_s = 1000 / p['chunk_ms']
        per_tab.append([E(label), f'{p["step_ms"]["mean"]:.1f}', f'{p["step_ms"]["p90"]:.1f}', f'{steps_s:.2f}', f'{p["step_ms"]["mean"] * steps_s:.0f}',
                        f'{100 * p["rtf"]:.0f}%', f'{100 * p["step_ms"]["p90"] / p["chunk_ms"]:.0f}%'])
    p1, p6 = prof.get('92970_r1', {}), prof.get('92970_r6', {})
    ms1 = p1.get('per_step_ms', {})
    step1 = (p1.get('step_ms') or {}).get('mean', 0) or 1
    share = lambda k: 100 * ms1.get(k, 0) / step1  # noqa: E731
    mac, ms6 = p6.get('macs_per_step_M', {}), p6.get('per_step_ms', {})
    mac_tot = sum(mac.values()) or 1
    t_tot = sum(ms6.get(k, 0) for k, _ in CPU_KEYS) or 1
    mac_rows = [[E(lbl), f'{mac.get(k, 0):,.0f}', f'{100 * mac.get(k, 0) / mac_tot:.0f}%', f'{ms6.get(k, 0):.1f}', f'{100 * ms6.get(k, 0) / t_tot:.0f}%']
                for k, lbl in CPU_KEYS if k in ('pre_encode', 'enc.ff1', 'enc.mixer', 'enc.conv', 'enc.ff2', 'prediction_net')]
    pl = p6.get('per_layer_ms', {})
    layer_ms = [pl.get(f'L{i:02d}.layer') for i in range(17) if pl.get(f'L{i:02d}.layer')]
    best = (st.get('soup_p8b_100646') or {}).get('an1')
    bs = {x: best['summary'][x]['median'] for x in ('speak', 'chunk', 'emit', 'compute', 'ttft_stable')} if best else None
    body = [
        '<p class="lead">"Time" means two different things in a streaming recogniser, and they are often confused. '
        '<b>Latency</b> is how long the user waits for a word. <b>Compute</b> is how long the CPU works per step. '
        'This chapter measures both and shows that, for this system, latency is almost entirely <i>waiting</i>, not computing.</p>',
        '<h2>Part A · Latency: where the 0.76 to 1.35 seconds go</h2>',
        '<p>For every test recording we split the time between the start of speech and the stable first word into parts, using the word timings of the reference '
        '(forced alignment), the chunk schedule, and the time stamps logged by the test harness.</p>',
        fig(L.hstack(lat_rows, lat_keys, unit=' s', digits=2, label_w=330), 'Median TTFT-stable of four models, split into its parts (Track 2 harness, 114 recordings, 4 CPUs). '
            'Each part is a median over recordings, so the parts need not add up exactly; the number at the end is the measured median of the total.') if lat_rows else '',
        table(['Model · chunk', 'Speaking', 'Chunk wait', 'Emission delay', 'Compute', 'Rest', 'TTFT-stable'], lat_tab, num=(1, 2, 3, 4, 5, 6)) if lat_tab else '',
        '<h3>The five parts</h3>',
        table(['Part', 'What it is', 'What controls it', 'Can we reduce it?'],
              [['<b>Speaking</b>', 'The person is still saying the first word. The clock started when they began.', 'The speaker and the word. Median 0.40 s here; longer for slower speech.',
                'No, unless the model guessed the word before it ends.'],
               ['<b>Chunk wait</b>', 'The word has ended but the chunk that contains its end is not complete yet.', 'Chunk size, and the 100 ms pieces in which audio arrives.',
                'Yes: smaller chunks. 560 → 160 ms saves about 0.17 s. It costs accuracy (less lookahead).'],
               ['<b>Emission delay</b>', 'The chunk with the word has been processed, but the transducer writes the word only one or more chunks later.', 'The training objective (chapter 5).',
                'Yes: the delay penalty. 0.6–0.7 s → 0.2 s. It costs accuracy.'],
               ['<b>Compute</b>', 'CPU time of the step that produces the word.', 'Model size, threads, numeric precision.', 'Yes, but it is already about 0.05 s.'],
               ['<b>Rest</b>', 'Rounding: results can only be returned when a 100 ms piece is handed to the model.', 'The harness.', 'No.']]),
        key('<b>The trap.</b> Making the chunk smaller without touching the objective barely helps: the model simply waits <i>more chunks</i> before writing. '
            'In the second bar the chunk wait fell by 0.17 s and the emission delay grew by 0.10 s. The emission delay was the real problem, and it is fixed in training, not in the run-time code.'),
        (f'<p><b>What is left for the best fast model.</b> {bs["speak"]:.2f} s speaking + {bs["chunk"]:.2f} s chunk wait + {bs["emit"]:.2f} s emission delay + {bs["compute"]:.2f} s compute, '
         f'measured total {bs["ttft_stable"]:.2f} s against a target of 0.70 s. Compute is {100 * bs["compute"] / bs["ttft_stable"]:.0f}% of it. '
         'To get under 0.70 s, the remaining emission delay has to shrink further (a stronger penalty, at a cost in accuracy) or the chunk has to shrink to 80 ms (not tested).</p>' if bs else ''),
        '<h2>Part B · Compute: what one step costs on the CPU</h2>',
        '<p>One "step" = the model receives one chunk and returns the text so far. We timed every component inside the real streaming loop, on 40 test recordings, with 4 CPU threads as in the competition.</p>',
        fig(L.hstack(cpu_rows, CPU_KEYS, unit=' ms', digits=1, label_w=250), 'Mean time of one streaming step, by component (114M model). '
            'Feature extraction (about 1.2 ms per audio piece) is not included.') if cpu_rows else '',
        table(['Setting', 'Mean step (ms)', 'p90 step (ms)', 'Steps per second of audio', 'CPU ms per second of audio', 'Real-time factor', 'p90 step as share of chunk'], per_tab, num=(1, 2, 3, 4, 5, 6)) if per_tab else '',
        '<h3>Four things this measurement teaches</h3>',
        f'<ol><li><b>Attention is the largest part</b>, {share("enc.mixer"):.0f}% of a 160 ms step, followed by the convolution ({share("enc.conv"):.0f}%) and the two feed-forward blocks '
        f'({share("enc.ff1") + share("enc.ff2"):.0f}% together). The transducer (prediction network, joint, greedy loop) is {share("prediction_net") + share("decode_loop_other"):.0f}%: decoding is not where the time is.</li>'
        '<li><b>A step costs almost the same whatever the chunk size.</b> A 560 ms step processes 3.5 times more audio than a 160 ms step and takes only about 17% longer. '
        'The reason: with 2 or 7 frames per step the tensors are tiny, and most of the time is fixed overhead: 17 layers, each a few dozen small operations, plus an attention that always looks at the 70-frame cache.</li>'
        '<li><b>So smaller chunks cost CPU.</b> At 160 ms the model runs 6.25 steps per second of audio and uses about 30% of real time on 4 threads; at 560 ms, 1.8 steps and about 11%. '
        'Low latency is paid for in CPU, not in a slower response.</li>'
        '<li><b>The slow steps matter, not the mean.</b> The p90 step at 160 ms is about 73 ms, 46% of the chunk. If a step ever takes longer than the chunk, audio piles up and latency grows. '
        'This headroom is the real limit on model size at 160 ms.</li></ol>',
        (f'<p>Every layer costs about the same: {min(layer_ms):.2f} to {max(layer_ms):.2f} ms per layer at 560 ms {MEAS}. There is no "expensive layer" to target; cost is proportional to depth.</p>' if layer_ms else ''),
        '<h3>Arithmetic is not time</h3>',
        '<p>A common shortcut is to count multiply-adds (MACs) and assume time follows. For small streaming tensors it does not:</p>',
        table(['Component', 'Multiply-adds per step (millions)', 'Share of arithmetic', 'Time per step (ms)', 'Share of time'], mac_rows, num=(1, 2, 3, 4)) if mac_rows else '',
        '<p class="cap">560 ms chunks, 4 threads.</p>',
        '<p>Attention does about 70% of the arithmetic and takes about 40% of the time; the convolution does about 4% of the arithmetic and takes about 15% of the time. '
        'Small operations are dominated by per-call overhead (memory allocation, thread hand-off, Python), large matrix products are executed very efficiently. '
        'Two consequences for optimisation: more threads help little (next chapter), and removing whole operations helps more than making each one smaller.</p>',
        caution('<b>Why is the attention arithmetic so large?</b> In this implementation the cache stores each layer\'s <i>input</i> frames. At every step the layer recomputes the key and value projections of all 70 cached frames, '
                'and the projection of the relative-position table, although both are the same as in the previous step. About 90% of the attention arithmetic is this repeated work. '
                'It is a clear engineering opportunity (chapter 7), not yet implemented.'),
        '<h2>Memory</h2>',
        f'<p>Weights: {facts.get("total", 0) / 1e6:.1f}M parameters × 4 bytes = {facts.get("total", 0) * 4 / 1e6:.0f} MB. Caches per stream: about 2.7 MB. Memory is not a constraint for one stream.</p>',
        say('Latency is mostly waiting. Of 0.76 seconds for our best fast model, 0.40 is the person saying the word, 0.08 is waiting for the audio chunk to fill, 0.20 is the model choosing to wait, and only 0.05 is computing. '
            'The big win came from training the model to write earlier, not from faster code. On the compute side, one step costs about 48 milliseconds on four threads almost regardless of chunk size, '
            'attention is the biggest part, and small chunks mean more steps per second, so low latency costs CPU.'),
        qa([('We halve the compute time per step. How much does TTFT-stable improve?', 'About 0.025 s out of 0.76 s. Compute is only 0.05 s of the total.'),
            ('Why did 160 ms chunks alone not give low latency?', 'The model waited more chunks before writing (emission delay grew from 0.6 to 0.7 s). The chunk size only removes the chunk wait.'),
            ('Why does a 560 ms step cost nearly the same as a 160 ms step?', 'With a handful of frames per step, fixed overhead and the attention over the 70-frame cache dominate; the number of new frames matters little.'),
            ('What limits the model size at 160 ms chunks?', 'The slow steps: p90 is already 46% of the chunk on 4 threads. A model three times larger (the 0.6B model: 163 ms per step) cannot keep up.')]),
    ]
    L.page('learn_time.html', ''.join(body), wide=True)


# ------------------------------------------------------------------ chapter 7
def ch_optimize(runs, st, facts, prof):
    pv, pmeta = probe()
    base = pv.get('baseline (fp32, 4 threads, left 70)')
    def v(name, field='step_ms_mean'):
        x = pv.get(name)
        return x[field] if x else None
    def cmp(name):
        x = pv.get(name)
        if not x or not base:
            return 'measurement running'
        return (f'{x["step_ms_mean"]:.1f} ms per step (baseline {base["step_ms_mean"]:.1f}; {100 * (x["step_ms_mean"] / base["step_ms_mean"] - 1):+.0f}%), '
                f'p90 {x["step_ms_p90"]:.0f} ms; WER on the 114 test recordings {x["wer_114"]:.1f} (baseline {base["wer_114"]:.1f})')
    probe_rows = [[E(x['name']), x['threads'], f'{x["left"]} / {(x["right"] + 1) * 80} ms', f'{x["step_ms_mean"]:.1f}', f'{x["step_ms_p90"]:.1f}', f'{100 * x["rtf"]:.0f}%', f'{x["wer_114"]:.1f}', E(x.get('note', ''))]
                  for x in pmeta.get('variants', [])]
    s0, s4, s10, s7, c5, b1 = (st.get(n, {}) for n in ('soup_p8b_96722', 'run_s4_soup_delay005', 'run_s10_soup_delay0075', 'run_s7_soup_delay010', 'soup_p8b_100646', 'soup_p8b_99147'))
    g24, mam, p6, p1, nem = prof.get('grow24_r6', {}), prof.get('mamba_r6', {}), prof.get('92970_r6', {}), prof.get('92970_r1', {}), prof.get('nemotron06_r1', {})
    sm = lambda p: (p.get('step_ms') or {}).get('mean')  # noqa: E731
    per_layer = (sm(g24) - sm(p6)) / 7 if sm(g24) and sm(p6) else None
    A = [
        ['Smaller chunk (560 → 160 ms)', 'Run-time switch. Less lookahead per frame.',
         f'TTFT-stable {nz(s0.get("lat6"), 2)} → {nz(s0.get("lat1"), 2)} s on its own {MEAS}', f'WER {nz(s0.get("fd6"))} → {nz(s0.get("fd1"))} {MEAS}', 'In use'],
        ['Delay penalty in training', 'Rewards early output in the loss (chapter 5). No run-time change.',
         f'at 160 ms: λ 0.005 → {nz(s4.get("lat1"), 2)} s; 0.0075 → {nz(s10.get("lat1"), 2)} s; 0.01 → {nz(s7.get("lat1"), 2)} s (from {nz(s0.get("lat1"), 2)} s) {MEAS}',
         f'WER at 160 ms {nz(s0.get("fd1"))} → {nz(s4.get("fd1"))} / {nz(s10.get("fd1"))} / {nz(s7.get("fd1"))} {MEAS}', 'In use'],
        ['Penalty + teacher data + averaging', 'Train several penalised models with teacher transcripts, average their weights (chapter 9).',
         f'{nz(c5.get("lat1"), 2)} s {MEAS}', f'WER {nz(c5.get("fd1"))} at 160 ms: most of the penalty\'s cost recovered {MEAS}', 'Best fast model'],
        ['Stronger penalty (λ &gt; 0.01)', 'Push the remaining 0.2 s of emission delay towards 0.1 s.', NOT, 'Expected to cost more accuracy; unknown', 'Next to test'],
        ['80 ms chunks (one frame)', 'Smallest chunk the architecture allows. The base model supports it; our fine-tunes were trained for 160 / 560 ms only.',
         f'Chunk wait 0.08 → about 0.04 s; twice as many steps, so about 60% of real time on 4 threads {EST}', 'Unknown; needs a run trained with this chunk', 'Not tested'],
        ['Guess the word before it ends', 'Commit to the first word from its beginning.', 'Would attack the 0.40 s "speaking" part', 'A wrong guess makes the first word change, which TTFT-stable punishes', 'Not pursued'],
    ]
    Bt = [
        ['Threads: 1 / 2 / 8 instead of 4', 'More cores for the matrix products.', cmp('1 thread') + ' · 2 threads: ' + cmp('2 threads') + ' · 8 threads: ' + cmp('8 threads') + f' {MEAS}',
         'none', 'Tensors are too small to parallelise well; 4 is the competition setting'],
        ['INT8 dynamic quantisation', 'Weights of every Linear layer and the LSTM stored as 8-bit integers; activations stay float. No retraining.',
         cmp('INT8 dynamic (Linear + LSTM), 4 threads') + ' · 1 thread: ' + cmp('INT8 dynamic, 1 thread') + f' {MEAS}', 'see WER in the cell (114 recordings: ±1.5 noise)', 'File 4× smaller for those layers. Needs a full-Dev run before use'],
        ['Shorter attention memory (left context 70 → 40 / 20 / 10)', 'Smaller cache, fewer keys per attention.',
         '40: ' + cmp('left context 40 frames (3.2 s)') + ' · 20: ' + cmp('left context 20 frames (1.6 s)') + ' · 10: ' + cmp('left context 10 frames (0.8 s)') + f' {MEAS}',
         'Measured without retraining (the model only knows 70). Retrained with a shorter context: unknown', 'Would need fine-tuning with the new context'],
        ['Cache keys / values and the position table', 'Store the projected keys and values instead of the layer inputs; compute the position projection once.',
         f'Removes about 90% of the attention arithmetic; time saving uncertain because overhead dominates: up to roughly 10–15 ms of a {nz(sm(p1), 0)} ms step {EST}', 'None (same mathematics)', 'Engineering work in the model code. Top candidate'],
        ['Fewer encoder layers', 'Every layer costs the same.',
         (f'about {per_layer:.1f} ms per layer at 560 ms (17 → 24 layers: {sm(p6):.0f} → {sm(g24):.0f} ms) {MEAS}' if per_layer else NOT),
         'Removing layers without retraining breaks the model; would need distillation into a shallower student', 'Not tested'],
        ['Export to ONNX Runtime / OpenVINO', 'Run the same network in an inference engine that fuses operations and removes Python overhead.', NOT + ' (commonly 1.5–3× for overhead-dominated models)', 'None expected', 'Not tested; NeMo supports cache-aware export'],
        ['State-space mixer instead of attention', 'Fixed-size state instead of a 70-frame cache (our "Mamba" experiment).',
         f'{nz(sm(mam), 0)} ms vs {nz(sm(p6), 0)} ms per 560 ms step {MEAS}', f'Dev-1000 {nz((st.get("run_mamba_pilot") or {}).get("dev6"))} vs {nz((st.get("run_v5_combo") or {}).get("dev6"))} for attention {MEAS}', 'Too costly in accuracy at our training budget'],
        ['Smaller model (32M "medium")', 'NVIDIA\'s medium streaming model, fine-tuned the same way.', NOT, f'Dev-1000 {nz((st.get("run_medium_all") or {}).get("dev6"))} vs {nz((st.get("run_large_all") or {}).get("dev6"))} for the 114M model with the same recipe {MEAS}', 'Far worse; not pursued'],
        ['Bigger model (0.6B)', 'Same architecture family, 24 layers × 1,024.', f'{nz(sm(nem), 0)} ms per 160 ms chunk: slower than real time {MEAS}', 'Unknown after full training (3,000-step pilot: Dev-1000 14.8)', 'Teacher candidate only'],
        ['Incremental features', 'Compute only the new spectrogram frames instead of the whole buffer.', 'about 1 ms per piece, growing with recording length', 'None', 'Minor'],
    ]
    body = [
        '<p class="lead">Chapter 6 showed where the time goes. This chapter lists every lever we know, sorted by what it attacks, with what it gained or would gain. '
        'It is deliberately complete: it includes ideas that failed and ideas we have not tried, marked as such.</p>',
        key('<b>Start from the right question.</b> "Faster" can mean (1) the user sees the first word sooner, or (2) the CPU works less per second of audio. '
            'They have different levers. For the 0.70 s target only (1) matters, and compute is 0.05 s of it. (2) matters for cost, for weaker devices, and for the headroom that would let a larger, more accurate model run.'),
        '<h2>A · Levers on latency (what the user waits for)</h2>',
        table(['Lever', 'How it works', 'Effect on latency', 'Effect on accuracy', 'Status'], A),
        '<p>The measured frontier today: 13.23 WER at 1.19 s without any penalty, 13.45 at 0.76 s with penalty, teacher data and averaging (both at 160 ms chunks, full Dev). '
        'Each further tenth of a second has so far cost a few tenths of WER.</p>',
        '<h2>B · Levers on compute (what the CPU does)</h2>',
        table(['Lever', 'How it works', 'Effect on step time', 'Effect on accuracy', 'Status / note'], Bt),
        '<h3>Raw measurements</h3>' if probe_rows else '',
        (table(['Variant', 'Threads', 'Left context / chunk', 'Mean step (ms)', 'p90 step (ms)', 'Real-time factor', 'WER, 114 recordings', 'Note'], probe_rows, num=(1, 3, 4, 5, 6))
         + f'<p class="cap">Best fast model ({rl("soup_p8b_100646")}), real streaming loop on the Track 2 latency recordings, desktop CPU while another evaluation used 8 other cores. '
           'WER on 114 recordings is noisy (about ±1.5): it separates "free" from "costly", nothing finer. Script: <code>tools/opt_probe.py</code>.</p>' if probe_rows else
         '<p class="muted">The measurements for this table are running; the page fills in when they finish.</p>'),
        '<h2>C · Levers on accuracy at the same speed</h2>',
        '<p>These do not change the run-time cost at all; they are covered in chapter 9: weight averaging (soups), teacher transcripts, data balance and augmentation. '
        'They matter here because accuracy can be traded for latency: every tenth of WER gained can be spent on a stronger delay penalty.</p>',
        '<h2>How to choose</h2>',
        '<ol><li>If the goal is the <b>0.70 s target</b>: only the emission delay (0.20 s) and the chunk wait (0.08 s) are left to cut. Stronger penalty or 80 ms chunks; both need training runs.</li>'
        '<li>If the goal is <b>lower CPU use or a weaker device</b>: quantisation and an inference engine first (no retraining), then key/value caching, then a shallower student.</li>'
        '<li>If the goal is <b>accuracy</b>: compute headroom lets you spend on a larger model only if steps stay well under the chunk length; at 160 ms that rules out the 0.6B model without the items in (2).</li></ol>',
        say('For the latency target the levers are in training, not in the code: smaller chunks and a penalty on late output took the first word from 1.35 to 0.76 seconds. '
            'Compute is only 0.05 seconds of that. To use less CPU there are separate levers: 8-bit weights, an inference engine, caching the attention keys, fewer layers. They matter for cost and for fitting a bigger model, not for the 0.7-second target.'),
        qa([('Which single change reduced latency most?', 'The delay penalty in training: emission delay from about 0.7 s to 0.2 s at 160 ms chunks.'),
            ('Why do 8 threads not make a step twice as fast as 4?', 'Each step works on a few frames. The matrices are small, so thread hand-off and fixed overhead dominate.'),
            ('Why can we not just drop the top encoder layers?', 'The rest of the network was trained on their output. A shallower model has to be trained (distilled) to work.'),
            ('What is the most promising pure-engineering speed-up?', 'Caching the projected keys and values and the position table in attention: it removes most of the attention arithmetic with identical results. Not yet measured.')]),
    ]
    L.page('learn_optimize.html', ''.join(body), wide=True)


# ------------------------------------------------------------------ chapter 8
def ch_training(runs, st, facts, prof):
    lin = M.lineage(runs)
    by = {r['name']: r for r in runs}
    ex = by.get('run_a22_soup_verbatim_cohere_heavy_delay')
    s = ((ex or {}).get('final') or {}).get('summary') or {}
    hrs = s.get('train_seconds', 0) / 3600
    loop = L.dg(1000, 250, ''.join([
        L.box(10, 90, 140, 64, 'Draw a batch', '≈ 60 s of audio', 'similar lengths'),
        L.arr(150, 122, 180, 122),
        L.box(180, 90, 130, 64, 'Augment', 'speed, volume,', 'hidden stripes'),
        L.arr(310, 122, 340, 122),
        L.box(340, 90, 150, 64, 'Forward', 'pick chunk size', '160 or 560 ms'),
        L.arr(490, 122, 520, 122),
        L.box(520, 90, 150, 64, 'Loss', '0.7 transducer', '+ 0.3 CTC'),
        L.arr(670, 122, 700, 122),
        L.box(700, 90, 130, 64, 'Backward', 'add gradients'),
        L.arr(830, 122, 860, 122),
        L.box(860, 90, 130, 64, 'Every 6th batch', 'update weights', 'update the average'),
        '<path d="M925,90 L925,40 L80,40 L80,88" class="a" stroke-dasharray="5 4" marker-end="url(#m1)"/>',
        L.note(500, 30, '16,000 updates = 96,000 batches ≈ 1,600 hours of audio, about 6 hours on one GTX 1080 Ti', 'middle'),
        L.note(500, 200, 'every 2,500 updates: score Dev-1000 · every 3 hours: save a resume point · at the end: keep raw or averaged weights, whichever is better', 'middle'),
    ]))
    body = [
        '<p class="lead">All our models are made by <b>fine-tuning</b>: take a network that already recognises English and continue training it, gently, on dysarthric speech. '
        'This chapter first explains the ideas, then walks through every setting of one real run.</p>',
        '<h2>Why fine-tune instead of training from scratch</h2>',
        '<p>The NVIDIA base model was trained on thousands of hours of typical English. It already knows sounds, words and how to stream. We have a few hundred hours from a few hundred speakers. '
        'Training 114 million parameters on that alone would memorise the speakers. Fine-tuning keeps the general knowledge and changes only what dysarthric speech requires. '
        'The price: a low learning rate and care that the model does not forget typical speech (we keep 100 hours of LibriSpeech in the pool).</p>',
        '<h2>One training run as a loop</h2>',
        fig(loop, 'The loop that every run repeats.'),
        '<h2>The ideas behind the settings</h2>',
        '<h3>Batches by duration</h3>',
        '<p>Recordings last from 1 to 54 seconds. A batch is filled until it holds about 60 seconds of audio, using recordings of similar length so that little padding is processed. '
        'A batch is therefore 30 short recordings or one long one. This keeps GPU memory use steady on an 11 GB card.</p>',
        '<h3>Gradient accumulation</h3>',
        '<p>Sixty seconds per update would be a very noisy estimate of "which way to move the weights". The gradients of 6 batches are summed before each update, as if the batch held 6 minutes of audio.</p>',
        '<h3>Learning-rate schedule</h3>',
        '<p>The step size rises linearly for 500 updates (warm-up, so the first noisy gradients cannot damage the pretrained weights), peaks at 0.00005, then falls along a cosine curve to 5% of the peak. '
        'The optimiser is AdamW, which adapts the step per weight and adds a small pull towards zero (weight decay 0.001).</p>',
        '<h3>Group sampling ("shares")</h3>',
        '<p>Parkinson\'s is the largest group and the easiest; cerebral palsy and Down syndrome are smaller and much harder. If recordings were drawn at random, the model would spend most of its updates on what it already does well. '
        'We set the share of audio per group directly (for example CP 24%, DS 20%, ALS 15%, stroke 11%, PD 20%, typical speech 10%). The sampler then draws from each group at the rate that gives these shares.</p>'
        + caution('Over-sampling repeats the same speakers. We tested stronger shares (CP 32%, DS 26%): the halved version above was as good or better. More repetitions of 160 CP speakers do not make new CP speakers.'),
        '<h3>Augmentation</h3>',
        '<ul><li><b>Speed and volume</b> on the wave. Speed 0.8–1.2 changes rate and pitch together, which sounds like another speaker; volume 0.5 or 1.6 imitates soft and loud voices. '
        'Applied when a recording is drawn, with 30% of draws left unchanged.</li>'
        '<li><b>SpecAugment</b> on the spectrogram: two random time stripes (each up to 5% of the recording) are set to zero, so the model cannot depend on any single moment. '
        'The base model used more masking; for dysarthric speech less was better.</li></ul>',
        '<h3>Two chunk sizes at once</h3>',
        '<p>Each forward pass uses 160 ms or 560 ms chunks, chosen at random. One set of weights then serves both settings (chapter 4).</p>',
        '<h3>The loss</h3>',
        '<p>0.7 × transducer loss + 0.3 × CTC loss (chapter 5). With the delay penalty switched on, early tokens get a bonus inside the transducer loss.</p>',
        '<h3>Averaged weights (EMA)</h3>',
        '<p>Besides the live weights, a running average of the last couple of thousand updates is maintained (decay 0.9995). It is usually a little better and more stable than the live weights. '
        'At the end both are scored on Dev-1000 and the better one is saved; the run page says which ("raw" or "ema").</p>',
        '<h3>Teacher transcripts</h3>',
        '<p>Some runs add a second copy of the training audio whose transcripts were written by the 2-billion-parameter Cohere model instead of a human (chapter 9). To the training loop these are just more rows of data.</p>',
        '<h2>Infrastructure, briefly</h2>',
        '<ul><li><b>Hardware:</b> one GTX 1080 Ti (11 GB) per run on the university cluster; up to 4 runs at once. 32-bit floats (this GPU has no fast half-precision mode).</li>'
        '<li><b>Jobs chain themselves:</b> a run that hits the time limit saves a resume point and submits its own continuation.</li>'
        '<li><b>Failures are contained:</b> a batch that does not fit in memory is skipped, not fatal; a resume point is saved every 3 hours; a node failure costs at most that.</li>'
        '<li><b>A queue</b> starts the next run when a GPU frees up, so GPUs do not sit idle.</li>'
        '<li><b>Evaluation:</b> Dev-1000 on the GPU during training; full Dev and the latency test on the desktop CPU afterwards.</li></ul>',
        '<h2>A real run, setting by setting</h2>',
        (f'<p>Example: {rl(ex["name"])}, the best single fast model (full Dev {nz(st[ex["name"]]["fd6"])} / {nz(st[ex["name"]]["fd1"])} at 560 / 160 ms, first word {nz(st[ex["name"]]["lat1"], 2)} s). '
         f'It took {hrs:.1f} hours on one GPU. The same explanation is on every model\'s own page.</p>' + M.explain_strategy(ex, lin, by) if ex else ''),
        say('We fine-tune a pretrained 114-million-parameter model for 16,000 updates, about six hours on one GPU. Each update uses about six minutes of audio, drawn so that the hard disorders appear more often, '
            'with random speed and volume changes. The loss is 70% transducer and 30% CTC, the learning rate is small, and we keep a running average of the weights. '
            'One run changes one thing relative to its parent, so every result can be attributed.'),
        qa([('Why is the learning rate so small?', 'The pretrained weights already work. A large step would destroy general knowledge that our small dataset cannot restore.'),
            ('What does "accumulate 6" do?', 'Gradients of 6 batches are summed before one update: an effective batch of about 6 minutes of audio on an 11 GB GPU.'),
            ('Why is over-sampling CP and DS not a free win?', 'It repeats the same few speakers. The model fits them better without getting better on new speakers.'),
            ('What is the EMA and when is it used?', 'A running average of recent weights. It is saved instead of the live weights when it scores better on Dev-1000.')]),
    ]
    L.page('learn_training.html', ''.join(body))


# ------------------------------------------------------------------ chapter 9
def ch_methods(runs, st, facts, prof):
    def method(anchor, title, idea, how, names, verdict, lesson):
        return (f'<h2 id="{anchor}">{title}</h2><p><b>Idea.</b> {idea}</p><p><b>How.</b> {how}</p>' + res_table(st, names)
                + f'<p><b>Result.</b> {verdict}</p>' + key(f'<b>Lesson.</b> {lesson}'))
    soup = L.dg(1000, 200, ''.join([
        L.box(20, 20, 150, 44, 'fine-tune A', 'WER 13.31'), L.box(20, 78, 150, 44, 'fine-tune B', 'WER 13.38'), L.box(20, 136, 150, 44, 'fine-tune C', 'WER 13.67'),
        L.arr(170, 42, 330, 92), L.arr(170, 100, 330, 100), L.arr(170, 158, 330, 108),
        L.box(330, 70, 190, 60, 'Average every weight', '(A + B + C) / 3'),
        L.arr(520, 100, 600, 100),
        L.box(600, 70, 170, 60, 'One model', 'WER 12.92', cls='h'),
        L.note(800, 80, 'same size, same speed:'), L.note(800, 98, 'it is one network,'), L.note(800, 116, 'not an ensemble'),
    ]), small=False)
    body = [
        '<p class="lead">Every technique we tried, in the same four-part form: the idea, how we implemented it, the measured result, and what to take away. '
        'Failed ideas are kept: knowing what does not work, and why, is half of what there is to teach.</p>',
        method('finetune', '1 · Fine-tuning generations', 'Adapt the pretrained model to the data in several rounds, each starting from the previous best.',
               'First: clips up to 20 s plus 100 h of typical speech. v2: longer clips, digit tokens. v3: group shares and averaged weights (EMA). v4: half the SpecAugment, dropout 0.05, longer. v5: stronger over-sampling of CP and DS.',
               [('run_v3b2', 'v3'), ('run_v4bl', 'v4'), ('run_v5_combo', 'v5'), ('run_v7_anneal', 'v7: continue at lower LR'), ('run_v9_fresh_base', 'the v5 recipe from the NVIDIA base, 60k steps, no chain')],
               'Each round helped less; from v5 on, variants are within 0.1. A single long run from the original base reached the same level as the chain, not better.',
               'Fine-tuning saturates quickly. After two or three rounds, more training on the same data moves the weights around without improving new speakers.'),
        method('balance', '2 · Data balance', 'Show the hard groups more often.',
               'Group shares set the percentage of audio per disorder (chapter 8). Tested: strong over-sampling (CP 32 / DS 26), halved (24 / 20), natural (no re-weighting).',
               [('run_v8_groupaug', 'strong shares'), ('run_v8_aug_halfshares', 'halved shares'), ('run_s3_soup_halfshares', 'halved, from the soup'), ('run_s9_soup_natural_aug', 'natural shares, from the soup')],
               'Halved shares were as good as or better than strong ones; natural shares slightly worse.',
               'Over-sampling helps a little and saturates: it repeats speakers, it does not create new ones.'),
        method('augment', '3 · Augmentation and extra data', 'Make repeats differ and add outside dysarthric speech.',
               'Speed and volume changes per group; global speed perturbation; SpecAugment strength; TORGO (a small public dysarthric corpus, 8 speakers).',
               [('run_v6_speed', 'global speed 0.9 / 1.1'), ('run_v6_torgo', '+ TORGO'), ('run_v8_groupaug_all', 'speed + volume on all groups'), ('run_s6_soup_specaug', 'more SpecAugment')],
               'All within noise of the reference; TORGO did not help.',
               'Simple augmentation does not substitute for more speakers. Three more hours from eight speakers is too little to matter next to 500 hours.'),
        method('capacity', '4 · Model capacity', 'Is the model too small?',
               'Depth up-scaling: duplicate 7 layers (17 → 24) and fine-tune. A smaller model (32M). A bigger one from the same family (0.6B). A different mixer (state-space instead of attention).',
               [('run_grow24', '24 layers (153M encoder)'), ('run_medium_all', '32M model'), ('run_z3_nem06_pilot', '0.6B model, 3,000-step pilot'), ('run_mamba_pilot', 'state-space mixer')],
               '24 layers: same WER, about a third more CPU. 32M: far worse. 0.6B: learns fast but cannot run in real time on 4 CPU threads. State-space mixer: 2 points worse at our budget.',
               'At this data size the 114M model is not capacity-limited; it is limited by how many different speakers it has seen.'),
        method('phone', '5 · Phoneme auxiliary loss', 'Force a middle layer to represent speech sounds explicitly.',
               'An extra CTC loss on 39 phonemes at encoder layer 8, weight 0.2, training only; the head is removed afterwards.',
               [('run_v7_phonectc', 'with phoneme CTC'), ('run_v7_anneal', 'control, same schedule')],
               'No difference from the control.', 'The pretrained encoder already encodes phonemes; an explicit loss adds nothing.'),
        f'<h2 id="soup">6 · Model soups (weight averaging)</h2><p><b>Idea.</b> Several fine-tunes of the same starting model end up close together in weight space, each slightly off in a different direction. '
        'Their plain average is often better than any of them.</p>' + fig(soup, 'A model soup: one network whose weights are the average of several.')
        + '<p><b>How.</b> Two recipes:</p><ul><li><b>Greedy soup:</b> sort the candidates by WER on half of Dev-1000 (split by speaker). Start with the best. Add the next one to the average only if the average does not get worse; otherwise skip it. '
        'Report on the other half.</li><li><b>Uniform soup:</b> average all candidates.</li></ul>'
        + res_table(st, [('soup_p8b_96722', 'first soup: greedy, 6 of 14 fine-tunes'), ('soup_p8b_98276', 'second generation, same family'), ('soup_p8b_99147', 'third: adds teacher and fluent-target runs'),
                         ('soup_p8b_99589', 'only the teacher runs'), ('soup_p8b_99963', 'delay-penalised runs, greedy (3 kept)'), ('soup_p8b_100646', 'delay-penalised runs, uniform (10)'),
                         ('soup_p8b_101222', 'uniform, 13 (adds 3 repeats)')])
        + '<p><b>Result.</b> The first soup gave the largest single gain of the project (13.29 → 12.92). Re-souping the same kind of runs saturated; adding runs trained <i>differently</i> (teacher transcripts) gave another step (12.69). '
        'For the delay-penalised family, the uniform average of 10 beat the greedy pick of 3.</p>'
        + key('<b>Lessons.</b> (1) Averaging needs a shared starting point and diversity among the members. (2) Greedy selection on 500 recordings is noisy and stops early; with many similar candidates, average them all. '
              '(3) Fine-tuning a soup gives part of the gain back, so soups are the last step, not the first.'),
        method('delay', '7 · Delay penalty', 'The transducer writes late because nothing rewards early output (chapter 5). Add that reward.',
               'A bonus λ·((T−1)/2 − t) on every non-blank token at frame t, inside the loss. Tested λ = 0.005, 0.0075, 0.01.',
               [('soup_p8b_96722', 'λ 0 (reference)'), ('run_s4_soup_delay005', 'λ 0.005'), ('run_s10_soup_delay0075', 'λ 0.0075'), ('run_s7_soup_delay010', 'λ 0.01'), ('run_v9_delay010', 'λ 0.01 from a single model')],
               'First word at 160 ms: 1.19 s → 0.92 / 0.80 / 0.74 s. Cost: 0.35 to 0.85 WER.',
               'Latency in a transducer is mostly a training-objective problem. One line in the loss did more than any run-time optimisation could.'),
        method('fluent', '8 · Fluent training targets', 'Train on the transcript without disfluencies, assuming repeated fragments are noise.',
               'Same recipe as the best single model, but using the second reference (11% of transcripts differ).',
               [('run_s3_soup_halfshares', 'verbatim targets (reference)'), ('run_a6_soup_fluent', 'fluent targets')],
               'Worse by about 0.8 on Dev-1000.',
               'The "fluent" reference removes words that were actually spoken ("area call area excuse me call area code" → "call area code"). Training on it teaches the model to drop real speech. Check what a label really contains before changing it.'),
        method('kd', '9 · Learning from a larger teacher', 'A 2-billion-parameter offline model (Cohere Transcribe, fine-tuned on SAPC: 8.33% full Dev) is far more accurate but cannot stream or run on the CPU. Let it label the training audio and train the small model on those labels too.',
               'The teacher transcribed all training recordings. We kept its transcript where it agrees with the human one within 50% (206k rows, 322 h, leaving out disfluent utterances) and added them to the pool as extra rows ("sequence-level distillation").',
               [('run_s3_soup_halfshares', 'no teacher (reference)'), ('run_a12_soup_verbatim_cohere', 'teacher rows, ratio 700 : 300'), ('run_a14_soup_verbatim_cohere_heavy', 'ratio 500 : 500'),
                ('run_s10_soup_delay0075', 'penalty, no teacher'), ('run_a13_soup_verbatim_cohere_delay', 'penalty + teacher'), ('run_a22_soup_verbatim_cohere_heavy_delay', 'penalty + more teacher')],
               'Without the penalty: a small gain (best single run on Dev-1000). With the penalty: clearly better than the penalty alone (13.75 / 13.69 vs 13.99 at 160 ms).',
               'Teacher transcripts are a second, slightly different opinion on the same audio. They help most when the task got harder (early output), and they add the diversity that makes soups work.'),
        method('others', '10 · Things that changed nothing', 'Four ideas tested once each.',
               'Train only at the deployed 160 ms chunk; train 2.5 times longer; start new runs from the newest soup instead of the first; repeat a run with a different data order.',
               [('run_a14_soup_verbatim_cohere_heavy', 'reference: 160 + 560 ms, 16k steps'), ('run_a28_soup_kd_heavy_ctx160', '160 ms only'), ('run_d1_soup_verbatim_cohere_heavy_long', '40k steps'),
                ('run_a20_b1_verbatim_cohere_heavy', 'from the newest soup'), ('run_a34_rep_a14', 'repeat, other data order')],
               'All within ±0.3 on Dev-1000 at 160 ms, which is the size of the run-to-run noise (the repeat differs from its original by 0.2).',
               'Know your noise. Two runs of the same recipe differ by about 0.2 on Dev-1000; a single run cannot establish a smaller effect.'),
        '<h2 id="audit">11 · Auditing the training data</h2><p><b>Idea.</b> Maybe wrong transcripts hold the model back.</p>'
        '<p><b>How.</b> A trained model scored every training recording (WER and CTC loss per token); we looked for recordings and speakers where it fails although it has seen them.</p>'
        '<p><b>Result.</b> No broad label noise. A handful of very severe speakers account for most failures, and their transcripts are correct. Nothing was removed.</p>'
        + key('<b>Lesson.</b> Before blaming the labels, measure. Here the hard recordings are hard because the speech is hard.'),
        say('Three things worked: averaging the weights of related models, a training penalty on late output, and extra transcripts from a much larger teacher model. '
            'Many reasonable ideas did nothing: more layers, a phoneme loss, extra augmentation, longer training. The common reason is that the model is limited by the number of different speakers it has heard, not by its size or by training time.'),
        qa([('Why does averaging weights work at all?', 'Fine-tunes from the same start stay in one "valley" of the loss. Their average lies nearer its centre than any single one.'),
            ('Greedy or uniform soup?', 'Greedy when a few candidates are clearly bad. Uniform when many candidates are similar: greedy selection on a small set is noisy.'),
            ('Why did fluent targets hurt?', 'They delete words that are audible in the recording, so the model learns to skip speech.'),
            ('What does the teacher add if its labels mostly agree with the human ones?', 'Small systematic differences (spelling of fragments, what to do with unclear words) act like a second annotator; they regularise the student and diversify soup members.')]),
    ]
    L.page('learn_methods.html', ''.join(body), wide=True)


# ------------------------------------------------------------------ chapter 11
def ch_tts(runs, st, facts, prof):
    rows = []
    for d in sorted((B.RES).glob('p1t_*')):
        s = jload(d / 'summary.json', {})
        curve = B.jlines(d / 'curve.jsonl')
        if not s and not curve:
            continue
        v0 = next((c.get('val_loss') for c in curve if c.get('update') == 0), None)
        last = curve[-1] if curve else {}
        rows.append([E(s.get('etiology') or (s.get('args') or {}).get('etiology') or d.name), nz(s.get('fit_hours'), 1), s.get('updates') or last.get('update', '—'),
                     nz(v0, 3), nz(last.get('val_loss_ema') or last.get('val_loss'), 3), 'finished' if s.get('finished') else 'running'])
    body = [
        '<p class="lead">The main limit on accuracy is the number of different speakers. A text-to-speech (TTS) model that has learned what dysarthric speech of each disorder sounds like can produce new recordings '
        'of new sentences. This chapter explains the TTS model we fine-tune and how its output would be used. This work has just started; results appear here as runs finish.</p>',
        '<h2>F5-TTS in five sentences</h2>',
        '<ol><li>F5-TTS turns text into a mel spectrogram (100 bands, 24 kHz audio); a separate small network (a vocoder, Vocos) turns the spectrogram into sound.</li>'
        '<li>It is trained on a fill-in-the-blank task: part of a recording\'s spectrogram is hidden, and the model must restore it given the text of the whole recording and the visible part.</li>'
        '<li>At run time you give it a short <b>reference recording</b> with its text, plus the new text. It "continues" the reference: the new speech has the reference speaker\'s voice, speed and style.</li>'
        '<li>It generates by <b>flow matching</b>: start from random noise and move it, in about 32 small steps, towards a spectrogram, following a direction that a Transformer (22 layers, 336M parameters) predicts at each step.</li>'
        '<li>It needs no phoneme dictionary and no alignment: the text is given as characters, padded to the length of the audio.</li></ol>',
        '<h2>What we do with it</h2>',
        table(['Step', 'Detail'],
              [['One model per disorder', 'Five fine-tunes of the public F5-TTS base: cerebral palsy, Down syndrome, stroke, ALS, Parkinson\'s. Each learns how speech of that group sounds.'],
               ['Training data', 'The SAPC training recordings of that disorder (54 to 160 hours) plus up to 60 recordings from each development speaker.'],
               ['Settings', 'Up to 40,000 updates or 20 hours on one 11 GB GPU; learning rate 0.00001; a running average of the weights is what gets saved.'],
               ['Check', 'Loss on 1% of training speakers held out of TTS training; six sample recordings per model to listen to.'],
               ['Storage', 'The models can imitate participants\' voices. They stay on the cluster and this desktop and are never uploaded.']]),
        '<h3>Status</h3>',
        (table(['Disorder', 'Training hours', 'Updates', 'Validation loss at start', 'Validation loss now', 'State'], rows, num=(1, 2, 3, 4)) if rows else
         '<p class="muted">No TTS run has reported yet (a short GPU test runs first, then the five trainings).</p>'),
        '<h2>How synthetic speech would help the recogniser</h2>',
        '<ol><li>Pick a reference recording of a real speaker and a new sentence (commands, book sentences, everyday phrases).</li>'
        '<li>Generate the sentence in that voice with the model of that speaker\'s disorder.</li>'
        '<li>Filter: keep a synthetic recording only if a strong recogniser (the 2B teacher) transcribes it back to the intended sentence closely enough. This removes garbled output.</li>'
        '<li>Add the kept recordings to the training pool, like the teacher transcripts in chapter 9.</li></ol>',
        caution('<b>What this can and cannot do.</b> Synthetic speech adds new <i>sentences</i> in existing voices, and mixtures of voice characteristics. It does not add genuinely new speakers. '
                'Whether it reduces WER on unseen speakers is an open question that the experiment has to answer. '
                'Because development speakers are in the TTS training data, any recogniser trained on this synthetic speech will be labelled "Dev seen in training" on the leaderboard; the separate test sets judge generalisation.'),
        say('To get more training speech we fine-tune one text-to-speech model per disorder. Given a short real recording and a new sentence, it speaks the sentence in that voice and style. '
            'We will keep only synthetic recordings that a strong recogniser reads back correctly, and add them to training. It gives new sentences in known voices, so whether it helps on new speakers is what we are testing.'),
    ]
    L.page('learn_tts.html', ''.join(body))


# ------------------------------------------------------------------ teaching kit
def ch_teach(runs, st, facts, prof):
    b1, c5, s0 = st.get('soup_p8b_99147', {}), st.get('soup_p8b_100646', {}), st.get('soup_p8b_96722', {})
    p1 = prof.get('92970_r1', {})
    nums = [['Model size', f'{facts.get("total", 0) / 1e6:.1f}M parameters, {facts.get("total", 0) * 4 / 1e6:.0f} MB', '3'],
            ['Encoder', '17 Conformer layers, width 512, 8 attention heads', '3'],
            ['Frame rates', '10 ms spectrogram frames → 80 ms encoder frames', '2, 3'],
            ['Attention memory', '70 frames = 5.6 s per layer', '4'],
            ['Chunk sizes', '160 ms (2 frames) or 560 ms (7 frames)', '4'],
            ['Vocabulary', f'{facts.get("vocab", 1041):,} sub-word tokens + blank', '5'],
            ['Most accurate model', f'{nz(b1.get("fd6"))} / {nz(b1.get("fd1"))} WER at 560 / 160 ms; first word {nz(b1.get("lat1"), 2)} s', '10'],
            ['Best fast model', f'{nz(c5.get("fd1"))} WER and first word {nz(c5.get("lat1"), 2)} s at 160 ms', '10'],
            ['Latency split (best fast model)', '0.40 speaking + 0.08 chunk wait + 0.20 emission delay + 0.05 compute', '6'],
            ['Compute per step', f'{nz((p1.get("step_ms") or {}).get("mean"), 0)} ms mean, {nz((p1.get("step_ms") or {}).get("p90"), 0)} ms p90 at 160 ms chunks, 4 threads', '6'],
            ['Emission delay without / with penalty', f'{nz(s0.get("emit1"), 1)} s → {nz(c5.get("emit1"), 1)} s', '5, 6'],
            ['One training run', '16,000 updates, about 6 hours on one GTX 1080 Ti', '8'],
            ['Targets', 'WER &lt; 10 on full Dev; median first stable word &lt; 0.70 s', '1']]
    body = [
        '<p class="lead">Material for presenting this project: a lecture outline, the numbers worth memorising, slide-sized summaries, the misconceptions you will meet, and questions with answers.</p>',
        '<h2>Numbers to know by heart</h2>',
        table(['What', 'Value', 'Chapter'], nums),
        '<h2>A 45-minute lecture</h2>',
        table(['Minutes', 'Topic', 'One sentence to land', 'Figure to show'],
              [['0–5', 'The task', 'Live recognition of dysarthric speech on 4 CPU cores; two targets that pull against each other.', 'Pipeline (Start here); WER per disorder (ch. 1)'],
               ['5–10', 'Features and encoder', 'The model sees 80 numbers per 10 ms, shrinks them to one vector per 80 ms, and refines it in 17 layers.', 'Subsampling and Conformer layer (ch. 3)'],
               ['10–18', 'Streaming', 'Each layer may look at its chunk and 5.6 s of past; caches make every step cost the same.', 'Attention mask and cache diagram (ch. 4)'],
               ['18–25', 'Transducer', 'Frame by frame: write a token or wait. The loss accepts any timing, so the model learns to wait.', 'Lattice with early and late path (ch. 5)'],
               ['25–32', 'Where the time goes', 'Latency is waiting, not computing: 0.40 speaking, 0.08 chunk, 0.20 model, 0.05 CPU.', 'Stacked latency bars (ch. 6)'],
               ['32–38', 'What worked', 'A penalty on late output; averaging model weights; transcripts from a big teacher.', 'Soup diagram, delay table (ch. 9, 5)'],
               ['38–42', 'What did not', 'Bigger model, more layers, phoneme loss, longer training: the limit is the number of speakers.', 'Methods table (ch. 9)'],
               ['42–45', 'Where we stand', 'Latency nearly met; accuracy 3 points short; next: synthetic speech, key caching, stronger penalty.', 'Family tree (ch. 10)']]),
        '<h2>Slide-sized summaries</h2>',
        '<div class="cardgrid">' + ''.join(f'<div class="card"><h3>{t}</h3><p>{x}</p></div>' for t, x in [
            ('Why streaming is hard', 'The model must answer before it has heard the rest, and must do a fixed amount of work per piece of audio. Accuracy wants more future; latency wants none.'),
            ('Cache-aware streaming', 'Train with the same restricted view the model has at run time; keep each layer\'s recent past in a cache. Result: streaming output equals offline output.'),
            ('Chunk = lookahead', 'A frame sees the rest of its chunk. 160 ms chunks: up to 80 ms of future. 560 ms: up to 480 ms. Bigger chunk: about 0.5 WER better, 0.17 s slower.'),
            ('Transducer in one line', 'For every frame: write the best token, or "blank" to move on. Trained by summing over all timings, so it has no reason to hurry.'),
            ('Emission delay', 'The time a streaming transducer chooses to wait after a word. 0.6–0.7 s by default. A training bonus for early tokens cuts it to 0.2 s.'),
            ('Latency anatomy', 'First stable word at 0.76 s = 0.40 speaking + 0.08 chunk wait + 0.20 emission delay + 0.05 compute + rounding.'),
            ('Compute anatomy', 'One step: 48 ms on 4 threads. Attention 39%, convolution 17%, feed-forward 25%, decoding 10%. Nearly independent of chunk size.'),
            ('Model soup', 'Average the weights of fine-tunes that share a start. One model, no extra cost, better than each member. Needs diversity among members.'),
            ('Teacher transcripts', 'A 2B offline model labels the training audio; the 114M streaming model trains on those labels too. Helps most together with the delay penalty.'),
            ('The real bottleneck', 'A few hundred training speakers. WER on trained-on recordings 8.6, on new speakers 11.4 (same scale). Size and training time are not the limit.')]) + '</div>',
        '<h2>Misconceptions you will meet</h2>',
        table(['Claim', 'What is actually true'],
              [['"Smaller chunks give lower latency."', 'Only by the chunk wait. Without an objective that rewards early output the model just waits more chunks.'],
               ['"The model is slow because the CPU is slow."', 'Compute is 0.05 s of 0.76 s. The rest is speaking time and waiting.'],
               ['"A faster decoder would help."', 'The whole transducer (prediction network, joint, loop) is about 10% of a step; the encoder is 90%.'],
               ['"Fewer multiply-adds means faster."', 'Not for tiny streaming tensors: attention has 70% of the arithmetic and 40% of the time.'],
               ['"A soup is an ensemble."', 'An ensemble runs several models. A soup is one model with averaged weights: same cost as one.'],
               ['"Dev-1000 10.7 means we are close to 10."', 'Dev-1000 reads about 2 points lower than full Dev. The same model is 12.69 on full Dev.'],
               ['"More training will get us there."', 'Fine-tuning saturated: 2.5 times more updates changed nothing.'],
               ['"A bigger model is the answer."', 'More layers did not help, and a 5 times larger model cannot run in real time on 4 threads at 160 ms.'],
               ['"TTFT-stable can be driven to zero."', 'The clock starts when the word starts; saying it takes 0.40 s.']]),
        '<h2>Exam-style questions</h2>',
        qa([('Draw the attention mask for chunk size 2 and left context 3 over 6 frames.', 'Frames 1–2 see 1–2. Frames 3–4 see 1–4 (their chunk plus up to 3 before it: 1, 2 are within 3 of the chunk start). Frames 5–6 see 2–6. No frame sees beyond its chunk.'),
            ('A streaming transducer has 0.6 s emission delay. Name two ways to reduce it and their side effects.', 'Delay penalty or FastEmit in training (small WER cost). Smaller chunks do not reduce it; they reduce the chunk wait.'),
            ('Why does the encoder step time hardly change between 160 and 560 ms chunks?', 'Fixed per-operation overhead across 17 layers and attention over a 70-frame cache dominate; 2 vs 7 new frames changes little.'),
            ('Give two conditions for a model soup to work.', 'Members share an initialisation (same loss basin) and differ enough in what they learned (diversity).'),
            ('Why is WER on Dev higher than on the training speakers?', 'Dev speakers are new people. With few hundred training speakers the model partly memorises voices.'),
            ('What does the CTC head do at inference?', 'Nothing. It is an auxiliary training loss; text comes from the transducer.')]),
        '<h2>Glossary</h2>',
        table(['Term', 'Meaning'],
              [['Blank', 'The transducer output that means "write nothing for this frame".'],
               ['Cache', 'What a layer keeps from the past so it need not recompute it: 70 input frames for attention, 8 for the convolution.'],
               ['Chunk', 'The new audio processed in one step: 160 or 560 ms.'],
               ['Conformer', 'A layer that combines self-attention and convolution.'],
               ['CTC', 'A simple per-frame alignment loss, used here as a training aid.'],
               ['Dev / full Dev / Dev-1000', 'The development set: 47,929 recordings of unseen speakers; and a 1,000-recording sample of it.'],
               ['Distillation', 'Training a small model on the outputs of a large one.'],
               ['EMA', 'Running average of the weights during training.'],
               ['Emission delay', 'Time between a word being spoken and the transducer writing it.'],
               ['Fine-tuning', 'Continuing the training of a pretrained model on new data with a small learning rate.'],
               ['Greedy decoding', 'Always taking the highest-scoring output; no search.'],
               ['Lookahead', 'Future audio a frame may use: the rest of its chunk.'],
               ['Mel spectrogram', 'Energy in 80 pitch bands for each 10 ms.'],
               ['Real-time factor', 'Compute time divided by audio duration. Below 1 means faster than real time.'],
               ['Soup', 'A model whose weights are the average of several fine-tuned models.'],
               ['Transducer (RNN-T)', 'Encoder + prediction network + joint; decides per frame whether to write a token.'],
               ['TTFT / TTFT-stable / TTLT', 'Latency metrics: first text; first word final; end of audio to final text.'],
               ['WER / CER', 'Word / character error rate.']]),
    ]
    L.page('learn_teach.html', ''.join(body), wide=True)


def build(runs, st, facts, prof):
    for fn in (ch_time, ch_optimize, ch_training, ch_methods, ch_tts, ch_teach):
        fn(runs, st, facts, prof)
