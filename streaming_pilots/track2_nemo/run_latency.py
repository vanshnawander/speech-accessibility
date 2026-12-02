"""Official SAPC2 Track 2 two-pass measurement of the NeMo streaming wrapper on CPU.

For each configuration (head x attention context x torch threads) this runs, pinned with taskset:

  1. the unmodified official SAPC-template/track2_starting_kit/local_decode.py
       pass 1  batch: 100 ms chunks, no delay            -> <cfg>/Dev_streaming.predict.csv
       pass 2  streaming: 100 ms chunks at real-time pace -> <cfg>/Dev_streaming.partial_results.json
     (the model is constructed once, before any audio is sent, so loading is outside the timing)
  2. the official SAPC-template/utils/compute_latency.py   -> <cfg>/latency.json
  3. the official track2_reject_check.py (pass consistency, early stable first word)
                                                           -> <cfg>/reject_check.json
  4. WER/CER of the pass-1 transcripts (pilots.scoring, two normalized references) and the
     per-encoder-step CPU compute statistics the wrapper recorded -> <cfg>/summary.json

and then rebuilds results/latency_large_all/summary.json and summary.md from every finished config.

Run from streaming_pilots/:
    conda run --no-capture-output -n fi-bench python track2_nemo/run_latency.py \
        --heads rnnt,ctc --contexts "70,1;70,6" --threads 1 --cpus 0-3
Greedy decoding only; no GPU (CUDA_VISIBLE_DEVICES is emptied).
"""
import argparse
import csv
import datetime
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from common import (COMPUTE_LATENCY, DATA_ROOT, LOCAL_DECODE, LOCAL_STREAMING_CSV, PILOTS_ROOT, REJECT_CHECK,
                    RESULTS, TEMPLATE, percentile, write_local_streaming_csv)

IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))


def stamp():
    now = datetime.datetime.now(datetime.timezone.utc)
    return {'utc': now.strftime('%Y-%m-%d %H:%M:%S UTC'), 'ist': now.astimezone(IST).strftime('%Y-%m-%d %H:%M:%S IST')}


def dist(values):
    return {'n': len(values), 'mean': sum(values) / len(values) if values else None,
            'p50': percentile(values, 50), 'p90': percentile(values, 90), 'p95': percentile(values, 95),
            'p99': percentile(values, 99), 'max': max(values) if values else None}


def compute_stats(utts, chunk_ms):
    """CPU compute statistics for one pass. A 'step' is one encoder chunk + greedy decode."""
    steps = [ms for u in utts for ms in u['step_ms']]
    regular = [ms for u in utts for ms, fr in zip(u['step_ms'], u['step_audio_frames']) if fr * 10 == chunk_ms]
    audio_s = sum(u['samples'] for u in utts) / 16000
    compute_s = sum(sum(u['accept_ms']) + u['finish_ms'] for u in utts) / 1000
    return {'encoder_steps': len(steps), 'step_ms': dist(steps), 'regular_step_ms': dist(regular),
            'steps_slower_than_chunk': sum(ms > chunk_ms for ms in regular),
            'finish_ms': dist([u['finish_ms'] for u in utts]),
            'audio_seconds': audio_s, 'compute_seconds': compute_s, 'rtf': compute_s / audio_s,
            'max_backlog_ms': dist([u['max_backlog_ms'] for u in utts])}


def run_config(head, context, threads, cpus, tag, n_rows, limit=0):
    name = f'{head}_L{context[0]}_R{context[1]}_t{threads}' + (f'_{tag}' if tag else '')
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    predict, partial, stats = out / 'Dev_streaming.predict.csv', out / 'Dev_streaming.partial_results.json', out / 'compute_stats.json'
    env = dict(os.environ)
    env.update({'CUDA_VISIBLE_DEVICES': '', 'TRACK2_NEMO_CONTEXT': f'{context[0]},{context[1]}',
                'TRACK2_NEMO_HEAD': head, 'TRACK2_NEMO_THREADS': str(threads), 'TRACK2_NEMO_STATS': str(stats),
                'TRACK2_NEMO_FLUSH_TAIL': '0',
                'OMP_NUM_THREADS': str(threads), 'MKL_NUM_THREADS': str(threads), 'PYTHONUNBUFFERED': '1'})
    decode_cmd = ['taskset', '-c', cpus, sys.executable, str(LOCAL_DECODE), '--submission-dir', str(HERE),
                  '--manifest-csv', str(LOCAL_STREAMING_CSV), '--streaming-manifest-csv', str(LOCAL_STREAMING_CSV),
                  '--data-root', str(DATA_ROOT), '--out-csv', str(predict), '--out-partial-json', str(partial)]
    started, load_before, t0 = stamp(), os.getloadavg(), time.time()
    print(json.dumps({'config': name, 'started': started, 'loadavg': load_before}), flush=True)
    with (out / 'local_decode.log').open('w') as log:
        subprocess.run(decode_cmd, env=env, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=str(PILOTS_ROOT))
    wall, load_after = time.time() - t0, os.getloadavg()

    lat_cmd = [sys.executable, str(COMPUTE_LATENCY), '--partial-json', str(partial),
               '--manifest-csv', str(LOCAL_STREAMING_CSV), '--out-json', str(out / 'latency.json')]
    subprocess.run(lat_cmd, check=True, stdout=subprocess.DEVNULL)
    rej_env = dict(os.environ, PYTHONPATH=str(TEMPLATE / 'utils'))
    rej_cmd = [sys.executable, str(REJECT_CHECK), '--partial-json', str(partial), '--manifest-csv',
               str(LOCAL_STREAMING_CSV), '--predict-csv', str(predict), '--out-json', str(out / 'reject_check.json')]
    subprocess.run(rej_cmd, check=True, env=rej_env, stdout=subprocess.DEVNULL)
    latency = json.loads((out / 'latency.json').read_text())
    reject = json.loads((out / 'reject_check.json').read_text())

    from pilots.scoring import score
    rows = write_local_streaming_csv(limit)
    with predict.open(newline='', encoding='utf-8') as f:
        hyp = {r['id']: r['raw_hypos'] for r in csv.DictReader(f)}
    metrics, _ = score(rows, [hyp[r['id']] for r in rows])
    partials = json.loads(partial.read_text())
    exact_same = sum(hyp[r['id']] == partials[r['id']]['events'][-1]['text'] for r in rows)
    empty = sum(not hyp[r['id']].strip() for r in rows)

    raw = json.loads(stats.read_text())
    utts = raw['utterances']
    if len(utts) != 2 * n_rows:
        raise RuntimeError(f'Expected {2 * n_rows} recorded utterances (two passes), got {len(utts)}')
    chunk_ms = (context[1] + 1) * 80
    batch, paced = compute_stats(utts[:n_rows], chunk_ms), compute_stats(utts[n_rows:], chunk_ms)
    stable, ttlt = latency['ttft_stable_sec']['median'], latency['ttlt_sec']['median']
    keeps_up = paced['regular_step_ms']['p95'] < chunk_ms and paced['steps_slower_than_chunk'] == 0
    summary = {
        'config': name, 'head': head, 'att_context_size': context, 'lookahead_ms': context[1] * 80,
        'encoder_chunk_ms': chunk_ms, 'decoding': 'greedy', 'torch_threads': threads, 'taskset_cpus': cpus,
        'model_runtime': raw['config'], 'flush_short_tail': raw['flush_short_tail'],
        'started': started, 'finished': stamp(), 'wall_seconds_both_passes': wall,
        'loadavg_before': load_before, 'loadavg_after': load_after,
        'recordings': n_rows, 'wer': metrics['wer'], 'cer': metrics['cer'], 'empty_outputs': empty,
        'latency': latency, 'pareto_latency_ms': (stable + ttlt) * 500,
        'ttlt_count_nonnegative': latency['ttlt_sec']['count'],
        'reject_check': reject, 'batch_vs_paced_final_exact_string_match': exact_same,
        'compute_batch_pass': batch, 'compute_paced_pass': paced,
        'keeps_up_with_real_time': bool(keeps_up),
        'commands': {'local_decode': ' '.join(decode_cmd), 'compute_latency': ' '.join(lat_cmd),
                     'reject_check': 'PYTHONPATH=' + str(TEMPLATE / 'utils') + ' ' + ' '.join(rej_cmd),
                     'env': {k: v for k, v in env.items() if k.startswith('TRACK2_NEMO') or k in
                             ('CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}},
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({'config': name, 'wer': round(metrics['wer'], 2), 'cer': round(metrics['cer'], 2),
                      'ttft_p50': latency['ttft_sec']['median'], 'ttft_stable_p50': stable, 'ttlt_p50': ttlt,
                      'pareto_ms': round(summary['pareto_latency_ms'], 1),
                      'paced_step_ms_mean': round(paced['step_ms']['mean'], 1),
                      'paced_step_ms_p95': round(paced['step_ms']['p95'], 1), 'rtf_paced': round(paced['rtf'], 3),
                      'mismatch': reject['pass_consistency']['n_utts_mismatch'],
                      'early': reject['early_emission']['n_utts_early'], 'wall_s': round(wall)}), flush=True)
    return summary


def ms(x):
    return '-' if x is None else f'{x * 1000:.0f}'


def combine():
    """Rebuild the combined summary from every finished configuration directory."""
    runs = [json.loads(p.read_text()) for p in sorted(RESULTS.glob('*/summary.json'))]
    cpu = ''
    try:
        cpu = [l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0]
    except Exception:  # noqa: BLE001
        pass
    combined = {'generated': stamp(), 'host_cpu': cpu, 'platform': platform.platform(),
                'manifest': str(LOCAL_STREAMING_CSV), 'harness': str(LOCAL_DECODE),
                'latency_script': str(COMPUTE_LATENCY), 'reject_check_script': str(REJECT_CHECK),
                'pareto_definition': '(median TTFT-stable + median TTLT) / 2', 'runs': runs}
    parity = RESULTS / 'parity.json'
    if parity.exists():
        par = json.loads(parity.read_text())
        par.pop('feature_parity_per_recording', None)
        combined['parity'] = par
    (RESULTS / 'summary.json').write_text(json.dumps(combined, indent=1))
    lines = ['# CPU streaming latency: large_all (NeMo FastConformer hybrid, cache-aware streaming)', '',
             f"Generated {combined['generated']['utc']} / {combined['generated']['ist']}. Host CPU: {cpu}.",
             'Official SAPC2 Track 2 `local_decode.py` (batch pass + 100 ms real-time paced pass) and '
             '`compute_latency.py` on the 123-recording Dev streaming subset. Greedy decoding, PyTorch CPU, no GPU.',
             'Latencies in ms. Pareto = (median TTFT-stable + median TTLT) / 2. '
             'Step = one encoder chunk + greedy decode, measured in the paced pass.', '',
             '| config | cpus | thr | WER % | CER % | TTFT p50/p90/p95 | TTFT-stable p50/p90/p95 | TTLT p50/p90/p95 | Pareto | '
             'step ms mean/p95/max | chunk ms | RTF paced (batch) | keeps up | pass mismatch | early stable |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in runs:
        lat, pc, bc = r['latency'], r['compute_paced_pass'], r['compute_batch_pass']
        tri = lambda d: f"{ms(d['median'])} / {ms(d['p90'])} / {ms(d['p95'])}"  # noqa: E731
        lines.append(
            f"| {r['config']} | {r['taskset_cpus']} | {r['torch_threads']} | {r['wer']:.2f} | {r['cer']:.2f} | "
            f"{tri(lat['ttft_sec'])} | {tri(lat['ttft_stable_sec'])} | {tri(lat['ttlt_sec'])} | "
            f"{r['pareto_latency_ms']:.0f} | {pc['step_ms']['mean']:.1f} / {pc['step_ms']['p95']:.1f} / "
            f"{pc['step_ms']['max']:.1f} | {r['encoder_chunk_ms']} | {pc['rtf']:.3f} ({bc['rtf']:.3f}) | "
            f"{'yes' if r['keeps_up_with_real_time'] else 'NO'} | "
            f"{r['reject_check']['pass_consistency']['n_utts_mismatch']}/{r['reject_check']['pass_consistency']['n_utts_compared']} | "
            f"{r['reject_check']['early_emission']['n_utts_early']}/{r['reject_check']['early_emission']['n_utts_checked']} |")
    lines += ['', 'Per-config details (commands, environment, load average, full distributions): `<config>/summary.json`.']
    (RESULTS / 'summary.md').write_text('\n'.join(lines) + '\n')
    return combined


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--heads', default='rnnt,ctc')
    p.add_argument('--contexts', default='70,1;70,6')
    p.add_argument('--threads', default='1', help='comma-separated torch thread counts')
    p.add_argument('--cpus', default='0-3', help='taskset CPU list')
    p.add_argument('--tag', default='', help='suffix for the result directory (e.g. a different CPU set)')
    p.add_argument('--limit', type=int, default=0, help='smoke test only: first N recordings; requires TRACK2_NEMO_RESULTS')
    p.add_argument('--combine-only', action='store_true')
    args = p.parse_args()
    if args.limit and not os.environ.get('TRACK2_NEMO_RESULTS'):
        raise SystemExit('--limit is for smoke tests; set TRACK2_NEMO_RESULTS so it cannot overwrite real results')
    if not args.combine_only:
        rows = write_local_streaming_csv(args.limit)
        for threads in [int(t) for t in args.threads.split(',')]:
            for head in args.heads.split(','):
                for ctx in args.contexts.split(';'):
                    run_config(head, [int(x) for x in ctx.split(',')], threads, args.cpus, args.tag, len(rows), args.limit)
                    combine()
    combine()
    print((RESULTS / 'summary.md').read_text())


if __name__ == '__main__':
    main()
