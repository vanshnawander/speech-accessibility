"""Compare fp32 and dynamic-INT8 CPU inference of the streaming wrapper on the 123 Dev streaming recordings.

Unpaced (as fast as possible), one torch thread; reports WER/CER and compute seconds per audio second.
    taskset -c 2 python track2_nemo/bench_int8.py --context 70,6 --heads rnnt,ctc --out results/int8_bench
Each variant runs in a fresh process (quantization is applied at load).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))


def worker(limit):
    import numpy as np
    from common import read_wave, streaming_rows, DATA_ROOT
    from model import Model
    from pilots.scoring import score

    rows = streaming_rows()[:limit] if limit else streaming_rows()
    m = Model()
    hyps, audio_s, t0 = [], 0.0, time.perf_counter()
    for r in rows:
        wav = read_wave(DATA_ROOT / r['local_audio_filepath'])
        audio_s += len(wav) / 16000
        m.reset()
        for i in range(0, len(wav), 1600):
            m.accept_chunk(wav[i:i + 1600])
        hyps.append(m.input_finished())
    wall = time.perf_counter() - t0
    metrics, _ = score(rows, hyps)
    print('RESULT ' + json.dumps({'n': len(rows), 'audio_s': round(audio_s, 1), 'wall_s': round(wall, 1),
                                  'rtf': round(wall / audio_s, 4), 'wer': round(metrics['wer'], 2),
                                  'cer': round(metrics['cer'], 2), 'hyps': hyps}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--context', default='70,6')
    p.add_argument('--heads', default='rnnt,ctc')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--variants', default='0,encoder', help="'0' (fp32) and module lists joined by +, e.g. 0,encoder,encoder+joint")
    p.add_argument('--out', default='results/int8_bench')
    p.add_argument('--worker', action='store_true')
    args = p.parse_args()
    if args.worker:
        return worker(args.limit)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results, ref_hyps = [], {}
    for head in args.heads.split(','):
        for int8 in args.variants.split(','):
            # variant: '0' = fp32, otherwise the comma-free module list to quantize, e.g. encoder or encoder+joint
            env = dict(os.environ, TRACK2_NEMO_CONTEXT=args.context, TRACK2_NEMO_HEAD=head, TRACK2_NEMO_THREADS='1',
                       TRACK2_NEMO_INT8='0' if int8 == '0' else '1', TRACK2_NEMO_INT8_MODULES=int8.replace('+', ','),
                       TRACK2_NEMO_FLUSH_TAIL='1', CUDA_VISIBLE_DEVICES='')
            res = subprocess.run([sys.executable, __file__, '--worker', '--limit', str(args.limit)], env=env,
                                 capture_output=True, text=True)
            line = next((l for l in res.stdout.splitlines() if l.startswith('RESULT ')), None)
            if line is None:
                print(json.dumps({'head': head, 'int8': int8, 'error': res.stderr[-600:]}), flush=True)
                continue
            r = json.loads(line[7:])
            hyps = r.pop('hyps')
            if int8 == '0':
                ref_hyps[head] = hyps
            r.update({'head': head, 'int8': int8, 'context': args.context,
                      'identical_to_fp32': sum(a == b for a, b in zip(hyps, ref_hyps.get(head, hyps)))})
            results.append(r)
            print(json.dumps(r), flush=True)
            (out / 'summary.json').write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
