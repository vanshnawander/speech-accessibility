"""Pack SAPC Train audio as lossless 16 kHz FLAC tar shards for upload to Ada.

The full Train set is 47.6 GB of WAV; FLAC is 43.7% of that (20.8 GB, bit-exact). Shards are
built one at a time so neither the local disk nor Ada's quota ever holds an extra full copy:

  python -m pilots.make_flac_shards plan  --manifest data/train_all.jsonl --first data/train_100h.jsonl
  python -m pilots.make_flac_shards build --shard 3 --out <dir>      # writes <dir>/flac_003.tar

`plan` writes data/flac_plan.json (shard -> row ids; rows of --first go into the first shards so
the subset already on Ada can be replaced early) and the FLAC manifests data/train_all_flac.jsonl
and data/train_100h_flac.jsonl (same rows as the WAV manifests, .flac paths). Member names are
train/<speaker>/<stem>.flac, relative to the data root, as stage_train expects.

Run with the fi-bench conda env (soundfile with libsndfile 1.2).
"""
import argparse
import io
import json
import os
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SAPC_ROOT = Path(os.environ.get('SAPC_ROOT', '/home/vanshnawander/Documents/speech-accessibility/SAPC'))
PLAN = Path('data/flac_plan.json')  # default; --plan-file selects another
FLAC_RATIO = 0.437  # measured on 300 random Train clips


def flac_path(wav_rel):
    return str(Path(wav_rel).with_suffix('.flac'))


def read_rows(path):
    return [json.loads(line) for line in open(path, encoding='utf-8') if line.strip()]


def plan(args):
    global PLAN
    PLAN = Path(args.plan_file)
    rows = read_rows(args.manifest)
    first = {r['id'] for r in read_rows(args.first)} if args.first else set()
    ordered = [r for r in rows if r['id'] in first] + [r for r in rows if r['id'] not in first]
    target = args.shard_gb * 1e9 / FLAC_RATIO  # WAV bytes per shard
    shards, cur, size = [], [], 0
    for r in ordered:
        b = os.path.getsize(SAPC_ROOT / r['audio_filepath'])
        # Start a new shard at the size target, and also where the --first subset ends.
        boundary = cur and first and (r['id'] in first) != (cur[-1] in first)
        if cur and (size + b > target or boundary):
            shards.append(cur)
            cur, size = [], 0
        cur.append(r['id'])
        size += b
    if cur:
        shards.append(cur)
    n_first = sum(1 for s in shards if s[0] in first)
    PLAN.write_text(json.dumps({'manifest': args.manifest, 'first': args.first, 'n_first_shards': n_first,
                                'prefix': args.prefix, 'shards': shards}))
    outs = ((args.manifest, args.flac_manifest), (args.first, 'data/train_100h_flac.jsonl'))
    for src, dst in outs:
        if src:
            with open(dst, 'w', encoding='utf-8') as f:
                for r in read_rows(src):
                    f.write(json.dumps({**r, 'audio_filepath': flac_path(r['audio_filepath'])}, ensure_ascii=False) + '\n')
    print(json.dumps({'shards': len(shards), 'first_subset_shards': n_first, 'rows': len(ordered)}))


def encode(rel):
    import soundfile as sf

    x, sr = sf.read(str(SAPC_ROOT / rel), dtype='int16')
    if sr != 16000 or x.ndim != 1:
        raise ValueError(f'{rel}: expected 16 kHz mono, got sr={sr} shape={x.shape}')
    b = io.BytesIO()
    sf.write(b, x, sr, format='FLAC', subtype='PCM_16')
    return flac_path(rel), b.getvalue()


def build(args):
    spec = json.loads(Path(args.plan_file).read_text())
    ids = set(spec['shards'][args.shard])
    rels = [r['audio_filepath'] for r in read_rows(spec['manifest']) if r['id'] in ids]
    out = Path(args.out) / f"{spec.get('prefix', 'flac')}_{args.shard:03d}.tar"
    part = out.with_suffix('.tar.partial')
    t0, total = time.time(), 0
    with tarfile.open(part, 'w') as tar, ProcessPoolExecutor(args.workers) as pool:
        for name, data in pool.map(encode, rels, chunksize=64):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            total += len(data)
    part.replace(out)
    print(json.dumps({'shard': args.shard, 'files': len(rels), 'gb': round(total / 1e9, 3),
                      'seconds': round(time.time() - t0, 1), 'path': str(out)}))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('plan')
    a.add_argument('--manifest', default='data/train_all.jsonl')
    a.add_argument('--first', default='data/train_100h.jsonl')
    a.add_argument('--shard-gb', type=float, default=1.0)
    a.add_argument('--prefix', default='flac')
    a.add_argument('--flac-manifest', default='data/train_all_flac.jsonl')
    a.add_argument('--plan-file', default=str(PLAN))
    b = sub.add_parser('build')
    b.add_argument('--shard', type=int, required=True)
    b.add_argument('--plan-file', default=str(PLAN))
    b.add_argument('--out', required=True)
    b.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = p.parse_args()
    plan(args) if args.cmd == 'plan' else build(args)


if __name__ == '__main__':
    main()
