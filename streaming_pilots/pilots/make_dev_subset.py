"""Write the historical Dev-N subset (first N ids by SHA-256 of the id) with relative audio paths.

Run locally, then push data/ to the cluster. Usage:
    python -m pilots.make_dev_subset --manifest ../SAPC/manifests/dev.jsonl --limit 1000
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--audio-root', default=None, help='directory that audio_filepath is relative to')
    p.add_argument('--limit', type=int, default=1000)
    p.add_argument('--out', default='data')
    args = p.parse_args()
    manifest = Path(args.manifest)
    audio_root = Path(args.audio_root) if args.audio_root else manifest.parent.parent
    rows = [json.loads(line) for line in manifest.open(encoding='utf-8') if line.strip()]
    rows = sorted(rows, key=lambda r: hashlib.sha256(r['id'].encode()).digest())[:args.limit]
    rows.sort(key=lambda r: r['id'])
    out = Path(args.out)
    for row in rows:
        src = audio_root / row['audio_filepath']
        dst = out / row['audio_filepath']
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copyfile(src, dst)
    name = out / f'dev{args.limit}.jsonl'
    with name.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    hours = sum(r['duration'] for r in rows) / 3600
    print(json.dumps({'rows': len(rows), 'hours': round(hours, 2), 'manifest': str(name)}))


if __name__ == '__main__':
    main()
