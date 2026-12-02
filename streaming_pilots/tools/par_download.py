"""Parallel HTTP range download for servers that throttle each connection (e.g. the TORGO host,
~60-90 KB/s per connection). Resumable: finished parts are kept in <dest>.parts/ and skipped.

Usage: python tools/par_download.py URL DEST [--conns 16]
"""
import argparse
import concurrent.futures as cf
import os
import time
import urllib.request
from pathlib import Path

CHUNK = 32 << 20  # 32 MB parts


def size_of(url):
    req = urllib.request.Request(url, method='HEAD')
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers['Content-Length'])


def fetch(url, part, start, end, retries=8):
    want = end - start + 1
    if part.exists() and part.stat().st_size == want:
        return want
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
            tmp = part.with_suffix('.tmp')
            with urllib.request.urlopen(req, timeout=120) as r, tmp.open('wb') as f:
                while b := r.read(1 << 20):
                    f.write(b)
            if tmp.stat().st_size != want:
                raise IOError(f'short part {tmp.stat().st_size} != {want}')
            tmp.replace(part)
            return want
        except Exception as exc:  # noqa: BLE001 - retried
            time.sleep(5 * (attempt + 1))
            last = exc
    raise RuntimeError(f'part {start}-{end} failed: {last}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('url')
    p.add_argument('dest')
    p.add_argument('--conns', type=int, default=16)
    a = p.parse_args()
    dest = Path(a.dest)
    total = size_of(a.url)
    if dest.exists() and dest.stat().st_size == total:
        print(f'{dest.name}: already complete ({total} bytes)')
        return
    parts_dir = Path(str(dest) + '.parts')
    parts_dir.mkdir(parents=True, exist_ok=True)
    ranges = [(i, s, min(s + CHUNK, total) - 1) for i, s in enumerate(range(0, total, CHUNK))]
    t0, done = time.time(), 0
    with cf.ThreadPoolExecutor(a.conns) as ex:
        futs = [ex.submit(fetch, a.url, parts_dir / f'{i:05d}', s, e) for i, s, e in ranges]
        for f in cf.as_completed(futs):
            done += f.result()
            print(f'{dest.name}: {done / total:6.1%} {done / 1e6 / max(time.time() - t0, 1):.2f} MB/s', flush=True)
    tmp = dest.with_suffix(dest.suffix + '.joining')
    with tmp.open('wb') as out:
        for i, _, _ in ranges:
            with (parts_dir / f'{i:05d}').open('rb') as f:
                while b := f.read(1 << 24):
                    out.write(b)
    if tmp.stat().st_size != total:
        raise SystemExit(f'joined size {tmp.stat().st_size} != {total}')
    tmp.replace(dest)
    for f in parts_dir.iterdir():
        f.unlink()
    parts_dir.rmdir()
    print(f'{dest.name}: complete, {total} bytes in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
