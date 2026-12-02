"""Shared paths and data helpers for the Track 2 NeMo latency measurement."""
import csv
import json
import os
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PILOTS_ROOT = HERE.parent                      # streaming_pilots/
PROJECT = PILOTS_ROOT.parent                   # speech-accessibility/
DATA_ROOT = PROJECT / 'SAPC'
OFFICIAL_STREAMING_CSV = PROJECT / 'artifacts/moonshine_tiny/latency_audit/Dev_streaming.csv'
DEV_MANIFEST = DATA_ROOT / 'manifests/dev.jsonl'
# TRACK2_NEMO_RESULTS redirects outputs (used for smoke tests so they never mix with real results).
RESULTS = Path(os.environ.get('TRACK2_NEMO_RESULTS') or PILOTS_ROOT / 'results/latency_large_all')
LOCAL_STREAMING_CSV = RESULTS / 'Dev_streaming_local.csv'
TEMPLATE = PROJECT / 'SAPC-template'
LOCAL_DECODE = TEMPLATE / 'track2_starting_kit/local_decode.py'
COMPUTE_LATENCY = TEMPLATE / 'utils/compute_latency.py'
# The local SAPC-template checkout predates track2_reject_check.py; this is the pinned official copy
# (commit 43a5e5f) already used for the earlier Moonshine/CTC audits. Its compute_latency.py and
# normalize_hyp.py are byte-identical to the ones in SAPC-template/utils.
REJECT_CHECK = PROJECT / 'artifacts/compact_ctc/track2_official/utils/track2_reject_check.py'


def streaming_rows():
    """The 123 official streaming rows joined with the local manifest (audio path, two references)."""
    with OFFICIAL_STREAMING_CSV.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    wanted = {r['id'] for r in rows}
    local = {}
    with DEV_MANIFEST.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r['id'] in wanted:
                    local[r['id']] = r
    out = []
    for r in rows:
        m = local[r['id']]
        out.append({**r, 'local_audio_filepath': m['audio_filepath'], 'refs': m['refs'],
                    'path': str(DATA_ROOT / m['audio_filepath'])})
    return out


def write_local_streaming_csv(limit=0):
    """Official Dev_streaming.csv with only `audio_filepath` rewritten to the local layout under SAPC/."""
    rows = streaming_rows()
    rows = rows[:limit] if limit else rows
    with OFFICIAL_STREAMING_CSV.open(newline='', encoding='utf-8') as f:
        fields = csv.DictReader(f).fieldnames
    RESULTS.mkdir(parents=True, exist_ok=True)
    with LOCAL_STREAMING_CSV.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({**{k: r[k] for k in fields}, 'audio_filepath': r['local_audio_filepath']})
    return rows


def read_wave(path):
    """Same decoding as the official local_decode.read_wave (16 kHz mono PCM16 -> float32)."""
    with wave.open(str(path), 'rb') as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f'Unexpected WAV format: {path}')
        data = f.readframes(f.getnframes())
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def percentile(values, q):
    """Linear-interpolation percentile, q in [0, 100] (same rule as compute_latency._percentile)."""
    if not values:
        return None
    xs = sorted(values)
    rank = q / 100 * (len(xs) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] * (1 - (rank - lo)) + xs[hi] * (rank - lo)
