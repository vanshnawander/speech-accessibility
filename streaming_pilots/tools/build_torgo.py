"""TORGO (dysarthric speakers only) -> 16 kHz mono FLAC + NeMo manifest + one training shard.

Reads the original archives (F.tar.bz2, M.tar.bz2 from the University of Toronto) without trusting
their contents: members are read in memory, never extracted to disk by path. One microphone per
utterance (head mic, else array mic; each prompt is recorded on both). Prompts that are not speech
transcripts are dropped: picture/instruction prompts (paths, [brackets]) and 'xxx' markers.

Output (under --out):
  torgo/<speaker>/<speaker>_<session>_<utt>_16kHz.flac   audio, as in the SAPC shards
  torgo_flac.jsonl                                        manifest, paths relative to the data root
  shards/torgo_000.tar                                    the audio packed like data/shards/flac_*.tar
  torgo_report.json                                       counts, hours, drops per reason, per speaker

Usage: python tools/build_torgo.py --archives DIR --out DIR [--etiology-map F01=Cerebral Palsy,...]
"""
import argparse
import collections
import io
import json
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sapc_text.text import normalize_hypothesis  # noqa: E402

SR = 16000
MICS = ('wav_headMic', 'wav_arrayMic')
NAME = re.compile(r'^(?:[^/]+/)?(?P<spk>[FM]\d\d)/(?P<sess>Session\w+)/(?P<kind>prompts|wav_headMic|wav_arrayMic)/(?P<utt>\d+)\.(?P<ext>txt|wav)$')


def resample(x, sr):
    if sr == SR:
        return x
    n = int(round(len(x) * SR / sr))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def bad_prompt(text):
    t = text.strip()
    if not t:
        return 'empty'
    if '/' in t or '\\' in t or t.lower().startswith('input'):
        return 'picture_or_path'
    if '[' in t or ']' in t:
        return 'instruction'
    if re.search(r'\bxxx\b', t.lower()):
        return 'xxx'
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--archives', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--etiology-map', default='', help='SPK=Etiology,... (default: all Cerebral Palsy)')
    p.add_argument('--max-duration', type=float, default=30.0)
    a = p.parse_args()
    etio = collections.defaultdict(lambda: 'Cerebral Palsy')
    for kv in filter(None, a.etiology_map.split(',')):
        k, v = kv.split('=', 1)
        etio[k.strip()] = v.strip()
    out = Path(a.out)
    (out / 'shards').mkdir(parents=True, exist_ok=True)
    prompts, wavs = {}, collections.defaultdict(dict)
    drops, rows, per_spk = collections.Counter(), [], collections.defaultdict(collections.Counter)
    for arc in sorted(Path(a.archives).glob('[FM].tar.bz2')):
        with tarfile.open(arc, 'r:bz2') as tf:
            for m in tf:
                if not m.isfile():
                    continue
                g = NAME.match(m.name)
                if not g:
                    continue
                key = (g['spk'], g['sess'], g['utt'])
                data = tf.extractfile(m).read()
                if g['kind'] == 'prompts':
                    prompts[key] = data.decode('utf-8', 'replace')
                else:
                    wavs[key][g['kind']] = data
    shard = tarfile.open(out / 'shards' / 'torgo_000.tar', 'w')
    for key in sorted(prompts):
        spk, sess, utt = key
        why = bad_prompt(prompts[key])
        if why:
            drops[why] += 1
            continue
        mic = next((mk for mk in MICS if mk in wavs.get(key, {})), None)
        if mic is None:
            drops['no_audio'] += 1
            continue
        try:
            x, sr = sf.read(io.BytesIO(wavs[key][mic]), dtype='float32')
        except Exception:  # noqa: BLE001 - corrupt member
            drops['unreadable'] += 1
            continue
        if x.ndim > 1:
            x = x.mean(axis=1)
        x = resample(x, sr)
        dur = len(x) / SR
        if dur < 0.5 or dur > a.max_duration or float(np.abs(x).max()) < 1e-4:
            drops['duration_or_silent'] += 1
            continue
        text = normalize_hypothesis(prompts[key].strip())
        if not text:
            drops['empty_after_norm'] += 1
            continue
        rel = f'torgo/{spk}/{spk}_{sess}_{utt}_16kHz.flac'
        buf = io.BytesIO()
        sf.write(buf, x, SR, format='FLAC', subtype='PCM_16')
        ti = tarfile.TarInfo(rel)
        # libsndfile rewrites the FLAC header on close, leaving the position near the start: use the length.
        ti.size = buf.getbuffer().nbytes
        buf.seek(0)
        shard.addfile(ti, buf)
        rows.append({'id': f'torgo_{spk}_{sess}_{utt}', 'audio_filepath': rel, 'duration': round(dur, 3),
                     'text': text, 'refs': [text], 'speaker': f'torgo_{spk}', 'etiology': etio[spk],
                     'source': 'torgo', 'mic': mic})
        per_spk[spk]['utts'] += 1
        per_spk[spk]['sec'] += dur
    shard.close()
    with (out / 'torgo_flac.jsonl').open('w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    rep = {'utterances': len(rows), 'hours': round(sum(r['duration'] for r in rows) / 3600, 2),
           'dropped': dict(drops), 'speakers': {s: {'utts': c['utts'], 'hours': round(c['sec'] / 3600, 2),
                                                     'etiology': etio[s]} for s, c in sorted(per_spk.items())},
           'single_word_share': round(sum(len(r['text'].split()) == 1 for r in rows) / max(len(rows), 1), 3)}
    (out / 'torgo_report.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
