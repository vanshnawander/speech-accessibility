"""Build the conversational text pool for synthetic speech (pilots/p1u_synth_gen.py).

Source: Google Taskmaster-1 (self-dialogs, woz-dialogs) and Taskmaster-2 (7 domains), CC BY 4.0: spoken-style
English task conversations (ordering food, booking, weather, ...). Text only, no audio.
Output: data/text_pool_taskmaster.jsonl, one passage per line: {"text", "source", "dialog", "turns"}.
A passage is 1-4 consecutive turns of one conversation (so long target durations can be matched),
at most 600 characters; turns are cleaned (ASCII only, no URLs or bracketed annotations, 2+ words).

    python -I tools/build_text_pool.py DOWNLOAD_DIR OUT.jsonl [KEEP=200000]
"""
import json
import re
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
KEEP = int(sys.argv[3]) if len(sys.argv) > 3 else 200000   # random sample of passages (the full pool is 1.7M, 376 MB)
URL = re.compile(r'https?://\S+|www\.\S+')


def clean(t):
    t = URL.sub(' ', t or '')
    t = re.sub(r'\[[^\]]*\]|\([^)]*\)', ' ', t)
    t = t.replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"')
    t = re.sub(r'\s+', ' ', t).strip()
    if not t or not t.isascii() or len(t.split()) < 2 or re.search(r'[<>{}|\\@#*_=~^]', t):
        return None
    return t


def dialogs():
    for f in sorted(src.glob('*.json')):
        try:
            data = json.loads(f.read_text())
        except Exception:  # noqa: BLE001
            continue
        for d in data:
            turns = [clean(u.get('text')) for u in d.get('utterances', [])]
            yield f.stem, d.get('conversation_id', ''), turns


import random
rows, seen = [], set()
if True:
    for source, did, turns in dialogs():
        for i in range(len(turns)):
            for k in range(1, 5):
                seg = turns[i:i + k]
                if len(seg) < k or any(t is None for t in seg):
                    break
                text = ' '.join(s if s[-1] in '.?!' else s + '.' for s in seg)   # one sentence end per turn, for prosody
                if len(text) > 600:
                    break
                if text in seen:
                    continue
                seen.add(text)
                rows.append({'text': text, 'source': source, 'dialog': did, 'turns': k})
random.Random(0).shuffle(rows)
with out.open('w') as w:
    for r in rows[:KEEP]:
        w.write(json.dumps(r) + '\n')
print(json.dumps({'passages_total': len(rows), 'kept': min(KEEP, len(rows)), 'out': str(out)}))
