"""Write a NeMo training manifest for SAPC2 Train (no audio copied), with a drop audit.

Rows are taken in SHA-256-of-id order (speaker- and etiology-proportional) up to --hours, with
the normalized first reference as the target (the form the official scorer compares against:
lowercase, no punctuation, digits kept, e.g. "set a reminder at 6 30 pm").

Every excluded row is counted by reason, in rows and hours, and written to
<out>/<name>.audit.json. The build FAILS if more than --max-drop-pct of the available audio is
excluded, so a filter can never again silently remove a whole category of speech. (Before
2026-11-10 an a-z-only filter and a 20 s cap removed 144 h of number utterances and 94 h of
long clips, 37% of Train, without anyone noticing; see REPORT.md, full-Dev error analysis.)

Allowed target characters must be representable by the model tokenizer: a-z, apostrophe,
space, and digits 0-9 (digits need `p1_adapt --add-digit-tokens`; pass --no-digits for a stock
FastConformer vocabulary). References containing the annotators' UNK marker are excluded.

Usage: python -m pilots.make_train_manifest --manifest ../SAPC/manifests/train.jsonl --hours 0 --name train_full
"""
import argparse
import collections
import hashlib
import json
import re
from pathlib import Path


# 743 Train references (CP/DS, 2.3 h) keep the annotators' word timestamps ("ts 2.897 3.416 how 4.122
# ..."). They were excluded by accident while digits were disallowed; once digits became valid
# tokens (2026-11-10) they entered training as garbage targets. Found 2026-11-18 (P1f).
TIMESTAMPS = re.compile(r"(^|\s)ts\s+\d|\b\d+\.\d{2,}\s+\d+\.\d{2,}\b")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--hours', type=float, default=0, help='0 = all eligible rows')
    p.add_argument('--min-seconds', type=float, default=0.5)
    p.add_argument('--max-seconds', type=float, default=30.0)
    p.add_argument('--no-digits', action='store_true', help='stock vocabulary without digit tokens')
    p.add_argument('--max-drop-pct', type=float, default=5.0,
                   help='fail if more than this share of available audio is excluded')
    p.add_argument('--name', default=None, help='output file stem (default train_<hours>h / train_all)')
    p.add_argument('--audio-suffix', default=None, help='e.g. .flac to point at FLAC copies')
    p.add_argument('--out', default='data')
    args = p.parse_args()

    # Must match what the model tokenizer can emit: stock FastConformer = a-z ' space;
    # with pilots/vocab_digits.py also digits and . % $ £ € ¢ +.
    allowed = re.compile(r"[a-z' ]+" if args.no_digits else r"[a-z0-9' .%$£€¢+]+")
    rows = [json.loads(line) for line in open(args.manifest, encoding='utf-8') if line.strip()]
    rows.sort(key=lambda r: hashlib.sha256(r['id'].encode()).digest())
    budget = args.hours * 3600 if args.hours > 0 else float('inf')
    dropped = collections.defaultdict(lambda: [0, 0.0])
    total_s = sum(r['duration'] for r in rows)
    used, kept = 0.0, []
    for r in rows:
        text = (r.get('refs') or [''])[0]
        text = re.sub(r'^(ts )+', '', text)  # leftover timestamp-tier marker without timestamps
        reason = None
        if not text.strip():
            reason = 'empty reference'
        elif 'unk' in text.lower().split():
            reason = 'UNK marker in reference'
        elif TIMESTAMPS.search(text):
            reason = 'annotation timestamps in reference'
        elif r['duration'] < args.min_seconds:
            reason = f'shorter than {args.min_seconds} s'
        elif r['duration'] > args.max_seconds:
            reason = f'longer than {args.max_seconds} s'
        elif not allowed.fullmatch(text):
            reason = 'digits/symbols outside a stock tokenizer' if re.search(r'\d', text) else 'other characters'
        if reason:
            dropped[reason][0] += 1
            dropped[reason][1] += r['duration']
            continue
        if used >= budget:
            continue
        path = r['audio_filepath']
        if args.audio_suffix:
            path = str(Path(path).with_suffix(args.audio_suffix))
        kept.append({'audio_filepath': path, 'duration': r['duration'], 'text': text,
                     'id': r['id'], 'speaker': r['speaker'], 'etiology': r['etiology']})
        used += r['duration']

    drop_s = sum(v[1] for v in dropped.values())
    by_et = collections.defaultdict(float)
    for r in kept:
        by_et[r['etiology']] += r['duration']
    audit = {
        'source': args.manifest, 'available_hours': round(total_s / 3600, 1), 'kept_hours': round(used / 3600, 1),
        'kept_rows': len(kept), 'speakers': len({r['speaker'] for r in kept}),
        'excluded_hours_pct': round(100 * drop_s / max(total_s, 1), 2),
        'excluded': {k: {'rows': v[0], 'hours': round(v[1] / 3600, 2)}
                     for k, v in sorted(dropped.items(), key=lambda kv: -kv[1][1])},
        'kept_by_etiology_hours': {k: round(v / 3600, 1) for k, v in sorted(by_et.items())},
        'kept_with_digits_hours': round(sum(r['duration'] for r in kept if re.search(r'\d', r['text'])) / 3600, 1),
    }
    name = args.name or (f"train_{int(args.hours)}h" if args.hours > 0 else 'train_all')
    out = Path(args.out) / f'{name}.jsonl'
    Path(args.out, f'{name}.audit.json').write_text(json.dumps(audit, indent=1))
    print(json.dumps(audit, indent=1))
    if audit['excluded_hours_pct'] > args.max_drop_pct:
        raise SystemExit(f"refusing to write {out}: {audit['excluded_hours_pct']}% of available audio excluded "
                         f"(> --max-drop-pct {args.max_drop_pct}); see the audit above")
    with out.open('w', encoding='utf-8') as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(json.dumps({'manifest': str(out)}))


if __name__ == '__main__':
    main()
