"""Split Dev into recordings whose prompt text also occurs in Train ("seen") and the rest ("unseen").

    python -m moonshine.dev_unseen                       # writes manifests/dev_unseen.jsonl and dev_seen.jsonl
    python -m moonshine.dev_unseen --manifests /runs/sapc_moonshine/manifests   # on Modal

Dev speakers never appear in Train, but 59% of Dev recordings read a prompt that other speakers
also read in Train, and the adapted models score far better on those (Tiny: 8.4% WER on seen
prompts against 21.2% on unseen ones at the same durations). Checkpoint selection on the seen
prompts therefore rewards memorized text. A recording is "seen" if either of its two normalized
references equals either reference of any Train recording.
"""
import argparse
import json
from pathlib import Path

from .data import SAPC_DIR, read_jsonl


def split(train_rows, dev_rows):
    train_texts = {text for row in train_rows for text in row['refs'] if text}
    seen = [row for row in dev_rows if any(text in train_texts for text in row['refs'])]
    unseen = [row for row in dev_rows if not any(text in train_texts for text in row['refs'])]
    return seen, unseen


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--manifests', type=Path, default=SAPC_DIR / 'manifests')
    args = parser.parse_args()
    folder = args.manifests
    seen, unseen = split(read_jsonl(folder / 'train.jsonl'), read_jsonl(folder / 'dev.jsonl'))
    for name, rows in (('dev_seen', seen), ('dev_unseen', unseen)):
        with (folder / f'{name}.jsonl').open('w') as stream:
            for row in rows:
                stream.write(json.dumps(row) + '\n')
    report = {'dev_seen': len(seen), 'dev_unseen': len(unseen),
              'unseen_hours': round(sum(r['duration'] for r in unseen) / 3600, 2)}
    print(json.dumps(report))
    return report


if __name__ == '__main__':
    main()
