"""Build Train/Dev manifests from the local SAPC folders.

    python -m moonshine.prepare_data

Inputs (relative to SAPC/):
  train/<speaker>/*.wav + train/<speaker>/<speaker>.json   raw Train data
  dev/<speaker>/*.wav                                       raw Dev audio
  manifests/Dev.official.csv                                official Dev ids + normalized refs

Outputs:
  manifests/train.jsonl   one row per Train recording that has a transcript
  manifests/dev.jsonl     one row per official Dev recording
  manifests/report.json   counts, hours, and file hashes

Manifests hold text, not token IDs, so the same files serve any model (teacher or student).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import wave

from .data import SAMPLE_RATE, SAPC_DIR, read_csv, sha256, write_json
from .text import clean_transcript, normalize_references, training_target

DEV_CSV_SHA256 = 'c61a993372b6195099c56fab7d9c5ffc4f72dd23caeb266740b51eb081fa4b96'


def count_samples(path):
    """Number of samples in a 16 kHz mono PCM16 WAV, or None if the file has another format."""
    with wave.open(str(path), 'rb') as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            return None
        return stream.getnframes()


def read_speaker_transcripts(speaker_dir):
    """Map WAV filename -> (raw transcript, etiology) from a speaker's JSON files.

    Same rules as SAPC-template/utils/manifest.py: if a file appears twice, the first wins.
    """
    transcripts = {}
    for json_path in sorted(speaker_dir.glob('*.json')):
        data = json.loads(json_path.read_text(encoding='utf-8'))
        etiology = str(data.get('Etiology', '') or '').strip()
        for item in data.get('Files', []) or []:
            if not isinstance(item, dict):
                continue
            filename = item.get('Filename')
            transcript = (item.get('Prompt') or {}).get('Transcript')
            if filename and transcript is not None:
                name = Path(str(filename).strip()).name
                transcripts.setdefault(name, (str(transcript).strip(), etiology))
    return transcripts


def build_dev(root, workers):
    csv_path = root / 'manifests/Dev.official.csv'
    if sha256(csv_path) != DEV_CSV_SHA256:
        raise RuntimeError('manifests/Dev.official.csv is not the official Dev manifest')
    official = read_csv(csv_path)

    wav_paths = [root / 'dev' / row['speaker'] / (row['id'] + '_16kHz.wav') for row in official]
    with ThreadPoolExecutor(workers) as pool:
        sample_counts = list(pool.map(count_samples, wav_paths))
    missing = [str(path) for path, count in zip(wav_paths, sample_counts) if not count]
    if missing:
        raise FileNotFoundError(f'{len(missing)} Dev WAVs missing or not 16 kHz mono, e.g. {missing[:3]}')

    rows = []
    for row, path, samples in zip(official, wav_paths, sample_counts):
        rows.append({
            'id': row['id'], 'speaker': row['speaker'], 'etiology': row['etiology'],
            'audio_filepath': str(path.relative_to(root)),
            'samples': samples, 'duration': samples / SAMPLE_RATE,
            'text': row['text'],
            # Use the official normalized references as given.
            'refs': [row['norm_text_with_disfluency'], row['norm_text_without_disfluency']],
        })
    return rows


def build_train(root, workers, dev_speakers):
    speaker_dirs = sorted(path for path in (root / 'train').iterdir() if path.is_dir())
    leaked = {path.name for path in speaker_dirs} & dev_speakers
    if leaked:
        raise RuntimeError(f'Train/Dev speaker leakage: {sorted(leaked)[:3]}')

    report = {'speakers': len(speaker_dirs), 'wavs_without_transcript': 0, 'unreadable_or_not_16k': 0,
              'empty_target': 0, 'clean_raw_targets': 0, 'normalized_fallback_targets': 0}
    candidates = []  # (speaker, etiology, wav path, raw transcript)
    for speaker_dir in speaker_dirs:
        transcripts = read_speaker_transcripts(speaker_dir)
        for wav in sorted(speaker_dir.glob('*.wav')):
            if wav.name not in transcripts:
                report['wavs_without_transcript'] += 1
                continue
            raw, etiology = transcripts[wav.name]
            candidates.append((speaker_dir.name, etiology, wav, clean_transcript(raw)))

    with ThreadPoolExecutor(workers) as pool:
        sample_counts = list(pool.map(count_samples, [wav for _, _, wav, _ in candidates]))

    rows = []
    for (speaker, etiology, wav, raw), samples in zip(candidates, sample_counts):
        if not samples:
            report['unreadable_or_not_16k'] += 1
            continue
        refs = normalize_references(raw)
        target = training_target(raw)
        if target:
            report['clean_raw_targets'] += 1
        else:
            report['normalized_fallback_targets'] += 1
            target = refs[0].strip()
        if not target:
            report['empty_target'] += 1
            continue
        rows.append({
            # Official ids omit the "_16kHz" suffix of the local filenames.
            'id': wav.stem.removesuffix('_16kHz'), 'speaker': speaker, 'etiology': etiology,
            'audio_filepath': str(wav.relative_to(root)),
            'samples': samples, 'duration': samples / SAMPLE_RATE,
            'text': raw, 'target': target, 'refs': list(refs),
        })
    report['recordings'] = len(rows)
    report['audio_hours'] = sum(row['duration'] for row in rows) / 3600
    return rows, report


def write_jsonl(path, rows):
    with path.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=SAPC_DIR)
    parser.add_argument('--workers', type=int, default=32, help='threads for reading WAV headers')
    args = parser.parse_args()
    out = args.root / 'manifests'

    dev = build_dev(args.root, args.workers)
    write_jsonl(out / 'dev.jsonl', dev)
    print(f'Dev: {len(dev)} recordings, {sum(r["duration"] for r in dev) / 3600:.1f} h', flush=True)

    train, train_report = build_train(args.root, args.workers, {row['speaker'] for row in dev})
    write_jsonl(out / 'train.jsonl', train)

    report = {
        'train': train_report,
        'dev': {'recordings': len(dev), 'speakers': len({r['speaker'] for r in dev}),
                'audio_hours': sum(r['duration'] for r in dev) / 3600},
        'official_train_for_comparison': {'recordings': 336075, 'speakers': 875},
        'train_sha256': sha256(out / 'train.jsonl'),
        'dev_sha256': sha256(out / 'dev.jsonl'),
    }
    write_json(out / 'report.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
