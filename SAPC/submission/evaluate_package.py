"""Run a built Track 2 package the way the ingestion's batch pass does, and score it.

    runs/envs/tiny_package/bin/python submission/evaluate_package.py \
        --package runs/submissions/tiny_rl_track2/package --limit 1000 --workers 4

Each worker process loads the package's Model once, then for every recording: reset(),
1,600-sample (100 ms) chunks through accept_chunk() as fast as possible with a no-op partial
callback, then input_finished(). Reports quick WER/CER and the wall-clock time, plus a
projection for full Dev (47,929 recordings) at the same worker count.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
from pathlib import Path
import sys
import time

SAPC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SAPC))

_model = None


def _load(package, final_beams):
    global _model
    import os
    if final_beams:
        os.environ['SAPC_TINY_FINAL_BEAMS'] = str(final_beams)
    spec = importlib.util.spec_from_file_location('package_model', Path(package) / 'model.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _model = module.Model()
    _model.set_partial_callback(lambda text: None)


def _transcribe(row):
    from moonshine.data import read_audio
    audio = read_audio(row)
    started = time.monotonic()
    _model.reset()
    for start in range(0, len(audio), 1600):
        _model.accept_chunk(audio[start:start + 1600])
    text = _model.input_finished()
    return row['id'], text, time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=1000)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--final-beams', type=int, default=0, help='override the package setting (0 = keep)')
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()

    from moonshine.data import load_dev_rows, write_json
    from moonshine.evaluate import quick_score, write_outputs
    rows = load_dev_rows(SAPC / 'manifests/dev.jsonl', args.limit)
    started = time.monotonic()
    with ProcessPoolExecutor(args.workers, initializer=_load,
                             initargs=(str(SAPC / args.package), args.final_beams)) as pool:
        results = {uid: (text, seconds) for uid, text, seconds in pool.map(_transcribe, rows, chunksize=4)}
    wall = time.monotonic() - started
    texts = [results[row['id']][0] for row in rows]
    score = quick_score(rows, texts)
    audio_hours = sum(row['duration'] for row in rows) / 3600
    report = {**score, 'workers': args.workers, 'final_beams': args.final_beams or 'package default',
              'wall_seconds': round(wall, 1), 'audio_hours': round(audio_hours, 2),
              'compute_seconds_per_audio_hour': round(sum(s for _, s in results.values()) / audio_hours, 1),
              'full_dev_projection_seconds': round(wall * 47929 / len(rows), 0) if args.limit else round(wall, 0)}
    out = SAPC / (args.out or Path(args.package).parent / f'eval_dev{args.limit or "full"}_beam{args.final_beams or "pkg"}')
    write_outputs(out, rows, texts, [False] * len(rows))
    write_json(out / 'results.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
