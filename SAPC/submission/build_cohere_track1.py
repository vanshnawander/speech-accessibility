"""Build the Track 1 submission zip for a fine-tuned Cohere Transcribe checkpoint.

    python submission/build_cohere_track1.py --checkpoint runs/from_modal/cohere_sft_v1_best_s1200 \
        --out runs/submissions/cohere_sft_v1_s1200 --beams 4 \
        --reference runs/from_modal/evals/cohere_sft_v1_s1200_dev1000_beam4/predictions.csv

Steps:
  1. Stage base_model/: weights converted to BF16 (the precision every Dev score was measured
     in; half the upload), plus the checkpoint's config, tokenizer and processor files.
  2. Parity check: the packaged Model.predict on Dev-1000 recordings, compared with the saved
     Dev predictions of the same checkpoint (BF16, batched on an L40S). One recording at a time
     on another GPU can flip a near-tie, so a few differences are expected; many mean a broken package.
  3. Zip model.py, setup.sh, decoding.json and base_model/.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import zipfile

SAPC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SAPC))
SOURCE = SAPC / 'submission/cohere_track1'
KEEP = ('config.json', 'generation_config.json', 'processor_config.json', 'preprocessor_config.json',
        'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json')


def stage_checkpoint(checkpoint, folder):
    """BF16 weights (converted tensor by tensor; peak RAM is one copy of the model) + config files."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    folder.mkdir(parents=True, exist_ok=True)
    tensors = {}
    with safe_open(str(checkpoint / 'model.safetensors'), framework='pt') as source:
        for name in source.keys():
            tensor = source.get_tensor(name)
            tensors[name] = tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor
    save_file(tensors, str(folder / 'model.safetensors'), metadata={'format': 'pt'})
    for name in KEEP:
        if (checkpoint / name).exists():
            shutil.copy2(checkpoint / name, folder / name)
    config = json.loads((folder / 'config.json').read_text())
    config['dtype'] = 'bfloat16'
    config.pop('torch_dtype', None)
    (folder / 'config.json').write_text(json.dumps(config, indent=2))
    return len(tensors)


def load_package_model(package):
    spec = importlib.util.spec_from_file_location('sapc_cohere_submission', package / 'model.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model()


def parity(package, reference, count):
    """Package transcripts vs the saved Dev predictions on `count` recordings spread over durations."""
    from moonshine.data import load_dev_rows, resolve
    from moonshine.text import normalize_hypothesis as normalize
    saved = {}
    with Path(reference).open(newline='') as stream:
        for record in csv.DictReader(stream):
            saved[record['id']] = record['raw_hypos']
    rows = [row for row in load_dev_rows(SAPC / 'manifests/dev.jsonl', 1000) if row['id'] in saved]
    rows = sorted(rows, key=lambda r: r['duration'])[::max(1, len(rows) // count)][:count]
    model = load_package_model(package)
    mismatches = []
    for row in rows:
        text = model.predict(str(resolve(row['audio_filepath'])))
        if normalize(text) != normalize(saved[row['id']]):
            mismatches.append({'id': row['id'], 'duration': row['duration'], 'package': text, 'saved': saved[row['id']]})
    return len(rows), mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--beams', type=int, default=1)
    parser.add_argument('--reference', type=Path, help='predictions.csv of the same checkpoint and beam width (Dev-1000)')
    parser.add_argument('--parity-recordings', type=int, default=40)
    parser.add_argument('--max-mismatch-fraction', type=float, default=0.05)
    parser.add_argument('--reuse-staged', action='store_true', help='keep an existing package/base_model (second beam variant)')
    args = parser.parse_args()
    out = SAPC / args.out
    package = out / 'package'
    base = package / 'base_model'
    if not (args.reuse_staged and (base / 'model.safetensors').exists()):
        if package.exists():
            shutil.rmtree(package)
        tensors = stage_checkpoint(SAPC / args.checkpoint, base)
        print(f'staged {tensors} tensors in BF16 -> {base}')
    for name in ('model.py', 'setup.sh'):
        shutil.copy2(SOURCE / name, package / name)
    (package / 'decoding.json').write_text(json.dumps({'beams': args.beams}))

    report = {'checkpoint': str(args.checkpoint), 'beams': args.beams}
    if args.reference:
        checked, mismatches = parity(package, SAPC / args.reference, args.parity_recordings)
        report.update({'parity_recordings': checked, 'mismatches': mismatches, 'reference': str(args.reference)})
        print(json.dumps({'parity_recordings': checked, 'mismatches': len(mismatches)}))
        if len(mismatches) > args.max_mismatch_fraction * checked:
            (out / f'build_report_beam{args.beams}.json').write_text(json.dumps(report, indent=2))
            raise SystemExit('Too many transcripts differ from the saved Dev predictions; not zipping.')

    archive = out / f'submission_beam{args.beams}.zip'
    with zipfile.ZipFile(archive, 'w') as zf:
        for path in sorted(package.rglob('*')):
            if path.is_file():  # weights are stored uncompressed: BF16 barely compresses and deflate is slow
                kind = zipfile.ZIP_STORED if path.suffix == '.safetensors' else zipfile.ZIP_DEFLATED
                zf.write(path, path.relative_to(package), compress_type=kind)
    digest = hashlib.sha256()
    with archive.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 24), b''):
            digest.update(block)
    report.update({'archive': str(archive.relative_to(SAPC)), 'bytes': archive.stat().st_size, 'sha256': digest.hexdigest()})
    (out / f'build_report_beam{args.beams}.json').write_text(json.dumps(report, indent=2))
    print(f'wrote {archive} ({archive.stat().st_size / 1e9:.2f} GB) sha256 {digest.hexdigest()[:16]}…')


if __name__ == '__main__':
    main()
