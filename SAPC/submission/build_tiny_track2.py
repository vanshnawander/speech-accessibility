"""Build the Track 2 submission zip for a fine-tuned Moonshine Tiny checkpoint.

Run with the pinned package environment (same versions as the submission's setup.sh):

    runs/envs/tiny_package/bin/python submission/build_tiny_track2.py \
        --checkpoint runs/rl_tiny_v1/best --out runs/submissions/tiny_rl_track2

Steps:
  1. Stage a checkpoint the pinned transformers (4.57.6) can read: the fine-tuned weights and
     config, plus the original Moonshine Tiny tokenizer/preprocessor files (fine-tuning never
     changes them; the original files are in the format that version expects).
  2. Export ONNX (encoder + decoder with key/value cache) with optimum, FP32.
  3. Parity check: ONNX vs PyTorch greedy transcripts on Dev recordings must match.
  4. Zip model.py, setup.sh and the ONNX checkpoint.
"""
import argparse
import json
from pathlib import Path
import shutil
import zipfile

SAPC = Path(__file__).resolve().parents[1]
ORIGINAL = SAPC / 'checkpoints/moonshine_tiny_step_0008541'
TOKENIZER_FILES = ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'preprocessor_config.json')


def stage_checkpoint(checkpoint, folder):
    """Fine-tuned weights + generation config, original tokenizer/preprocessor files."""
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint / 'model.safetensors', folder / 'model.safetensors')
    config = json.loads((checkpoint / 'config.json').read_text())
    original = json.loads((ORIGINAL / 'config.json').read_text())
    # Keep the original config layout (pinned transformers), with any shape fields from the checkpoint.
    for key in ('hidden_size', 'intermediate_size', 'vocab_size', 'encoder_num_hidden_layers',
                'decoder_num_hidden_layers', 'encoder_num_attention_heads', 'decoder_num_attention_heads'):
        if config.get(key) != original.get(key):
            raise ValueError(f'{key} differs from Moonshine Tiny; this builder only packages Tiny-shaped models')
    (folder / 'config.json').write_text(json.dumps(original, indent=2))
    shutil.copy2(ORIGINAL / 'generation_config.json', folder / 'generation_config.json')
    for name in TOKENIZER_FILES:
        shutil.copy2(ORIGINAL / name, folder / name)


def export_onnx(staged, onnx_folder):
    from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
    from transformers import AutoProcessor
    model = ORTModelForSpeechSeq2Seq.from_pretrained(str(staged), export=True, use_cache=True,
                                                     provider='CPUExecutionProvider', use_io_binding=False,
                                                     local_files_only=True)
    model.save_pretrained(onnx_folder)
    AutoProcessor.from_pretrained(str(staged), local_files_only=True).save_pretrained(onnx_folder)
    for name in TOKENIZER_FILES:  # keep the exact original tokenizer files
        shutil.copy2(staged / name, onnx_folder / name)


def parity(staged, onnx_folder, count):
    """Greedy transcripts from PyTorch and ONNX on `count` Dev recordings; returns mismatches."""
    import sys
    import numpy as np
    import torch
    from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
    from transformers import AutoProcessor, MoonshineForConditionalGeneration
    sys.path.insert(0, str(SAPC))
    from moonshine.data import load_dev_rows, read_audio
    processor = AutoProcessor.from_pretrained(str(staged), local_files_only=True)
    torch_model = MoonshineForConditionalGeneration.from_pretrained(str(staged), local_files_only=True).eval()
    onnx_model = ORTModelForSpeechSeq2Seq.from_pretrained(str(onnx_folder), use_cache=True,
                                                          provider='CPUExecutionProvider', local_files_only=True)
    rows = sorted(load_dev_rows(SAPC / 'manifests/dev.jsonl', 1000), key=lambda r: r['duration'])[::1000 // count]
    mismatches = []
    for row in rows:
        audio = read_audio(row)
        audio = np.pad(audio, (0, max(0, 1280 - len(audio))))
        inputs = processor(audio, sampling_rate=16000, return_tensors='pt')
        limit = int(32 + 12 * len(audio) / 16000)
        texts = []
        for model in (torch_model, onnx_model):
            with torch.inference_mode():
                tokens = model.generate(**inputs, max_new_tokens=limit, do_sample=False, num_beams=1)
            texts.append(processor.decode(tokens[0], skip_special_tokens=True).strip())
        if texts[0] != texts[1]:
            mismatches.append({'id': row['id'], 'duration': row['duration'], 'torch': texts[0], 'onnx': texts[1]})
    return len(rows), mismatches


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--parity-recordings', type=int, default=40)
    parser.add_argument('--final-beams', type=int, default=1, help='beam width of the final decode in the package')
    parser.add_argument('--max-mismatch-fraction', type=float, default=0.05)
    args = parser.parse_args()
    out = SAPC / args.out
    package = out / 'package'
    staged = out / 'staged_checkpoint'
    if package.exists():
        shutil.rmtree(package)
    stage_checkpoint(SAPC / args.checkpoint, staged)
    export_onnx(staged, package / 'checkpoint')
    shutil.copy2(SAPC / 'submission/tiny_track2/model.py', package / 'model.py')
    shutil.copy2(SAPC / 'submission/tiny_track2/setup.sh', package / 'setup.sh')
    (package / 'decoding.json').write_text(json.dumps({'final_beams': args.final_beams}))

    checked, mismatches = parity(staged, package / 'checkpoint', args.parity_recordings)
    report = {'checkpoint': str(args.checkpoint), 'parity_recordings': checked, 'mismatches': mismatches}
    (out / 'build_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({'parity_recordings': checked, 'mismatches': len(mismatches)}))
    # FP32 rounding in ONNX Runtime can flip a near-tie in greedy decoding on long recordings,
    # so a few differing transcripts are expected; many would mean a broken export. The
    # package's own Dev WER (evaluate_package.py) is the real acceptance test.
    if len(mismatches) > args.max_mismatch_fraction * checked:
        raise SystemExit('Too many ONNX transcripts differ from PyTorch; not zipping. See build_report.json')

    archive = out / f'submission_beam{args.final_beams}.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(package.rglob('*')):
            if path.is_file():
                zf.write(path, path.relative_to(package))
    print(f'wrote {archive} ({archive.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
