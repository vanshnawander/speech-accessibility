"""Build the Track 2 submission zip for a fine-tuned Moonshine Tiny checkpoint or a cut student.

Run with the pinned package environment (same versions as the submission's setup.sh):

    runs/envs/tiny_package/bin/python submission/build_tiny_track2.py \
        --checkpoint runs/rl_tiny_v1/best --out runs/submissions/tiny_rl_track2

Steps:
  1. Stage a checkpoint the pinned transformers (4.57.6) can read: the fine-tuned weights and
     config, plus the original Moonshine Tiny tokenizer/preprocessor files (fine-tuning never
     changes them; the original files are in the format that version expects). A student
     (design.json next to the weights, e.g. m24 or m15s2) gets the original config with its
     own layer counts and vocabulary size, and its own tokenizer files when the vocabulary was
     switched; factorized-vocabulary students (vocab_rank > 0) are not a plain HF model and
     are refused.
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
    """Fine-tuned weights + generation config, original tokenizer/preprocessor files.

    Returns the staged vocabulary size (32,768 for Tiny-shaped models, 1,024 for the "s" students).
    """
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint / 'model.safetensors', folder / 'model.safetensors')
    original = json.loads((ORIGINAL / 'config.json').read_text())
    design_file = checkpoint / 'design.json'
    if design_file.exists():
        design = json.loads(design_file.read_text())
        if design.get('vocab_rank'):
            raise ValueError('Factorized-vocabulary students cannot be exported as a plain Moonshine model')
        config = dict(original)
        config.update({'hidden_size': design['width'], 'intermediate_size': design['ffn'], 'vocab_size': design['vocab'],
                       'encoder_num_hidden_layers': design['encoder_layers'], 'decoder_num_hidden_layers': design['decoder_layers'],
                       'encoder_num_attention_heads': design['heads'], 'decoder_num_attention_heads': design['heads']})
    else:
        config = json.loads((checkpoint / 'config.json').read_text())
        # Keep the original config layout (pinned transformers), with any shape fields from the checkpoint.
        for key in ('hidden_size', 'intermediate_size', 'vocab_size', 'encoder_num_hidden_layers',
                    'decoder_num_hidden_layers', 'encoder_num_attention_heads', 'decoder_num_attention_heads'):
            if config.get(key) != original.get(key):
                raise ValueError(f'{key} differs from Moonshine Tiny and no design.json describes the model')
        config = original
    (folder / 'config.json').write_text(json.dumps(config, indent=2))
    shutil.copy2(ORIGINAL / 'generation_config.json', folder / 'generation_config.json')
    if config['vocab_size'] != original['vocab_size']:
        # A switched vocabulary: the student's own tokenizer.json, the original audio preprocessor,
        # and a tokenizer config the pinned transformers can read (the training environment's
        # transformers 5 writes "TokenizersBackend", unknown to 4.57).
        shutil.copy2(checkpoint / 'tokenizer.json', folder / 'tokenizer.json')
        special = {'bos_token': '<s>', 'eos_token': '</s>', 'pad_token': '</s>', 'unk_token': '<unk>'}
        tokenizer_config = {**special, 'clean_up_tokenization_spaces': False, 'model_max_length': 10 ** 30,
                            'processor_class': 'Wav2Vec2Processor', 'tokenizer_class': 'PreTrainedTokenizerFast'}
        (folder / 'tokenizer_config.json').write_text(json.dumps(tokenizer_config, indent=2))
        (folder / 'special_tokens_map.json').write_text(json.dumps(special, indent=2))
        shutil.copy2(ORIGINAL / 'preprocessor_config.json', folder / 'preprocessor_config.json')
        return config['vocab_size']
    for name in TOKENIZER_FILES:
        shutil.copy2(ORIGINAL / name, folder / name)
    return config['vocab_size']


def use_moonshine_layer_counts():
    """Point optimum's Moonshine export at the real encoder/decoder layer counts.

    optimum's generic seq2seq mapping reads both counts from `num_hidden_layers`, which
    Moonshine aliases to the encoder's; a student with fewer decoder layers (m24: 4) then
    gets the wrong number of cache outputs ("number of output names provided (25) exceeded
    number of outputs (17)"). Harmless for Tiny itself (6 and 6).
    """
    from optimum.exporters.onnx.model_configs import MoonshineOnnxConfig
    from optimum.utils.normalized_config import NormalizedSeq2SeqConfig
    MoonshineOnnxConfig.NORMALIZED_CONFIG_CLASS = NormalizedSeq2SeqConfig.with_args(
        encoder_num_layers='encoder_num_hidden_layers', decoder_num_layers='decoder_num_hidden_layers',
        encoder_num_attention_heads='encoder_num_attention_heads', decoder_num_attention_heads='decoder_num_attention_heads')


def export_onnx(staged, onnx_folder):
    from optimum.onnxruntime import ORTModelForSpeechSeq2Seq
    from transformers import AutoProcessor
    use_moonshine_layer_counts()
    model = ORTModelForSpeechSeq2Seq.from_pretrained(str(staged), export=True, use_cache=True,
                                                     provider='CPUExecutionProvider', use_io_binding=False,
                                                     local_files_only=True)
    model.save_pretrained(onnx_folder)
    AutoProcessor.from_pretrained(str(staged), local_files_only=True).save_pretrained(onnx_folder)
    for name in TOKENIZER_FILES:  # keep the exact staged tokenizer files
        if (staged / name).exists():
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
    parser.add_argument('--tokens-per-second', type=float, default=None,
                        help='generation budget per second of audio (default 12 for the 32k vocabulary, 16 for 1,024 tokens)')
    parser.add_argument('--rezip-only', action='store_true',
                        help='keep the exported ONNX checkpoint in <out>/package; refresh model.py, setup.sh and decoding.json and zip')
    args = parser.parse_args()
    out = SAPC / args.out
    package = out / 'package'
    staged = out / 'staged_checkpoint'
    if args.rezip_only:
        if not (package / 'checkpoint' / 'encoder_model.onnx').exists():
            raise SystemExit(f'No exported checkpoint under {package}; run without --rezip-only first')
        vocab_size = json.loads((package / 'checkpoint' / 'config.json').read_text())['vocab_size']
    else:
        if package.exists():
            shutil.rmtree(package)
        vocab_size = stage_checkpoint(SAPC / args.checkpoint, staged)
        export_onnx(staged, package / 'checkpoint')
    shutil.copy2(SAPC / 'submission/tiny_track2/model.py', package / 'model.py')
    shutil.copy2(SAPC / 'submission/tiny_track2/setup.sh', package / 'setup.sh')
    # The 1,024-token vocabulary spells words in ~32% more tokens, so its generation budget is larger.
    tokens_per_second = args.tokens_per_second or (12.0 if vocab_size >= 32768 else 16.0)
    (package / 'decoding.json').write_text(json.dumps({'final_beams': args.final_beams, 'tokens_per_second': tokens_per_second}))

    if not args.rezip_only:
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
            if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
                zf.write(path, path.relative_to(package))
    print(f'wrote {archive} ({archive.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
