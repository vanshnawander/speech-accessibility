"""P1u: synthetic dysarthric speech from a per-disorder F5-TTS model (p1t_f5tts), filtered by an ASR check.

For one etiology:
  1. reference clips: real recordings of that etiology (Train + the Dev subset; user decision 2026-11-25:
     Dev voices are allowed, ASR models trained on this data get their Dev WER labelled "Dev seen"),
     3-10 s and at least 6 words, drawn speaker-balanced;
  2. text: NOT SAPC transcripts (user, 2026-11-27) but passages of a public conversational corpus
     (--text-pool, built by tools/build_text_pool.py from Taskmaster-1/2, CC BY 4.0): 1-4 consecutive turns.
     Durations follow the real data: a target length is drawn from the real duration distribution of this
     etiology's training recordings, and a passage is chosen whose length at the reference speaker's own
     speaking rate (characters per second, pauses included) matches it within +-15%;
  3. F5-TTS continues the reference with the new sentence (32 steps, CFG 2, sway -1); the reference text is
     ended with ". " so its last word does not leak into the generated part (seen in the first samples);
  4. filter: our best streaming ASR transcribes each clip; keep it if its WER against the intended sentence is
     at most --max-wer (removes garbled or truncated clips). Note: this favours clips the ASR already finds
     easy; --max-wer is lenient on purpose;
  5. kept clips are written as 16 kHz FLAC into data/shards/synth_<e>_000.tar (unpacked by stage_train for
     every training job) and listed in data/synth_<e>.jsonl (speaker "synth_<e>_<reference speaker>").

The TTS model file can imitate participants' voices: it stays on Ada (--delete-model removes the copy used
here when the job ends) and the desktop; nothing goes to Hugging Face.
Named p1* so slurm/pilot.sbatch stages the training audio (the reference clips).

    sbatch slurm/pilot.sbatch p1u_synth_gen --etiology cp --model-file data/tts/f5tts_cp.pt --hours 5 --delete-model
"""
import argparse
import json
import os
import random
import re
import tarfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from pilots.p1t_f5tts import ARCH, ETIOLOGIES, HOP, SR, read_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--etiology', required=True, choices=sorted(ETIOLOGIES))
    p.add_argument('--model-file', required=True, help='exported p1t model (ema_model_state_dict layout)')
    p.add_argument('--hours', type=float, default=5.0, help='stop when this much audio has been KEPT')
    p.add_argument('--max-clips', type=int, default=0, help='testing: stop after this many generated clips')
    p.add_argument('--train-manifest', default='train_v4_flac.jsonl')
    p.add_argument('--dev-manifest', default='tts_dev_subset.jsonl')
    p.add_argument('--text-pool', default='text_pool_taskmaster.jsonl', help='conversational passages {"text": ...} (under DATA_ROOT or data/)')
    p.add_argument('--asr-model', default='hf:results/p8b_99147/model.nemo')
    p.add_argument('--max-wer', type=float, default=25.0)
    p.add_argument('--max-seconds', type=float, default=25.0, help='longest generated clip (s)')
    p.add_argument('--steps', type=int, default=32)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--delete-model', action='store_true')
    p.add_argument('--data-dir', default='data', help='where the shard and manifest go (Ada: data/ on /home2)')
    p.add_argument('--out', default=os.path.join('results', 'p1u_' + os.environ.get('SLURM_JOB_ID', 'local')))
    a = p.parse_args()
    t0 = time.time()
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ.get('DATA_ROOT', 'data'))
    data = Path(a.data_dir)
    (data / 'shards').mkdir(parents=True, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    # always a private subdirectory: the rmtree at the end must never remove $TMPDIR itself (it once deleted
    # the caller's log and outputs that lived in $TMPDIR)
    base = Path(os.environ.get('TMPDIR') or '/tmp')
    for d in ('/ssd_scratch', '/scratch'):
        if os.access(d, os.W_OK):
            base = Path(d) / os.environ.get('USER', 'user')
            break
    scratch = base / f"synth_{os.environ.get('SLURM_JOB_ID', 'local')}_{a.etiology}_{os.getpid()}"
    wav_dir = scratch / 'synth' / a.etiology
    wav_dir.mkdir(parents=True, exist_ok=True)
    etiology = ETIOLOGIES[a.etiology]

    # references and sentence pool
    refs = read_rows(root / a.train_manifest, etiology, 3.0, 10.0)
    if (root / a.dev_manifest).exists():
        refs += read_rows(root / a.dev_manifest, etiology, 3.0, 10.0)
    refs = [r for r in refs if len(r['text'].split()) >= 6]
    by_spk = {}
    for r in refs:
        by_spk.setdefault(r['speaker'], []).append(r)
    speakers = sorted(by_spk)
    from sapc_text.text import normalize_hypothesis
    pool_path = next((q for q in (Path(a.text_pool), root / a.text_pool, Path('data') / a.text_pool) if q.exists()), None)
    if pool_path is None:
        raise SystemExit(f'text pool {a.text_pool} not found')
    pool = []
    for line in open(pool_path, encoding='utf-8'):
        raw = json.loads(line)['text'].strip()
        if re.search(r'\d', raw):   # "4:25 pm" / "$12" are read unpredictably by TTS: the label would not match the audio
            continue
        norm = normalize_hypothesis(raw)
        if norm:
            pool.append((len(norm), raw, norm))
    pool.sort()
    lens = np.array([x[0] for x in pool])
    # real duration distribution of this etiology (all training recordings, 1-25 s)
    real_durs = [float(r['duration']) for r in read_rows(root / a.train_manifest, etiology, 1.0, a.max_seconds)]
    print(json.dumps({'etiology': etiology, 'reference_clips': len(refs), 'reference_speakers': len(speakers), 'passages': len(pool),
                      'real_duration_p10_p50_p90': [round(float(np.percentile(real_durs, q)), 2) for q in (10, 50, 90)]}), flush=True)

    # TTS model
    from importlib.resources import files
    import torchaudio
    from f5_tts.model.backbones.dit import DiT
    from f5_tts.model.cfm import CFM
    from f5_tts.model.modules import MelSpec
    from f5_tts.model.utils import convert_char_to_pinyin, get_tokenizer
    from vocos import Vocos
    vocab, vsize = get_tokenizer(str(files('f5_tts').joinpath('infer/examples/vocab.txt')), 'custom')
    model = CFM(transformer=DiT(**ARCH, text_num_embeds=vsize, mel_dim=100),
                mel_spec_kwargs=dict(n_fft=1024, hop_length=HOP, win_length=1024, n_mel_channels=100, target_sample_rate=SR, mel_spec_type='vocos'),
                vocab_char_map=vocab)
    sd = torch.load(a.model_file, map_location='cpu', weights_only=False)['ema_model_state_dict']
    sd = {k.replace('ema_model.', ''): v.float() for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(json.dumps({'tts_missing': [m for m in missing if not m.startswith('mel_spec.')][:5], 'tts_unexpected': unexpected[:5]}), flush=True)
    model = model.to(dev).eval()
    voc = Vocos.from_pretrained('charactr/vocos-mel-24khz').to(dev).eval()
    mel_fn = MelSpec(target_sample_rate=SR, mel_spec_type='vocos')

    # generation
    clips, gen_s = [], 0.0
    target_s = a.hours * 3600 * 1.6        # generate ~60% extra: the filter removes some
    i = 0
    while gen_s < target_s and (not a.max_clips or i < a.max_clips):
        spk = speakers[rng.randrange(len(speakers))]
        r = by_spk[spk][rng.randrange(len(by_spk[spk]))]
        target_d = real_durs[rng.randrange(len(real_durs))]
        rate = len(normalize_hypothesis(r['text'])) / max(r['duration'], 0.5)        # chars per second of this speaker
        want = target_d * rate
        lo, hi = np.searchsorted(lens, 0.85 * want), np.searchsorted(lens, 1.15 * want)
        if hi <= lo:
            continue
        _, text, norm_text = pool[rng.randrange(lo, hi)]
        wav, sr = sf.read(str(root / r['audio']), dtype='float32')
        wav = torch.from_numpy(np.asarray(wav).reshape(-1) if wav.ndim == 1 else wav.mean(axis=1))
        wav = torchaudio.functional.resample(wav, sr, SR)
        ref_mel = mel_fn(wav.unsqueeze(0)).permute(0, 2, 1).to(dev)            # (1, frames, 100)
        ref_text = r['text'].rstrip('.') + '. '
        ref_len = ref_mel.shape[1]
        gen_len = int(target_d * SR / HOP)                                           # the drawn real duration
        gen_len = min(gen_len, int(a.max_seconds * SR / HOP))
        with torch.inference_mode():
            gen, _ = model.sample(cond=ref_mel, text=convert_char_to_pinyin([ref_text + text]), duration=ref_len + gen_len,
                                  steps=a.steps, cfg_strength=2.0, sway_sampling_coef=-1.0, seed=a.seed * 1_000_003 + i)
            audio = voc.decode(gen[:, ref_len:].permute(0, 2, 1).float()).squeeze().cpu()
        audio16 = torchaudio.functional.resample(audio, SR, 16000).numpy()
        cid = f'synth_{a.etiology}_{a.seed}_{i:06d}'
        path = wav_dir / f'{cid}.flac'
        sf.write(str(path), audio16, 16000, format='FLAC')
        dur = len(audio16) / 16000
        clips.append({'id': cid, 'path': path, 'duration': round(dur, 3), 'text': norm_text, 'tts_text': text, 'target_s': round(target_d, 2),
                      'speaker': f'synth_{a.etiology}_{spk}',
                      'ref_id': Path(r['audio']).stem, 'ref_split': r['split']})
        gen_s += dur
        i += 1
        if i % 50 == 0:
            print(json.dumps({'generated': i, 'hours': round(gen_s / 3600, 2), 'elapsed_min': round((time.time() - t0) / 60, 1)}), flush=True)
    del model, voc
    torch.cuda.empty_cache() if dev == 'cuda' else None

    # ASR filter
    from nemo.collections.asr.models import ASRModel
    from pilots.decoding import set_decoding
    from sapc_text.text import best_reference_errors
    asr_path = a.asr_model
    if asr_path.startswith('hf:'):
        from pilots import hf_store
        local = scratch / 'asr.nemo'
        if not hf_store.download(asr_path[3:], str(local)):
            raise SystemExit(f'{asr_path} not found')
        asr_path = str(local)
    asr = ASRModel.restore_from(asr_path, map_location='cpu').to(dev).eval()
    asr.preprocessor.featurizer.dither = 0.0
    from pilots.p1_adapt import safe_decoding
    safe_decoding(asr)
    set_decoding(asr, 'rnnt', asr.cfg.decoding)
    asr.encoder.set_default_att_context_size([70, 6])
    with torch.inference_mode():
        hyps = asr.transcribe([str(c['path']) for c in clips], batch_size=16, verbose=False)
    kept, kept_s, wers = [], 0.0, []
    for c, h in zip(clips, hyps):
        hyp = normalize_hypothesis(h.text if hasattr(h, 'text') else str(h))
        ref = normalize_hypothesis(c['text'])
        e, n = best_reference_errors(hyp, [ref])
        w = 100 * e / max(n, 1)
        wers.append(w)
        if w <= a.max_wer and kept_s < a.hours * 3600:
            kept.append({**c, 'asr_wer': round(w, 1)})
            kept_s += c['duration']
    kd = [c['duration'] for c in kept] or [0]
    dist = {'real_p10_p50_p90': [round(float(np.percentile(real_durs, q)), 2) for q in (10, 50, 90)],
            'kept_p10_p50_p90': [round(float(np.percentile(kd, q)), 2) for q in (10, 50, 90)]}
    print(json.dumps({'generated': len(clips), 'kept': len(kept), 'kept_hours': round(kept_s / 3600, 2),
                      'asr_wer_median': round(float(np.median(wers)), 1) if wers else None, **dist}), flush=True)

    # outputs: one tar shard + manifest on /home2 (small), per-clip ASR WER in results
    # written under names the stage_train globs (shards/*.tar, *.jsonl) do not match, then renamed: a training job
    # staging at the same moment never unpacks a half-written shard
    shard = data / 'shards' / f'synth_{a.etiology}_000.tar'
    part = shard.with_name(shard.name + '.part')
    with tarfile.open(part, 'w') as tf:
        for c in kept:
            tf.add(str(c['path']), arcname=f'synth/{a.etiology}/{c["id"]}.flac')
    man = data / f'synth_{a.etiology}.jsonl'
    man_part = man.with_name(man.name + '.part')
    with man_part.open('w') as f:
        for c in kept:
            f.write(json.dumps({'audio_filepath': f'synth/{a.etiology}/{c["id"]}.flac', 'duration': c['duration'], 'text': c['text'],
                                'id': c['id'], 'speaker': c['speaker'], 'etiology': etiology, 'source': 'f5tts_synthetic',
                                'ref_id': c['ref_id'], 'ref_split': c['ref_split']}) + '\n')
    os.replace(part, shard)
    os.replace(man_part, man)
    with (out / 'clips.jsonl').open('w') as f:
        for c, w in zip(clips, wers):
            f.write(json.dumps({'id': c['id'], 'duration': c['duration'], 'target_s': c['target_s'], 'asr_wer': round(w, 1),
                                'ref_split': c['ref_split'], 'tts_text': c['tts_text']}) + '\n')
    (out / 'summary.json').write_text(json.dumps({'args': vars(a), 'generated': len(clips), 'kept': len(kept), **dist,
                                                  'kept_hours': round(kept_s / 3600, 2), 'shard': str(shard),
                                                  'minutes': round((time.time() - t0) / 60, 1)}, indent=1))
    if a.delete_model:
        Path(a.model_file).unlink(missing_ok=True)
    import shutil
    shutil.rmtree(scratch, ignore_errors=True)
    print('P1U_DONE', flush=True)


if __name__ == '__main__':
    main()
