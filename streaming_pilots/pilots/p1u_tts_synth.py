"""P1u: synthesise dysarthric training speech with a per-disorder F5-TTS model, filter it with ASR.

For one etiology:
  1. references: real recordings of that etiology (Train + Dev subset; the user allowed Dev voices),
     3-8 s, >= 6 words, at most --per-speaker per speaker;
  2. sentences: transcripts of the same etiology from OTHER recordings (4-20 words), never the
     reference's own text;
  3. F5-TTS (the model fine-tuned on that etiology, results of p1t_f5tts) continues the reference with
     the new sentence, in batches; duration = the reference speaker's own rate (frames per character);
  4. every clip is transcribed by the ASR model (--asr, greedy RNN-T, 560 ms) and kept only if its WER
     against the intended sentence is <= --max-wer (removes garbled audio and wrong labels);
  5. kept clips: 16 kHz FLAC packed into data/shards/synth_<etiology>_000.tar (paths synth/<etiology>/...)
     plus data/synth_<etiology>.jsonl (text = intended sentence, speaker = "synth_" + reference speaker).
Any ASR model trained on this data has seen Dev voices: label its Dev WER "Dev seen in training".
The TTS weights never leave Ada / the desktop.

    sbatch slurm/pilot.sbatch p1u_tts_synth --etiology cp --tts data/tts/f5tts_cp.pt --clips 2400
"""
import argparse
import json
import os
import random
import tarfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from pilots.p1t_f5tts import ARCH, ETIOLOGIES, HOP, SR, read_rows

ASR_DEFAULT = 'hf:results/p8b_99147/model.nemo'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--etiology', required=True, choices=sorted(ETIOLOGIES))
    p.add_argument('--tts', required=True, help='exported F5-TTS weights (f5tts_<etiology>.pt)')
    p.add_argument('--asr', default=ASR_DEFAULT)
    p.add_argument('--clips', type=int, default=2400, help='clips to generate (before filtering)')
    p.add_argument('--per-speaker', type=int, default=12, help='references per speaker')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--steps', type=int, default=16, help='flow-matching steps (NFE)')
    p.add_argument('--cfg', type=float, default=2.0)
    p.add_argument('--max-wer', type=float, default=25.0)
    p.add_argument('--max-hours', type=float, default=10.0)
    p.add_argument('--train-manifest', default='train_v4_flac.jsonl')
    p.add_argument('--dev-manifest', default='tts_dev_subset.jsonl')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default=os.path.join('results', 'p1u_' + os.environ.get('SLURM_JOB_ID', 'local')))
    a = p.parse_args()
    t0 = time.time()
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ.get('DATA_ROOT', 'data'))
    base = Path(os.environ.get('TMPDIR') or '/tmp')   # private subdirectory below: the final rmtree must not hit $TMPDIR
    for d in ('/ssd_scratch', '/scratch'):
        if os.access(d, os.W_OK):
            base = Path(d) / os.environ.get('USER', 'user')
            break
    work = base / f"synth_{os.environ.get('SLURM_JOB_ID', 'local')}_{os.getpid()}"
    clip_dir = work / 'synth' / a.etiology
    clip_dir.mkdir(parents=True, exist_ok=True)
    dev = 'cuda'

    # ---- references and sentences
    etiology = ETIOLOGIES[a.etiology]
    rows = read_rows(root / a.train_manifest, etiology, 1.0, 20.0)
    if (root / a.dev_manifest).exists():
        rows += read_rows(root / a.dev_manifest, etiology, 1.0, 20.0)
    by_spk = {}
    for r in rows:
        if 3.0 <= r['duration'] <= 8.0 and len(r['text'].split()) >= 6:
            by_spk.setdefault(r['speaker'], []).append(r)
    refs = []
    for spk, rs in sorted(by_spk.items()):
        rng.shuffle(rs)
        refs += rs[:a.per_speaker]
    rng.shuffle(refs)
    texts = sorted({r['text'] for r in rows if 4 <= len(r['text'].split()) <= 20})
    rng.shuffle(texts)
    jobs = []
    for i in range(a.clips):
        ref = refs[i % len(refs)]
        txt = texts[i % len(texts)]
        if txt == ref['text']:
            txt = texts[(i + 1) % len(texts)]
        jobs.append((ref, txt))
    print(json.dumps({'etiology': etiology, 'references': len(refs), 'speakers': len(by_spk), 'sentences': len(texts), 'clips': len(jobs)}), flush=True)

    # ---- TTS model
    from importlib.resources import files
    import torchaudio
    from f5_tts.model.backbones.dit import DiT
    from f5_tts.model.cfm import CFM
    from f5_tts.model.modules import MelSpec
    from f5_tts.model.utils import convert_char_to_pinyin, get_tokenizer
    from vocos import Vocos
    vocab, vsize = get_tokenizer(str(files('f5_tts').joinpath('infer/examples/vocab.txt')), 'custom')
    tts = CFM(transformer=DiT(**ARCH, text_num_embeds=vsize, mel_dim=100),
              mel_spec_kwargs=dict(n_fft=1024, hop_length=HOP, win_length=1024, n_mel_channels=100, target_sample_rate=SR, mel_spec_type='vocos'),
              vocab_char_map=vocab)
    ck = torch.load(a.tts, map_location='cpu', weights_only=True)
    sd = {k.replace('ema_model.', ''): v.float() for k, v in ck['ema_model_state_dict'].items()}
    missing, unexpected = tts.load_state_dict(sd, strict=False)
    print(json.dumps({'tts': a.tts, 'missing': [m for m in missing if not m.startswith('mel_spec.')][:5], 'unexpected': unexpected[:5]}), flush=True)
    tts = tts.to(dev).eval()
    voc = Vocos.from_pretrained('charactr/vocos-mel-24khz').to(dev).eval()
    mel = MelSpec(target_sample_rate=SR, mel_spec_type='vocos')

    def ref_mel(r):
        wav, sr = sf.read(str(root / r['audio']), dtype='float32')
        wav = torch.from_numpy(np.asarray(wav).reshape(-1) if wav.ndim == 1 else wav.mean(axis=1))
        wav = torchaudio.functional.resample(wav, sr, SR)
        return mel(wav.unsqueeze(0)).squeeze(0).T          # (frames, 100)

    made = []
    with torch.inference_mode():
        for b0 in range(0, len(jobs), a.batch):
            batch = jobs[b0:b0 + a.batch]
            mels = [ref_mel(r) for r, _ in batch]
            lens = torch.tensor([m.shape[0] for m in mels])
            cond = torch.zeros(len(mels), int(lens.max()), 100)
            for k, m in enumerate(mels):
                cond[k, :m.shape[0]] = m
            full, dur = [], []
            for (r, txt), n in zip(batch, lens.tolist()):
                ref_text = r['text'].strip() + '. '
                rate = n / max(len(ref_text.encode('utf-8')), 1)          # frames per byte of this speaker
                full.append(ref_text + txt)
                dur.append(int(n + rate * len(txt.encode('utf-8'))))
            gen, _ = tts.sample(cond=cond.to(dev), text=convert_char_to_pinyin(full), duration=torch.tensor(dur, device=dev),
                                lens=lens.to(dev), steps=a.steps, cfg_strength=a.cfg, sway_sampling_coef=-1.0)
            for k, ((r, txt), n, d) in enumerate(zip(batch, lens.tolist(), dur)):
                g = gen[k:k + 1, n:d].float()
                if g.shape[1] < 10:
                    continue
                wav = voc.decode(g.permute(0, 2, 1)).squeeze().cpu()
                wav16 = torchaudio.functional.resample(wav, SR, 16000).numpy()
                cid = f'synth_{a.etiology}_{b0 + k:06d}'
                path = clip_dir / f'{cid}.flac'
                sf.write(str(path), wav16, 16000, format='FLAC')
                made.append({'id': cid, 'path': path, 'text': txt, 'duration': round(len(wav16) / 16000, 3),
                             'speaker': 'synth_' + r['speaker'], 'ref_id': Path(r['audio']).stem, 'ref_split': r.get('split', 'train')})
            if (b0 // a.batch) % 25 == 0:
                print(json.dumps({'generated': len(made), 'of': len(jobs), 'minutes': round((time.time() - t0) / 60, 1)}), flush=True)
            if (time.time() - t0) / 3600 > a.max_hours:
                print(json.dumps({'stopped_at_time_limit': len(made)}), flush=True)
                break
    del tts, voc
    torch.cuda.empty_cache()

    # ---- ASR filter
    from nemo.collections.asr.models import ASRModel
    from pilots.decoding import set_decoding
    from sapc_text.text import best_reference_errors
    asr_path = a.asr
    if asr_path.startswith('hf:'):
        from pilots import hf_store
        local = work / 'asr.nemo'
        if not hf_store.download(asr_path[3:], str(local)):
            raise SystemExit(f'{asr_path} not found')
        asr_path = str(local)
    asr = ASRModel.restore_from(asr_path, map_location='cpu').to(dev).eval()
    asr.preprocessor.featurizer.dither = 0.0
    from pilots.p1_adapt import safe_decoding
    safe_decoding(asr)
    set_decoding(asr, 'rnnt')
    asr.encoder.set_default_att_context_size([70, 6])
    hyps = asr.transcribe([str(m['path']) for m in made], batch_size=16, verbose=False)
    kept, wers = [], []
    for m, h in zip(made, hyps):
        h = h.text if hasattr(h, 'text') else str(h)
        e, n = best_reference_errors(h, [m['text']])
        w = 100.0 * e / max(n, 1)
        wers.append(w)
        m['asr_wer'] = round(w, 1)
        if w <= a.max_wer:
            kept.append(m)
    hours = sum(m['duration'] for m in kept) / 3600
    summ = {'etiology': etiology, 'generated': len(made), 'kept': len(kept), 'kept_hours': round(hours, 2),
            'max_wer': a.max_wer, 'median_asr_wer': round(float(np.median(wers)), 1) if wers else None,
            'mean_asr_wer': round(float(np.mean(wers)), 1) if wers else None, 'minutes': round((time.time() - t0) / 60, 1)}
    print(json.dumps(summ), flush=True)

    # ---- package: shard + manifest under data/ (training stages data/shards/*.tar onto node-local disk)
    data = Path('data')
    shard = data / 'shards' / f'synth_{a.etiology}_000.tar'
    with tarfile.open(shard, 'w') as tf:
        for m in kept:
            tf.add(str(m['path']), arcname=f'synth/{a.etiology}/{m["path"].name}')
    with (data / f'synth_{a.etiology}.jsonl').open('w') as f:
        for m in kept:
            f.write(json.dumps({'audio_filepath': f'synth/{a.etiology}/{m["path"].name}', 'duration': m['duration'], 'text': m['text'],
                                'id': m['id'], 'speaker': m['speaker'], 'etiology': etiology, 'source': 'f5tts_synth',
                                'ref_id': m['ref_id'], 'ref_split': m['ref_split'], 'asr_wer': m['asr_wer']}) + '\n')
    # a few kept and rejected examples for listening
    (out / 'examples').mkdir(exist_ok=True)
    rej = [m for m in made if m['asr_wer'] > a.max_wer]
    for m in kept[:4] + rej[:4]:
        tag = 'kept' if m['asr_wer'] <= a.max_wer else 'rejected'
        os.system(f'cp "{m["path"]}" "{out / "examples" / (tag + "_" + m["path"].name)}"')
    (out / 'summary.json').write_text(json.dumps({'args': vars(a), **summ, 'shard': str(shard), 'shard_mb': round(shard.stat().st_size / 2 ** 20, 1),
                                                  'finished': True}, indent=1))
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    print('P1U_DONE', flush=True)


if __name__ == '__main__':
    main()
