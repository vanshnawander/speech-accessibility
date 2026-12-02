"""P1t: fine-tune F5-TTS (F5TTS_v1_Base, 336M) on the dysarthric speech of ONE etiology.

One model per disorder (CP, DS, stroke, ALS, PD), from the public F5TTS_v1_Base checkpoint, on the
SAPC Train audio of that etiology plus a speaker-balanced Dev subset (data/tts_dev_subset.jsonl).
Named p1* so slurm/pilot.sbatch stages the training audio (and the Dev subset shard) on node-local disk.

Privacy / evaluation rules (user decisions, 2026-11-25):
  - the models can imitate SAP participants' voices: the exported weights stay on Ada (results/p1t_*)
    and the desktop data drive; they are never uploaded to Hugging Face;
  - Dev speakers are in the TTS training data, so synthetic speech for ASR training must use only Train
    speakers as reference voices and sentences that are not Dev transcripts (Dev WER stays honest).

Training loop: our own (not f5_tts.Trainer: no wandb/accelerate, no 5 GB optimizer checkpoints).
fp32 (GTX 1080 Ti has no bf16), activation checkpointing, frame-budget batches, AdamW + linear warmup
and decay, EMA of the weights; batches that run out of GPU memory are skipped (p1_adapt.is_oom).
Every --val-every updates: flow-matching loss on a fixed held-out batch set with a fixed seed.
At the end: EMA weights saved in fp16 in F5's checkpoint layout (results/p1t_<job>/f5tts_<etiology>.pt,
loadable with f5_tts.infer.utils_infer.load_checkpoint, use_ema=True) and a few samples
(Train-speaker reference voice + new sentences) in results/p1t_<job>/samples/.

    sbatch slurm/pilot.sbatch p1t_f5tts --etiology cp --max-hours 20
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ETIOLOGIES = {'cp': 'Cerebral Palsy', 'ds': 'Down Syndrome', 'stroke': 'Stroke', 'als': 'ALS',
              'pd': "Parkinson's Disease"}
SR = 24000
HOP = 256
ARCH = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, text_mask_padding=True, qk_norm=None,
            conv_layers=4, pe_attn_head=None, attn_backend='torch', attn_mask_enabled=False)
SAMPLE_TEXTS = ['please turn on the kitchen lights and set a timer for ten minutes',
                'i would like to order a large pizza with mushrooms and extra cheese',
                'the weather today is sunny with a light breeze in the afternoon']


def is_oom(exc):
    """CUDA OOM in any disguise (cuFFT reports allocation failure as CUFFT_INTERNAL_ERROR); same rule as p1_adapt."""
    return isinstance(exc, torch.OutOfMemoryError) or (isinstance(exc, RuntimeError) and any(
        s in str(exc) for s in ('out of memory', 'CUFFT_INTERNAL_ERROR', 'CUBLAS_STATUS_ALLOC_FAILED', 'CUDNN_STATUS_ALLOC_FAILED')))


def read_rows(path, etiology, min_dur, max_dur):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('etiology') != etiology or not (min_dur <= float(r['duration']) <= max_dur):
                continue
            text = (r.get('refs') or [r.get('text', '')])[0].strip()
            if text:
                rows.append({'audio': r['audio_filepath'], 'duration': float(r['duration']), 'text': text,
                             'speaker': r.get('speaker', ''), 'split': r.get('split', 'train')})
    return rows


class MelData(torch.utils.data.Dataset):
    def __init__(self, rows, root):
        self.rows, self.root, self.mel = rows, Path(root), None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torchaudio
        from f5_tts.model.modules import MelSpec
        if self.mel is None:
            self.mel = MelSpec(target_sample_rate=SR, mel_spec_type='vocos')
        r = self.rows[i]
        wav, sr = sf.read(str(self.root / r['audio']), dtype='float32')
        wav = torch.from_numpy(np.asarray(wav).reshape(-1) if wav.ndim == 1 else wav.mean(axis=1))
        wav = torchaudio.functional.resample(wav, sr, SR)
        mel = self.mel(wav.unsqueeze(0)).squeeze(0).T          # (frames, 100)
        return {'mel': mel, 'text': r['text']}


def collate(items):
    lens = torch.tensor([x['mel'].shape[0] for x in items])
    mel = torch.zeros(len(items), int(lens.max()), items[0]['mel'].shape[1])
    for k, x in enumerate(items):
        mel[k, :x['mel'].shape[0]] = x['mel']
    return mel, lens, [x['text'] for x in items]


def frame_batches(rows, batch_frames, max_samples, seed):
    """Duration-sorted (with jitter) batches under a mel-frame budget, shuffled."""
    rng = random.Random(seed)
    order = sorted(range(len(rows)), key=lambda i: rows[i]['duration'] * (1 + 0.1 * rng.random()))
    batches, cur, cur_max = [], [], 0
    for i in order:
        f = int(rows[i]['duration'] * SR / HOP) + 1
        if cur and (max(cur_max, f) * (len(cur) + 1) > batch_frames or len(cur) >= max_samples):
            batches.append(cur)
            cur, cur_max = [], 0
        cur.append(i)
        cur_max = max(cur_max, f)
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--etiology', required=True, choices=sorted(ETIOLOGIES))
    p.add_argument('--train-manifest', default='train_v4_flac.jsonl')
    p.add_argument('--dev-manifest', default='tts_dev_subset.jsonl')
    p.add_argument('--min-dur', type=float, default=1.0)
    p.add_argument('--max-dur', type=float, default=20.0)
    p.add_argument('--batch-frames', type=int, default=3200)
    p.add_argument('--max-samples', type=int, default=32)
    p.add_argument('--grad-accum', type=int, default=2)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--warmup', type=int, default=1000)
    p.add_argument('--max-updates', type=int, default=40000)
    p.add_argument('--max-hours', type=float, default=20.0)
    p.add_argument('--ema-decay', type=float, default=0.999)
    p.add_argument('--val-every', type=int, default=1000)
    p.add_argument('--val-batches', type=int, default=20)
    p.add_argument('--no-checkpoint-activations', action='store_true')
    p.add_argument('--limit', type=int, default=0, help='smoke test: use only the first N rows')
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--base-repo', default='SWivid/F5-TTS')
    p.add_argument('--base-file', default='F5TTS_v1_Base/model_1250000.safetensors')
    p.add_argument('--out', default=os.path.join('results', 'p1t_' + os.environ.get('SLURM_JOB_ID', 'local')))
    a = p.parse_args()
    t_start = time.time()
    out = Path(a.out)
    (out / 'samples').mkdir(parents=True, exist_ok=True)
    root = Path(os.environ.get('DATA_ROOT', 'data'))
    # always a private subdirectory: the rmtree at the end must never remove $TMPDIR itself
    base = Path(os.environ.get('TMPDIR') or '/tmp')
    for d in ('/ssd_scratch', '/scratch'):
        if os.access(d, os.W_OK):
            base = Path(d) / os.environ.get('USER', 'user')
            break
    scratch = base / f"f5_{os.environ.get('SLURM_JOB_ID', 'local')}_{os.getpid()}"
    scratch.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    random.seed(0)

    from importlib.resources import files
    from f5_tts.model.backbones.dit import DiT
    from f5_tts.model.cfm import CFM
    from f5_tts.model.utils import convert_char_to_pinyin, get_tokenizer
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    etiology = ETIOLOGIES[a.etiology]
    train = read_rows(root / a.train_manifest, etiology, a.min_dur, a.max_dur)
    dev = read_rows(root / a.dev_manifest, etiology, a.min_dur, a.max_dur) if (root / a.dev_manifest).exists() else []
    rows = train + dev
    if a.limit:
        rows, train = rows[:a.limit], train[:a.limit]
    # Held-out validation: 1% of Train speakers (whole speakers), never trained on.
    spk = sorted({r['speaker'] for r in train})
    rng = random.Random(1)
    val_spk = set(rng.sample(spk, max(1, len(spk) // 100)))
    val = [r for r in rows if r['speaker'] in val_spk]
    fit = [r for r in rows if r['speaker'] not in val_spk]
    info = {'etiology': etiology, 'train_rows': len(train), 'dev_rows': len(dev), 'fit_rows': len(fit),
            'fit_hours': round(sum(r['duration'] for r in fit) / 3600, 1), 'val_rows': len(val),
            'val_speakers': len(val_spk)}
    print(json.dumps(info), flush=True)

    vocab_char_map, vocab_size = get_tokenizer(str(files('f5_tts').joinpath('infer/examples/vocab.txt')), 'custom')
    model = CFM(transformer=DiT(**ARCH, checkpoint_activations=not a.no_checkpoint_activations,
                                text_num_embeds=vocab_size, mel_dim=100),
                mel_spec_kwargs=dict(n_fft=1024, hop_length=HOP, win_length=1024, n_mel_channels=100,
                                     target_sample_rate=SR, mel_spec_type='vocos'),
                vocab_char_map=vocab_char_map)
    ck = hf_hub_download(a.base_repo, a.base_file, local_dir=str(scratch / 'base'))
    sd = {k.replace('ema_model.', ''): v for k, v in load_file(ck).items() if k not in ('initted', 'step')}
    sd = {k: v for k, v in sd.items() if not k.startswith('mel_spec.')}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(json.dumps({'base': a.base_file, 'missing': [m for m in missing if not m.startswith('mel_spec.')][:10],
                      'unexpected': unexpected[:10], 'params_M': round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}), flush=True)
    dev_ = 'cuda' if torch.cuda.is_available() else 'cpu'   # cpu: local smoke test only
    model = model.to(dev_)
    ema = {k: v.detach().clone().float() for k, v in model.state_dict().items() if v.is_floating_point()}
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda u: min(1.0, (u + 1) / a.warmup) * max(0.05, 1 - u / max(a.max_updates, 1)))

    def loader(rs, seed, shuffle_workers=a.num_workers):
        return torch.utils.data.DataLoader(MelData(rs, root), batch_sampler=frame_batches(rs, a.batch_frames, a.max_samples, seed),
                                           collate_fn=collate, num_workers=shuffle_workers, persistent_workers=False,
                                           prefetch_factor=4 if shuffle_workers else None)

    val_batches = list(frame_batches(val, a.batch_frames, a.max_samples, 123))[:a.val_batches]
    val_data = MelData(val, root)

    def tokens(texts):
        return convert_char_to_pinyin(texts)

    def val_loss():
        model.eval()
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state() if dev_ == 'cuda' else None
        torch.manual_seed(1234)
        tot, n = 0.0, 0
        with torch.no_grad():
            for b in val_batches:
                mel, lens, texts = collate([val_data[i] for i in b])
                try:
                    loss, _, _ = model(mel.to(dev_), text=tokens(texts), lens=lens.to(dev_))
                except RuntimeError as exc:
                    if not is_oom(exc):
                        raise
                    torch.cuda.empty_cache()
                    continue
                tot += float(loss)
                n += 1
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state)
        model.train()
        return round(tot / max(n, 1), 4)

    curve = (out / 'curve.jsonl').open('a')
    rec = {'update': 0, 'val_loss': val_loss()}
    print(json.dumps(rec), flush=True)
    curve.write(json.dumps(rec) + '\n')
    curve.flush()
    model.train()
    update, micro, skipped, epoch, run_loss = 0, 0, 0, 0, []
    done = False
    while not done:
        for mel, lens, texts in loader(fit, seed=epoch):
            try:
                loss, _, _ = model(mel.to(dev_), text=tokens(texts), lens=lens.to(dev_))
                (loss / a.grad_accum).backward()
                run_loss.append(float(loss))
            except RuntimeError as exc:
                if not is_oom(exc):
                    raise
                skipped += 1
                opt.zero_grad(set_to_none=True)
                micro = 0
                torch.cuda.empty_cache()
                seen = skipped + len(run_loss) + 100 * (update // 100)
                if skipped >= 50 and skipped > 0.5 * seen:
                    raise SystemExit(f'{skipped} of ~{seen} batches ran out of GPU memory: lower --batch-frames')
                continue
            micro += 1
            if micro % a.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            update += 1
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if k in ema:
                        ema[k].mul_(a.ema_decay).add_(v.float(), alpha=1 - a.ema_decay)
            hours = (time.time() - t_start) / 3600
            if update % 100 == 0:
                print(json.dumps({'update': update, 'epoch': epoch, 'loss': round(sum(run_loss) / len(run_loss), 4),
                                  'lr': sched.get_last_lr()[0], 'hours': round(hours, 2), 'oom_skipped': skipped,
                                  'max_mem_gb': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev_ == 'cuda' else 0}), flush=True)
                run_loss = []
            if update % a.val_every == 0:
                rec = {'update': update, 'val_loss': val_loss(), 'hours': round(hours, 2)}
                print(json.dumps(rec), flush=True)
                curve.write(json.dumps(rec) + '\n')
                curve.flush()
            if update >= a.max_updates or hours >= a.max_hours:
                done = True
                break
        epoch += 1

    # Final: EMA weights (fp16, F5 checkpoint layout) + a few samples with a Train-speaker reference voice.
    with torch.no_grad():
        model.load_state_dict({**model.state_dict(), **{k: v.to(model.state_dict()[k].dtype) for k, v in ema.items()}})
    model.eval()
    rec = {'update': update, 'val_loss_ema': val_loss(), 'hours': round((time.time() - t_start) / 3600, 2)}
    print(json.dumps(rec), flush=True)
    curve.write(json.dumps(rec) + '\n')
    curve.close()
    path = out / f'f5tts_{a.etiology}.pt'
    torch.save({'ema_model_state_dict': {f'ema_model.{k}': v.half().cpu() for k, v in model.state_dict().items()
                                         if not k.startswith('mel_spec.')},
                'info': {**info, 'updates': update, 'base': a.base_file, 'arch': ARCH}}, str(path))
    print(json.dumps({'saved': str(path), 'size_gb': round(path.stat().st_size / 2 ** 30, 2)}), flush=True)
    try:
        from vocos import Vocos
        voc = Vocos.from_pretrained('charactr/vocos-mel-24khz').to(dev_).eval()
        refs = [r for r in train if r['speaker'] not in val_spk and 3.0 <= r['duration'] <= 8.0 and len(r['text'].split()) >= 6][:2]
        mel_ref = MelData(refs, root)
        for j, r in enumerate(refs):
            ref = mel_ref[j]['mel'].unsqueeze(0).to(dev_)
            for s, txt in enumerate(SAMPLE_TEXTS):
                full = r['text'] + ' ' + txt
                dur = int(ref.shape[1] * len(full.encode()) / max(len(r['text'].encode()), 1))
                gen, _ = model.sample(cond=ref, text=tokens([full]), duration=dur, steps=32, cfg_strength=2.0,
                                      sway_sampling_coef=-1.0, seed=s)
                wav = voc.decode(gen[:, ref.shape[1]:].permute(0, 2, 1).float()).squeeze().cpu().numpy()
                sf.write(str(out / 'samples' / f'{a.etiology}_ref{j}_s{s}.wav'), wav, SR)
        print(json.dumps({'samples': len(refs) * len(SAMPLE_TEXTS)}), flush=True)
    except Exception as exc:  # noqa: BLE001 - samples are a sanity check, not the product
        print(json.dumps({'sample_error': f'{type(exc).__name__}: {exc}'[:300]}), flush=True)
    (out / 'summary.json').write_text(json.dumps({'args': vars(a), **info, 'updates': update, 'oom_skipped': skipped,
                                                  'model_file': str(path), 'finished': True}, indent=1))
    import shutil
    shutil.rmtree(scratch, ignore_errors=True)
    print('P1T_DONE', flush=True)


if __name__ == '__main__':
    main()
