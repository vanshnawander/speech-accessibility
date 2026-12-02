"""P1: short adaptation of the streaming FastConformer under a chosen streaming design.

Fine-tunes NVIDIA's cache-aware FastConformer (hybrid CTC + RNN-T) on a SAPC2 Train
subset, then scores Dev-N with streaming-equivalent masked inference, exactly as P0.

Knobs that define the design being tested:
  --train-contexts "L,R;L,R"  attention contexts sampled during training (multi-lookahead
                              training when several are given)
  --ctc-weight w              hybrid loss (1-w)*RNNT + w*CTC; w=1 trains a CTC-only model
  --eval-grid                 contexts scored after training (P0 syntax)

Writes results/<run>/{summary.json, train_log.jsonl, configs/*.jsonl, model.nemo (optional)}.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch

from pilots.p0_context_sweep import MODEL, FRAME_MS, as_texts, grid, read_rows, streaming_pass
from pilots.scoring import by_group, score


class TorchaudioRNNTLoss(torch.nn.Module):
    """Drop-in for NeMo's numba RNN-T loss, which numba 0.68 cannot compile.

    Takes raw joint logits (B, T, U+1, V) like NeMo's warprnnt_numba loss. Reduction matches NeMo's
    mean_batch: per-utterance summed loss, averaged over the batch.

    delay_penalty (lambda > 0): the delay-penalised transducer of Kang et al. (2022), exactly as k2
    applies it (k2/python/k2/rnnt_loss.py): the log-probability of every NON-BLANK symbol at frame t
    gets lambda * ((T_b - 1) / 2 - t), centred on each utterance's own length T_b. Early emissions are
    rewarded and late ones penalised, which shortens the emission delay that dominates our
    first-token latency. NeMo's numba loss would have applied FastEmit (lambda 0.005 in the base
    config); torchaudio has no FastEmit, so without this term nothing rewarded early emission.
    With lambda = 0 the loss is unchanged (torchaudio's fused log-softmax path).
    """

    def __init__(self, blank, delay_penalty=0.0):
        super().__init__()
        self.blank = blank
        self.delay_penalty = float(delay_penalty)
        self.reduction = 'mean_batch'

    def forward(self, log_probs, targets, input_lengths, target_lengths):
        import torchaudio.functional as AF

        max_t = int(input_lengths.max())
        max_u = int(target_lengths.max())
        logits = log_probs[:, :max_t, : max_u + 1].float()
        fused = True
        if self.delay_penalty > 0.0:
            logp = torch.log_softmax(logits, dim=-1)
            t = torch.arange(max_t, device=logp.device, dtype=logp.dtype).view(1, max_t)
            centre = ((input_lengths.to(logp.dtype) - 1) / 2).view(-1, 1)
            pen = (self.delay_penalty * (centre - t)).view(-1, max_t, 1, 1)       # (B, T, 1, 1)
            nonblank = torch.ones(logp.shape[-1], device=logp.device, dtype=logp.dtype)
            nonblank[self.blank] = 0.0
            logits = logp + pen * nonblank                                        # blank untouched
            fused = False
        # NeMo's fused joint (fuse_loss_wer, used by the large model) sets reduction=None, collects
        # per-utterance losses per sub-batch, then calls reduce(); otherwise return the batch mean.
        return AF.rnnt_loss(
            logits=logits.contiguous(),
            targets=targets[:, :max_u].int().contiguous(),
            logit_lengths=input_lengths.int(), target_lengths=target_lengths.int(),
            blank=self.blank, reduction='none' if self.reduction is None else 'mean',
            fused_log_softmax=fused,
        )

    def reduce(self, losses, target_lengths):
        if isinstance(losses, (list, tuple)):
            losses = torch.cat(list(losses), 0)
        return losses.mean()  # mean_batch, as in forward()


def use_torchaudio_rnnt_loss(model, delay_penalty=0.0):
    loss = TorchaudioRNNTLoss(blank=model.joint.num_classes_with_blank - 1, delay_penalty=delay_penalty)
    model.loss = loss
    if getattr(model.joint, 'fuse_loss_wer', False) and hasattr(model.joint, 'set_loss'):
        model.joint.set_loss(loss)
    return loss.blank


# Short names for the sampling groups: the five SAPC etiologies, and 'typical' for everything else
# (LibriSpeech and other rows without an etiology).
GROUP_KEYS = {'ALS': 'als', 'Cerebral Palsy': 'cp', 'Down Syndrome': 'ds', "Parkinson's Disease": 'pd',
              'Stroke': 'stroke'}


def group_sources(mix_path, shares, augment=None):
    """Split a mix manifest into one manifest per group and return NeMo/Lhotse `input_cfg` entries
    whose sampling weights give each group its target share of audio HOURS.

    Lhotse's mux draws the next utterance from source g with probability w_g, so the hours share is
    proportional to w_g * mean_duration_g; hence w_g = share_g / mean_duration_g.
    """
    rows = [json.loads(line) for line in open(mix_path, encoding='utf-8') if line.strip()]
    by = {}
    for r in rows:
        by.setdefault(r.get('group', 'typical'), []).append(r)
    unknown = set(shares) - set(by)
    missing = set(by) - set(shares)
    if unknown or missing:
        raise SystemExit(f'--group-shares must name exactly the groups in the mix: unknown {sorted(unknown)}, '
                         f'missing {sorted(missing)}')
    total_h = sum(r['duration'] for r in rows) / 3600
    total_share = sum(shares.values())
    cfg, stats = [], {}
    for g, rs in sorted(by.items()):
        hours = sum(r['duration'] for r in rs) / 3600
        mean_dur = hours * 3600 / len(rs)
        path = str(mix_path).replace('.jsonl', f'_{g}.jsonl')
        with open(path, 'w', encoding='utf-8') as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        target = shares[g] / total_share
        if augment and g in augment[0]:
            from pilots import group_augment
            cfg.append(group_augment.entry(path, target / mean_dur, augment[1]))
        else:
            cfg.append({'type': 'nemo', 'manifest_filepath': path, 'weight': target / mean_dur})
        stats[g] = {'hours': round(hours, 1), 'natural_share_pct': round(100 * hours / total_h, 1),
                    'target_share_pct': round(100 * target, 1),
                    'oversampling': round(target / (hours / total_h), 2), 'mean_seconds': round(mean_dur, 2),
                    'waveform_aug': bool(augment and g in augment[0])}
    norm = sum(c['weight'] for c in cfg)
    for c in cfg:
        c['weight'] = c['weight'] / norm
    return cfg, stats


def build_mix(manifests, hours, root, out_name, max_duration=20.0, max_skip_pct=1.0):
    """Combine manifests (SHA-256 order within each) up to the given hours apiece.

    Rows outside 0.5 s .. max_duration are skipped; the skipped hours are reported, and the build
    stops if they exceed max_skip_pct of a source (a hard-coded 20 s cap here silently removed
    113 h of long clips from two runs before 2026-11-11).

    Written next to the audio root so NeMo resolves relative audio paths correctly.
    Returns (path, per-source stats).
    """
    import hashlib

    rows, stats = [], []
    for manifest, h in zip(manifests, hours):
        src = [json.loads(line) for line in open(Path(root) / manifest, encoding='utf-8') if line.strip()]
        src.sort(key=lambda r: hashlib.sha256(r['id'].encode()).digest())
        budget, used, n, skipped = h * 3600 if h > 0 else float('inf'), 0.0, 0, 0.0
        for r in src:
            if used >= budget:
                break
            if not 0.5 <= r['duration'] <= max_duration:
                skipped += r['duration']
                continue
            rows.append({'audio_filepath': r['audio_filepath'], 'duration': r['duration'], 'text': r['text'],
                         # synthetic speech (pilots/p1u_synth_gen.py) is its own group, so --group-shares sets its weight
                         'group': 'synth' if r.get('source') == 'f5tts_synthetic' else GROUP_KEYS.get(r.get('etiology'), 'typical')})
            used += r['duration']
            n += 1
        stats.append({'manifest': manifest, 'rows': n, 'hours': round(used / 3600, 2),
                      'skipped_by_duration_hours': round(skipped / 3600, 2)})
        if skipped > max_skip_pct / 100 * max(used + skipped, 1):
            raise SystemExit(f'{manifest}: {skipped / 3600:.1f} h outside 0.5-{max_duration} s would be skipped '
                             f'(> {max_skip_pct}%); raise --max-duration or pass --max-skip-pct')
    path = Path(root) / out_name
    with path.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    return str(path), stats


def resolve_best(job_ids, head='rnnt', left=70, right=6):
    """'90502,90503' -> 'hf:results/p1_<id>/model.nemo' of the finished run with the lowest Dev-1000
    WER at (head, left, right) for the weights it saved. Lets queued follow-ups continue from
    whichever arm won, decided when they start rather than when they were queued."""
    best = None
    for job in job_ids.split(','):
        path = Path('results') / f'p1_{job.strip()}' / 'summary.json'
        if not path.exists():
            continue
        s = json.loads(path.read_text())
        if not s.get('finished') or not s.get('saved_weights'):
            continue
        if s.get('args', {}).get('mamba_mixer'):  # needs mamba_mixer.load_converted, not restore_from
            continue
        tag = 'ema' if s['saved_weights'] == 'ema' else 'after'
        for r in s.get('results', []):
            if (r.get('tag'), r.get('head'), r.get('left_frames'), r.get('right_frames')) == (tag, head, left, right):
                if best is None or r['wer'] < best[1]:
                    best = (job.strip(), r['wer'])
    if best is None:
        raise SystemExit(f'best:{job_ids}: no finished run with a saved model')
    print(json.dumps({'base_model_best_of': job_ids, 'chosen': best[0], 'dev1000_wer': best[1]}), flush=True)
    local = Path('results') / f'p1_{best[0]}' / 'model.nemo'   # written when the HF upload failed
    if local.exists():
        return str(local)
    return f'hf:results/p1_{best[0]}/model.nemo'


def detach_inference_tensors(module):
    """Replace tensors created under torch.inference_mode() with normal copies.

    NeMo's transcribe() runs in inference mode; if it meets a clip longer than any seen so far the
    encoder rebuilds its positional-encoding buffer there, and training afterwards fails with
    "Inference tensors cannot be saved for backward" (job 81162). Call this outside inference mode
    after any evaluation that is followed by more training. Returns the number of tensors replaced.
    """
    n = 0
    for m in module.modules():
        for k, b in list(m._buffers.items()):
            if b is not None and b.is_inference():
                m._buffers[k] = b.clone()
                n += 1
        for k, v in list(vars(m).items()):
            if isinstance(v, torch.Tensor) and v.is_inference():
                setattr(m, k, v.clone())
                n += 1
    return n


def parse_contexts(spec):
    return [[int(a), int(b)] for a, b in (part.split(',') for part in spec.split(';'))]


def safe_decoding(model):
    """Disable NeMo's CUDA-graph greedy RNN-T decoder in the model config and rebuild decoding.

    On our GTX 1080 Ti nodes the CUDA-graph greedy_batch decoder intermittently raises
    "CUDA error: an illegal memory access" in rnnt_utils.batched_hyps_to_hypotheses (jobs 97993/97994
    crashed 25 steps after a periodic evaluation, in the training-batch WER decode; p2_eval_sets
    already avoided it for long evaluations). Writing the flag into model.cfg.decoding makes every
    later change_decoding_strategy() (evaluate(), parity, transcribe) and every saved model use the
    plain loop decoder; greedy results are identical.
    """
    from omegaconf import open_dict
    with open_dict(model.cfg):
        if 'greedy' in model.cfg.decoding:
            model.cfg.decoding.greedy.use_cuda_graph_decoder = False
    from pilots.decoding import set_decoding
    set_decoding(model, 'rnnt', model.cfg.decoding)


_ALLOC_FAILURES = ('out of memory', 'CUFFT_INTERNAL_ERROR', 'CUBLAS_STATUS_ALLOC_FAILED', 'CUDNN_STATUS_ALLOC_FAILED')


def is_oom(exc):
    """CUDA out-of-memory in any of its disguises. cuFFT (the mel STFT) reports a failed workspace
    allocation as 'cuFFT error: CUFFT_INTERNAL_ERROR' (RuntimeError), not OutOfMemoryError: the nemotron
    0.6B pilot (99983, 10.15 of 10.9 GB in use) crashed on it instead of skipping the batch."""
    return isinstance(exc, torch.OutOfMemoryError) or (
        isinstance(exc, RuntimeError) and any(s in str(exc) for s in _ALLOC_FAILURES))


def transcribe_safe(model, paths, batch_size):
    """model.transcribe, halving the batch on CUDA OOM (down to 1).

    After training, the optimizer state and caching allocator still hold GPU memory; a larger model
    (nemotron 0.6B, job 99611) then ran out of memory in the final Dev-1000 evaluation and lost the
    finished run. Retrying with a smaller batch costs time, not the run."""
    import gc
    bs = max(1, int(batch_size))
    while True:
        try:
            with torch.inference_mode():
                return as_texts(model.transcribe(paths, batch_size=bs, verbose=False))
        except RuntimeError as exc:   # OutOfMemoryError is a RuntimeError
            if bs == 1 or not is_oom(exc):
                raise
            bs = max(1, bs // 2)
            gc.collect()
            torch.cuda.empty_cache()
            print(json.dumps({'eval_oom_retry_batch_size': bs}), flush=True)


def evaluate(model, rows, paths, heads, eval_grid, batch_size, out, tag):
    results = []
    from pilots.decoding import heads_of, set_decoding
    for head in heads_of(model, heads):
        set_decoding(model, head)
        for left, right in grid(eval_grid):
            model.encoder.set_default_att_context_size([left, right])
            hyps = transcribe_safe(model, paths, batch_size)
            metrics, per_row = score(rows, hyps)
            rec = {'tag': tag, 'head': head, 'left_frames': left, 'right_frames': right,
                   'chunk_ms': (right + 1) * FRAME_MS, **{k: round(v, 2) for k, v in metrics.items()},
                   'wer_by_etiology': by_group(per_row),
                   'cer_by_etiology': by_group(per_row, errors='char_errors', total='chars')}
            results.append(rec)
            print(json.dumps(rec), flush=True)
            with (out / 'configs' / f'{tag}_{head}_L{left}_R{right}.jsonl').open('w', encoding='utf-8') as f:
                for r in per_row:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train-manifest', default=os.path.join(os.environ.get('DATA_ROOT', 'data'), 'train_100h_flac.jsonl'))
    p.add_argument('--mix', default=None,
                   help='"manifest:hours,manifest:hours" relative to --audio-root, e.g. '
                        '"train_100h.jsonl:50,libri_train_clean_100.jsonl:50"; overrides --train-manifest')
    p.add_argument('--dev-manifest', default=os.path.join(os.environ.get('DATA_ROOT', 'data'), 'dev1000.jsonl'))
    p.add_argument('--audio-root', default=os.environ.get('DATA_ROOT', 'data'))
    p.add_argument('--dev-limit', type=int, default=0)
    p.add_argument('--base-model', default=MODEL,
                   help='pretrained starting point, e.g. nvidia/stt_en_fastconformer_hybrid_large_streaming_multi (114M)')
    p.add_argument('--max-duration', type=float, default=20.0, help='drop training clips longer than this (s)')
    p.add_argument('--add-digit-tokens', action='store_true',
                   help='append 0-9 to the tokenizer (pilots/vocab_digits.py) so references with digits can be trained on')
    p.add_argument('--batch-duration', type=float, default=0,
                   help='if > 0: Lhotse duration-bucketed batches holding this many seconds of audio '
                        '(replaces --batch-size; must be >= --max-duration so long clips fit)')
    p.add_argument('--group-shares', default=None,
                   help='with --mix and --batch-duration: target share of training audio hours per group, e.g. '
                        '"cp:28,ds:24,als:14,stroke:12,pd:12,typical:10" (groups: als cp ds pd stroke typical). '
                        'Sampling is weighted so harder etiologies are seen more often')
    p.add_argument('--group-augment', default='',
                   help='waveform augmentation for these groups only (pilots/group_augment.py), e.g. "cp,ds" or '
                        '"cp,ds;speed=0.9,1.1;tempo=0.85,1.15;orig=0.4"; needs --group-shares')
    p.add_argument('--perturb-speed', action='store_true',
                   help='Lhotse 3-way speed perturbation (0.9x / 1.0x / 1.1x) on the fly; needs --batch-duration')
    p.add_argument('--max-skip-pct', type=float, default=1.0,
                   help='--mix fails if more than this share of a source lies outside 0.5 s .. --max-duration')
    p.add_argument('--max-unk-pct', type=float, default=0.0,
                   help='fail if more than this share of training targets tokenizes to <unk>')
    p.add_argument('--ema-decay', type=float, default=0.0,
                   help='if > 0: keep an exponential moving average of the weights (e.g. 0.9995), stored in the '
                        'resume checkpoint; the final job evaluates raw and EMA weights and saves the better')
    p.add_argument('--eval-every-steps', type=int, default=0,
                   help='if > 0: during training, score Dev (RNN-T, first trained context; raw and EMA weights) every '
                        'N optimizer steps and append to <out>/curve.jsonl, with per-etiology WER')
    p.add_argument('--checkpoint-minutes', type=float, default=0,
                   help='if > 0 (needs --run-dir): save a resume checkpoint this often; with --hf-store it is uploaded '
                        'in a background thread, so a node failure costs at most this much training')
    p.add_argument('--num-workers', type=int, default=8, help='training dataloader workers')
    p.add_argument('--test-oom-at', default='',
                   help='testing aid: comma-separated micro-batch indices at which a simulated out-of-memory '
                        'error is raised, alternately in the forward and the backward pass')
    p.add_argument('--hf-store', action='store_true',
                   help='keep resume checkpoints and model.nemo in the private HF repo (pilots/hf_store.py); '
                        'local copies are deleted after a verified upload')
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--accumulate', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--warmup', type=int, default=200)
    p.add_argument('--ctc-weight', type=float, default=0.3)
    p.add_argument('--spec-aug-scale', type=float, default=1.0,
                   help='scale the number of SpecAugment time/frequency masks (0 = off), RELATIVE TO THE BASE MODEL\'S SAVED '
                        'CONFIG: a base already trained at 0.5 scaled by 0.5 gives 0.25 of the original. The v2 model '
                        'underfits CP/DS training speakers (P1f), so lighter regularization is tested')
    p.add_argument('--dropout', type=float, default=-1.0,
                   help='set every encoder dropout probability to this value (-1 = keep the model\'s 0.1)')
    p.add_argument('--train-contexts', default='70,0;70,1')
    p.add_argument('--eval-grid', default='70:0,1;16:0;4:0')
    p.add_argument('--heads', default='ctc,rnnt')
    p.add_argument('--precision', default='auto', help="auto (native bf16 on sm_80+, else fp32), 16-mixed, bf16-mixed, 32")
    p.add_argument('--max-train-minutes', type=float, default=130,
                   help='stop training after this long so evaluation fits in the job limit')
    p.add_argument('--parity-n', type=int, default=40, help='utterances for the true-streaming check')
    p.add_argument('--rnnt-loss', default='torchaudio', choices=['torchaudio', 'nemo'],
                   help="torchaudio's CUDA RNN-T loss (default; NeMo's numba kernel fails with numba 0.68)")
    p.add_argument('--eval-before', action='store_true')
    p.add_argument('--save-model', action='store_true')
    p.add_argument('--mamba-mixer', action='store_true',
                   help='replace every self-attention with a chunked SSM mixer initialised from it (pilots/mamba_mixer.py)')
    p.add_argument('--mamba-align-steps', type=int, default=0,
                   help='with --mamba-mixer on a fresh run: first train only the mixers to reproduce the '
                        'attention outputs of the base model (layer-local), then fine-tune end to end')
    p.add_argument('--mamba-align-lr', type=float, default=1e-3)
    p.add_argument('--phone-ctc-layer', type=int, default=-1,
                   help='>= 0: auxiliary phoneme CTC on this encoder layer (training only, pilots/phone_ctc.py)')
    p.add_argument('--phone-ctc-weight', type=float, default=0.2)
    p.add_argument('--phone-lexicon', default='data/phone_lexicon.json')
    p.add_argument('--spec-aug-masks', default='',
                   help='absolute SpecAugment "freq_masks,time_masks" (overrides --spec-aug-scale)')
    p.add_argument('--optim-name', default='adamw', choices=['adamw', 'adafactor'],
                   help='adafactor: tiny optimizer state, for the 0.6B model on 11 GB GPUs')
    p.add_argument('--freeze-layers', type=int, default=0,
                   help='freeze subsampling + the lowest N encoder layers (memory for large models)')
    p.add_argument('--delay-penalty', type=float, default=0.0,
                   help='delay-penalised RNN-T (Kang et al. 2022, k2 formula): reward early non-blank emissions; '
                        'k2 recipes use ~0.001-0.01')
    p.add_argument('--grow-layers', default='',
                   help='comma list of 0-based encoder layer indices to duplicate (depth up-scaling, '
                        'pilots/grow_layers.py), e.g. "2,4,6,8,10,12,14" for 17 -> 24 layers')
    p.add_argument('--run-dir', default=None,
                   help='persistent dir shared by the jobs of one long run: each job resumes from '
                        '<run-dir>/last.ckpt and saves it again when its time budget ends')
    p.add_argument('--out', default=os.path.join('results', 'p1_' + os.environ.get('SLURM_JOB_ID', 'local')))
    args = p.parse_args()

    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')  # less fragmentation with long clips
    import lightning.pytorch as pl
    from omegaconf import OmegaConf, open_dict
    from nemo.collections.asr.models import ASRModel

    out = Path(args.out)
    (out / 'configs').mkdir(parents=True, exist_ok=True)
    (out / 'args.json').write_text(json.dumps(vars(args), indent=1))
    rows = read_rows(args.dev_manifest, args.dev_limit)
    paths = [str(Path(args.audio_root) / r['audio_filepath']) for r in rows]
    heads = args.heads.split(',')

    if args.precision == 'auto':
        # torch.cuda.is_bf16_supported() also counts *emulated* bf16, so it is True on Ada's
        # pre-Ampere GPUs (2080 Ti sm_75, 1080 Ti sm_61). Native bf16 needs sm_80+. Pascal fp16
        # is a small fraction of fp32 speed, so pre-Ampere uses fp32. All P1 arms up to job
        # 60107 ran emulated bf16-mixed; pass --precision bf16-mixed to stay matched with them.
        major, _ = torch.cuda.get_device_capability()
        args.precision = 'bf16-mixed' if major >= 8 else '32'
    # Large artefacts (resume checkpoint, model.nemo) live on node-local scratch when --hf-store is on,
    # so they never count against the /home2 quota; otherwise next to the results.
    big = (Path(os.environ.get('DATA_ROOT', '.')) / 'artifacts') if args.hf_store else None
    if big is not None:
        big.mkdir(parents=True, exist_ok=True)
    args.base_model_spec = args.base_model  # the spec as queued (hf:/best:/HF id); base_model becomes a staged local path
    if args.base_model.startswith('best:'):
        args.base_model = resolve_best(args.base_model[5:])
    if args.base_model.startswith('hf:'):
        from pilots import hf_store
        local_base = (big or out) / 'base.nemo'
        if not hf_store.download(args.base_model[3:], str(local_base)):
            raise SystemExit(f'{args.base_model} not found in the HF repo')
        args.base_model = str(local_base)
    if not args.base_model.endswith('.nemo') and '/' in args.base_model and not os.path.exists(args.base_model):
        # Hugging Face model id (e.g. nvidia/nemotron-speech-streaming-en-0.6b, 2.4 GB): download the .nemo to
        # node-local scratch, never into HF_HOME on the 50 GB /home2 quota.
        from huggingface_hub import HfApi, hf_hub_download
        nemo_files = [f for f in HfApi().list_repo_files(args.base_model) if f.endswith('.nemo')]
        if nemo_files:
            args.base_model = hf_hub_download(args.base_model, nemo_files[0], local_dir=str((big or out) / 'base_hf'))
    model = (ASRModel.restore_from(args.base_model) if args.base_model.endswith('.nemo')
             else ASRModel.from_pretrained(args.base_model))
    if args.add_digit_tokens:
        from pilots.vocab_digits import add_digit_tokens
        add_digit_tokens(model, out / 'tokenizer_digits')
        print(json.dumps({'digit_tokens': True, 'vocab': model.tokenizer.vocab_size,
                          'grown': getattr(model, '_digit_tokens_grown', [])}), flush=True)
    model.preprocessor.featurizer.pad_to = 0
    safe_decoding(model)
    if args.grow_layers and len(model.encoder.layers) == model.cfg.encoder.get('n_layers', 0) and not getattr(model, '_grown', False):
        from pilots.grow_layers import grow
        grow(model, [int(x) for x in args.grow_layers.split(',') if x.strip()])
        model._grown = True
    if args.mamba_mixer:
        from pilots import mamba_mixer
        mamba_mixer.convert(model)
    results = []
    if args.eval_before:
        model = model.cuda().eval()
        model.preprocessor.featurizer.dither = 0.0
        results += evaluate(model, rows, paths, heads, args.eval_grid, args.batch_size, out, 'before')

    mix_stats = None
    if args.mix:
        parts = [item.rsplit(':', 1) for item in args.mix.split(',')]
        args.train_manifest, mix_stats = build_mix([m for m, _ in parts], [float(h) for _, h in parts],
                                                   args.audio_root, f"mix_{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl",
                                                   max_duration=args.max_duration, max_skip_pct=args.max_skip_pct)
        print(json.dumps({'mix': mix_stats}), flush=True)
    if args.spec_aug_masks:
        # Absolute SpecAugment mask counts "freq,time" (independent of the base model's saved config).
        fm, tm = (int(x) for x in args.spec_aug_masks.split(','))
        sa = model.cfg.spec_augment
        with open_dict(model.cfg):
            sa.freq_masks, sa.time_masks = fm, tm
        model.spec_augmentation = (ASRModel.from_config_dict(sa) if fm + tm > 0 else None)
        print(json.dumps({'spec_augment_absolute': {'freq_masks': fm, 'time_masks': tm}}), flush=True)
    elif args.spec_aug_scale != 1.0:
        sa = model.cfg.spec_augment
        with open_dict(model.cfg):
            sa.freq_masks = int(round(sa.freq_masks * args.spec_aug_scale))
            sa.time_masks = int(round(sa.time_masks * args.spec_aug_scale))
        model.spec_augmentation = (ASRModel.from_config_dict(sa) if sa.freq_masks + sa.time_masks > 0 else None)
        print(json.dumps({'spec_augment': {'freq_masks': sa.freq_masks, 'time_masks': sa.time_masks}}), flush=True)
    if args.dropout >= 0:
        n_drop = 0
        for m in model.encoder.modules():
            if isinstance(m, torch.nn.Dropout):
                m.p = args.dropout
                n_drop += 1
        with open_dict(model.cfg):
            for k in ('dropout', 'dropout_pre_encoder', 'dropout_att'):
                model.cfg.encoder[k] = args.dropout
        print(json.dumps({'encoder_dropout': args.dropout, 'modules': n_drop}), flush=True)
    contexts = parse_contexts(args.train_contexts)
    from pilots.decoding import is_hybrid
    with open_dict(model.cfg):
        if is_hybrid(model):
            model.cfg.aux_ctc.ctc_loss_weight = args.ctc_weight
        model.cfg.encoder.att_context_size = contexts
        model.cfg.encoder.att_context_probs = [1.0 / len(contexts)] * len(contexts)
    # Multi-lookahead training samples one context per step from this list.
    model.encoder.att_context_size_all = contexts
    model.encoder.att_context_probs = [1.0 / len(contexts)] * len(contexts)
    model.encoder.set_default_att_context_size(contexts[0])
    if is_hybrid(model):
        model.ctc_loss_weight = args.ctc_weight
    if args.rnnt_loss == 'torchaudio':
        print(json.dumps({'rnnt_loss': 'torchaudio', 'delay_penalty': args.delay_penalty,
                          'blank': use_torchaudio_rnnt_loss(model, args.delay_penalty)}), flush=True)

    train_cfg = {
        'manifest_filepath': args.train_manifest, 'sample_rate': 16000, 'batch_size': args.batch_size,
        'shuffle': True, 'num_workers': args.num_workers, 'pin_memory': True, 'max_duration': args.max_duration, 'min_duration': 0.5,
        'trim_silence': False, 'use_start_end_token': False,
    }
    # Guard: every target must be representable by the tokenizer. A silent <unk> (or a filter
    # that removed whole categories of speech) cost 144 h of number utterances before 2026-11-10.
    unk_id = model.tokenizer.tokenizer.unk_id()
    targets = [json.loads(line)['text'] for line in open(args.train_manifest, encoding='utf-8') if line.strip()]
    n_unk = sum(unk_id in model.tokenizer.text_to_ids(x) for x in targets)
    coverage = {'train_rows': len(targets), 'rows_with_unk': n_unk,
                'rows_with_digits': sum(any(c.isdigit() for c in x) for x in targets)}
    print(json.dumps({'tokenizer_coverage': coverage}), flush=True)
    if 100 * n_unk / max(len(targets), 1) > args.max_unk_pct:
        raise SystemExit(f'{n_unk} of {len(targets)} training targets contain <unk>; add tokens '
                         f'(--add-digit-tokens) or fix the manifest')
    if args.batch_duration > 0:
        if args.batch_duration < args.max_duration:
            raise SystemExit('--batch-duration must be >= --max-duration')
        train_cfg.pop('batch_size')
        train_cfg.update({'use_lhotse': True, 'batch_duration': args.batch_duration, 'use_bucketing': True,
                          'num_buckets': 30, 'shuffle_buffer_size': 10000,
                          # A new shuffle for every job: the sampler position is not restored on resume,
                          # so a fixed seed would make each chained job replay the same batches.
                          'seed': int(os.environ.get('SLURM_JOB_ID') or time.time()) % (2 ** 31)})
        if args.perturb_speed:
            train_cfg['perturb_speed'] = True
        if args.group_shares:
            shares = {k.strip(): float(v) for k, v in (item.split(':') for item in args.group_shares.split(','))}
            augment = None
            if args.group_augment:
                from pilots import group_augment
                augment = group_augment.parse(args.group_augment)
                print(json.dumps({'group_augment': {'groups': augment[0], **{**group_augment.DEFAULT, **augment[1]}}}), flush=True)
            input_cfg, group_stats = group_sources(args.train_manifest, shares, augment)
            train_cfg.pop('manifest_filepath')
            train_cfg['input_cfg'] = input_cfg
            print(json.dumps({'group_sampling': group_stats}), flush=True)
    elif args.group_shares or args.perturb_speed:
        raise SystemExit('--group-shares and --perturb-speed need --batch-duration (Lhotse dataloader)')
    model.setup_training_data(OmegaConf.create(train_cfg))
    if args.freeze_layers > 0:
        # Freeze subsampling and the lowest N encoder layers: no gradients or optimizer state for them, and
        # their activations are not kept for backward (memory for the 0.6B model on 11 GB GPUs).
        frozen = [model.encoder.pre_encode] + list(model.encoder.layers[:args.freeze_layers])
        for mod in frozen:
            for prm in mod.parameters():
                prm.requires_grad_(False)
        print(json.dumps({'frozen_encoder_layers': args.freeze_layers,
                          'trainable_params_m': round(sum(q.numel() for q in model.parameters() if q.requires_grad) / 1e6, 1)}), flush=True)
    optim = {
        'name': 'adamw', 'lr': args.lr, 'betas': [0.9, 0.98], 'weight_decay': 1e-3,
        'sched': {'name': 'CosineAnnealing', 'warmup_steps': args.warmup, 'min_lr': args.lr * 0.05,
                  'max_steps': args.steps},
    }
    if args.phone_ctc_layer >= 0:
        from pilots import phone_ctc
        phone_ctc.attach(model, args.phone_lexicon, args.phone_ctc_layer, args.phone_ctc_weight)
    if args.optim_name == 'adafactor':
        # Factored second moments, no first moment: optimizer state is ~0.1% of AdamW's (0.6B model on 11 GB).
        optim = {'name': 'adafactor', 'lr': args.lr, 'beta1': None, 'relative_step': False, 'scale_parameter': False,
                 'warmup_init': False, 'weight_decay': 1e-3, 'sched': optim['sched']}
    print(json.dumps({'optimizer': optim['name'], 'lr': args.lr}), flush=True)
    model.setup_optimization(OmegaConf.create(optim))

    class LogLosses(pl.Callback):
        def __init__(self):
            self.t0 = time.time()
            self.f = (out / 'train_log.jsonl').open('a', encoding='utf-8')

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            step = trainer.global_step
            if step % 25 == 0 and trainer.lightning_module is not None:
                metrics = {k: float(v) for k, v in trainer.callback_metrics.items()
                           if isinstance(v, torch.Tensor) and v.numel() == 1}
                rec = {'step': step, 'elapsed_s': round(time.time() - self.t0, 1), **metrics,
                       'max_mem_gb': round(torch.cuda.max_memory_allocated() / 2**30, 2)}
                self.f.write(json.dumps(rec) + '\n')
                self.f.flush()
                print(json.dumps(rec), flush=True)

    class TestOOM(pl.Callback):
        """Testing aid: raise an out-of-memory error at step SAPC_TEST_OOM_STEP."""

        def on_train_batch_end(self, trainer, *a):
            if trainer.global_step == int(os.environ['SAPC_TEST_OOM_STEP']):
                raise torch.OutOfMemoryError('simulated for testing')

    class StopAfter(pl.Callback):
        # Not Lightning's max_time: its Timer state is stored in checkpoints, so a resumed job
        # would inherit the previous job's elapsed time and stop at once.
        def __init__(self, minutes):
            self.deadline = time.time() + minutes * 60

        def on_train_batch_end(self, trainer, *args):
            if time.time() > self.deadline:
                trainer.should_stop = True

    class EMA(pl.Callback):
        """Exponential moving average of trainable weights, updated after every optimizer step.
        Its state travels in the Lightning checkpoint, so a chained run keeps one continuous average."""

        def __init__(self, decay):
            self.decay, self.shadow, self.updates, self.loaded = decay, None, 0, None

        def params(self, module):
            return [p for p in module.parameters() if p.requires_grad]

        def on_before_zero_grad(self, trainer, module, optimizer):
            ps = self.params(module)
            with torch.no_grad():
                if self.shadow is None:
                    self.shadow = ([s.to(ps[0].device) for s in self.loaded] if self.loaded is not None
                                   else [p.detach().clone() for p in ps])
                    self.loaded = None
                    return
                self.updates += 1
                d = min(self.decay, (1 + self.updates) / (10 + self.updates))  # warm up the average
                for s, q in zip(self.shadow, ps):
                    s.mul_(d).add_(q.detach(), alpha=1 - d)

        def state_dict(self):
            return {'shadow': [s.cpu() for s in self.shadow] if self.shadow is not None else None,
                    'updates': self.updates}

        def load_state_dict(self, state):
            self.loaded, self.updates = state.get('shadow'), state.get('updates', 0)

        def swap(self, module):
            """Exchange live weights and the average (call twice to restore)."""
            if self.shadow is None:
                return False
            with torch.no_grad():
                for s, q in zip(self.shadow, self.params(module)):
                    tmp = q.detach().clone()
                    q.copy_(s.to(q.device))
                    s.copy_(tmp.to(s.device))
            return True

    ema = EMA(args.ema_decay) if args.ema_decay > 0 else None

    class PeriodicEval(pl.Callback):
        """Learning curve while training: Dev WER per etiology for raw and EMA weights."""

        def __init__(self, every):
            self.every, self.last = every, -1

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            step = trainer.global_step
            if step == 0 or step % self.every or step == self.last:
                return
            self.last = step
            grid = f'{contexts[0][0]}:{contexts[0][1]}'
            recs = []
            try:
                module.eval()
                torch.cuda.empty_cache()
                recs += evaluate(module, rows, paths, ['rnnt'], grid, args.batch_size, out, f'step{step}')
                if ema is not None and ema.swap(module):
                    recs += evaluate(module, rows, paths, ['rnnt'], grid, args.batch_size, out, f'step{step}_ema')
                    ema.swap(module)
            except Exception as exc:  # noqa: BLE001 - a failed curve point must not stop training
                print(json.dumps({'periodic_eval_error': f'{type(exc).__name__}: {exc}'[:300]}), flush=True)
            finally:
                module.train()
                fixed = detach_inference_tensors(module)
                if fixed:
                    print(json.dumps({'inference_tensors_replaced': fixed, 'step': step}), flush=True)
                torch.cuda.empty_cache()
            with (out / 'curve.jsonl').open('a', encoding='utf-8') as f:
                for r in recs:
                    f.write(json.dumps({'step': step, 'elapsed_min': round((time.time() - t_start) / 60, 1), **r}) + '\n')

    class Snapshot(pl.Callback):
        """Periodic resume checkpoint; uploaded off the training thread when --hf-store is on."""

        def __init__(self, minutes):
            self.interval, self.t, self.thread = minutes * 60, time.time(), None

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            if time.time() - self.t < self.interval or (self.thread is not None and self.thread.is_alive()):
                return
            self.t = time.time()
            d = big if big is not None else Path(args.run_dir)
            tmp, final = d / 'snap.ckpt.partial', d / 'snap.ckpt'
            trainer.save_checkpoint(str(tmp))
            tmp.replace(final)
            step = trainer.global_step
            if not args.hf_store:
                final.replace(Path(args.run_dir) / 'last.ckpt')
                print(json.dumps({'snapshot_step': step, 'where': 'run_dir'}), flush=True)
                return

            def up():
                from pilots import hf_store
                try:
                    ok = hf_store.upload(final, f'{args.run_dir}/last.ckpt')
                except Exception as exc:  # noqa: BLE001
                    ok = f'{type(exc).__name__}: {exc}'[:200]
                print(json.dumps({'snapshot_step': step, 'hf_upload': ok,
                                  'upload_min': round((time.time() - self.t) / 60, 1)}), flush=True)

            import threading
            self.thread = threading.Thread(target=up, daemon=True)
            self.thread.start()

    t_start = time.time()
    callbacks = [LogLosses(), StopAfter(args.max_train_minutes)] + ([ema] if ema else [])
    if args.eval_every_steps > 0:
        callbacks.append(PeriodicEval(args.eval_every_steps))
    if args.checkpoint_minutes > 0 and args.run_dir:
        callbacks.append(Snapshot(args.checkpoint_minutes))
    if os.environ.get('SAPC_TEST_OOM_STEP'):
        callbacks.append(TestOOM())
    trainer = pl.Trainer(
        devices=1, accelerator='gpu', max_steps=args.steps, precision=args.precision,
        accumulate_grad_batches=args.accumulate, gradient_clip_val=1.0, logger=False,
        enable_checkpointing=False, enable_progress_bar=False, limit_val_batches=0,
        num_sanity_val_steps=0, callbacks=callbacks,
    )
    model.set_trainer(trainer)
    ckpt = None
    if args.run_dir:
        Path(args.run_dir).mkdir(parents=True, exist_ok=True)
        last = Path(args.run_dir) / 'last.ckpt'   # only present if an earlier upload failed (fallback copy)
        if args.hf_store and not last.exists():
            from pilots import hf_store
            last = big / 'last.ckpt'
            print(json.dumps({'hf_resume_download': hf_store.download(f'{args.run_dir}/last.ckpt', str(last))}), flush=True)
        ckpt = str(last) if last.exists() else None
        print(json.dumps({'resume_from': ckpt}), flush=True)
    # A rare oversized batch (long clip with a long transcript) can exceed an 11 GB GPU in the RNN-T
    # loss. Skip that one batch and keep training: handing over to a new job instead cost two arms
    # more than an hour of idle GPU each while a checkpoint uploaded (jobs 81202 / 81203).
    import gc
    skipped = {'forward': 0, 'backward': 0, 'micro_batches': 0}
    simulate = sorted(int(x) for x in args.test_oom_at.split(',') if x.strip())
    orig_training_step, orig_backward = model.training_step, model.backward

    def release(where):
        skipped[where] += 1
        gc.collect()
        torch.cuda.empty_cache()
        print(json.dumps({'oom_skipped_batch': where, 'step': trainer.global_step, 'total': dict(skipped)}), flush=True)

    def safe_training_step(batch, batch_idx=0):  # Lightning passes the index only to a parameter named batch_idx
        skipped['micro_batches'] += 1
        try:
            if simulate and skipped['micro_batches'] == simulate[0] and len(simulate) % 2 == 0:
                simulate.pop(0)
                raise torch.OutOfMemoryError('simulated (forward)')
            return orig_training_step(batch, batch_idx)
        except RuntimeError as exc:
            if not is_oom(exc):
                raise
        release('forward')
        return None  # Lightning skips a batch whose training_step returns None

    def safe_backward(loss, *a, **k):
        try:
            if simulate and skipped['micro_batches'] == simulate[0]:
                simulate.pop(0)
                raise torch.OutOfMemoryError('simulated (backward)')
            return orig_backward(loss, *a, **k)
        except RuntimeError as exc:
            if not is_oom(exc):
                raise
        # The failed backward may have written partial gradients: drop this step's accumulated gradient.
        for q in model.parameters():
            q.grad = None
        release('backward')

    model.training_step, model.backward = safe_training_step, safe_backward
    if args.mamba_mixer and ckpt is None and args.mamba_align_steps > 0:
        from pilots import mamba_mixer
        teacher = ASRModel.restore_from(args.base_model, map_location='cpu').cuda().eval()
        teacher.preprocessor.featurizer.pad_to = 0
        teacher.preprocessor.featurizer.dither = 0.0
        model.cuda()
        t_align = time.time()
        with (out / 'align_log.jsonl').open('a') as f_al:
            def al_log(rec):
                rec['elapsed_s'] = round(time.time() - t_align, 1)
                print(json.dumps(rec), flush=True)
                f_al.write(json.dumps(rec) + '\n')
                f_al.flush()
            mamba_mixer.align_mixers(model, teacher, model._train_dl, contexts, args.mamba_align_steps,
                                     lr=args.mamba_align_lr, log=al_log)
        del teacher
        torch.cuda.empty_cache()
        model.eval()
        model.preprocessor.featurizer.dither = 0.0
        results += evaluate(model, rows, paths, ['rnnt'], '70:1,6', args.batch_size, out, 'aligned')
        model.preprocessor.featurizer.dither = model.cfg.preprocessor.get('dither', 1e-5)
        model.train()
    t0 = time.time()
    oom = False
    try:
        trainer.fit(model, ckpt_path=ckpt)
    except torch.OutOfMemoryError as exc:
        # One oversized batch must not cost the whole job: keep the weights, save a checkpoint below
        # and let the chain continue (the next job shuffles differently).
        oom = True
        print(json.dumps({'oom_at_step': trainer.global_step, 'error': str(exc)[:200]}), flush=True)
        del exc
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    train_s = time.time() - t0
    finished = trainer.global_step >= args.steps and not oom
    if args.run_dir and not finished:
        # Only unfinished runs need a resume point; a finished run saves model.nemo instead
        # (a large-model checkpoint with optimizer state is ~1.3 GB of a 50 GB quota).
        ckpt_dir = big if big is not None else Path(args.run_dir)
        tmp = ckpt_dir / 'last.ckpt.partial'
        trainer.save_checkpoint(str(tmp))
        tmp.replace(ckpt_dir / 'last.ckpt')
        if args.hf_store:
            import shutil
            from pilots import hf_store
            try:
                ok = hf_store.upload(ckpt_dir / 'last.ckpt', f'{args.run_dir}/last.ckpt')
            except Exception as exc:  # noqa: BLE001 - never lose the checkpoint to a network error
                ok = False
                print(json.dumps({'hf_checkpoint_error': f'{type(exc).__name__}: {exc}'[:300]}), flush=True)
            if not ok:  # fall back to the persistent run dir so the chain can still resume
                shutil.copy2(ckpt_dir / 'last.ckpt', Path(args.run_dir) / 'last.ckpt')
            else:       # a stale fallback copy must not shadow the newer checkpoint on the Hub
                (Path(args.run_dir) / 'last.ckpt').unlink(missing_ok=True)
            print(json.dumps({'hf_checkpoint_upload': ok}), flush=True)
    if args.run_dir:
        with (Path(args.run_dir) / 'jobs.jsonl').open('a') as f:
            f.write(json.dumps({'job': os.environ.get('SLURM_JOB_ID'), 'resumed_from': ckpt, 'oom': oom,
                                'oom_skipped': dict(skipped),
                                'global_step': trainer.global_step, 'train_seconds': round(train_s, 1),
                                'finished': finished}) + '\n')

    model = model.cuda().eval()
    model.preprocessor.featurizer.dither = 0.0
    # Release training-only GPU memory (optimizer state lives in the trainer) before evaluating.
    import gc
    for opt in getattr(trainer, 'optimizers', []) or []:
        opt.state.clear()
    gc.collect()
    torch.cuda.empty_cache()
    if not finished:
        # Intermediate job of a long run: a quick learning-curve point, then stop.
        results += evaluate(model, rows, paths, ['rnnt'], '70:1', args.batch_size, out, f'step{trainer.global_step}')
        if ema is not None and ema.swap(model):
            results += evaluate(model, rows, paths, ['rnnt'], '70:1', args.batch_size, out, f'step{trainer.global_step}_ema')
            ema.swap(model)
        (out / 'summary.json').write_text(json.dumps({
            'args': vars(args), 'mix': mix_stats, 'train_seconds': round(train_s, 1), 'finished': False,
            'global_step': trainer.global_step, 'gpu': torch.cuda.get_device_name(0),
            'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'results': results}, indent=1))
        print('P1_PARTIAL', trainer.global_step, flush=True)
        # Exit code 75 tells slurm/pilot.sbatch (--chain=N) to submit the next job of this run.
        if os.environ.get('SAPC_CHAIN_LEFT', '0') not in ('', '0'):
            raise SystemExit(75)
        return
    results += evaluate(model, rows, paths, heads, args.eval_grid, args.batch_size, out, 'after')
    chosen = 'raw'
    if ema is not None and ema.swap(model):
        # Model now holds the averaged weights; keep them if they are at least as good on the
        # first trained context (RNN-T), otherwise swap the raw weights back.
        ema_results = evaluate(model, rows, paths, heads, args.eval_grid, args.batch_size, out, 'ema')
        results += ema_results

        def first_wer(rs, tag):
            return next(r['wer'] for r in rs if r['tag'] == tag and r['head'] == 'rnnt'
                        and [r['left_frames'], r['right_frames']] == list(contexts[0]))
        if first_wer(results, 'ema') <= first_wer(results, 'after'):
            chosen = 'ema'
        else:
            ema.swap(model)
        print(json.dumps({'saved_weights': chosen}), flush=True)
    # Offline masked inference disagreed with true streaming in P0, so every trained
    # context is also scored with real cache-aware streaming on a sample.
    parity = []
    from pilots.decoding import heads_of, set_decoding
    for head in heads_of(model, heads):
        set_decoding(model, head)
        for left, right in contexts:
            try:
                model.encoder.set_default_att_context_size([left, right])
                with torch.inference_mode():
                    offline = as_texts(model.transcribe(paths[:args.parity_n], batch_size=args.batch_size, verbose=False))
                streamed, chunk_ms = streaming_pass(model, paths[:args.parity_n], left, right, head)
                m_off, _ = score(rows[:args.parity_n], offline)
                m_str, _ = score(rows[:args.parity_n], streamed)
                parity.append({'head': head, 'left_frames': left, 'right_frames': right, 'n': len(streamed),
                               'identical': sum(a.strip() == b.strip() for a, b in zip(offline, streamed)),
                               'wer_offline_mask': round(m_off['wer'], 2), 'wer_streaming': round(m_str['wer'], 2),
                               'gpu_chunk_ms_p50': round(sorted(chunk_ms)[len(chunk_ms) // 2], 2)})
            except Exception as exc:  # diagnostic only
                parity.append({'head': head, 'left_frames': left, 'right_frames': right, 'error': str(exc)[:300]})
            print(json.dumps(parity[-1]), flush=True)
    summary = {'args': vars(args), 'mix': mix_stats, 'train_seconds': round(train_s, 1), 'finished': True,
               'global_step': trainer.global_step, 'gpu': torch.cuda.get_device_name(0),
               'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'results': results, 'streaming_parity': parity,
               'saved_weights': chosen, 'oom_skipped': dict(skipped)}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    if args.save_model:
        model_path = (big if big is not None else out) / 'model.nemo'
        if args.phone_ctc_layer >= 0:
            from pilots import phone_ctc
            phone_ctc.detach(model)
        model.save_to(str(model_path))
        if args.hf_store:
            import shutil
            from pilots import hf_store
            try:
                ok = hf_store.upload(model_path, f'{out}/model.nemo')
            except Exception as exc:  # noqa: BLE001
                ok = False
                print(json.dumps({'hf_model_error': f'{type(exc).__name__}: {exc}'[:300]}), flush=True)
            if not ok:
                shutil.copy2(model_path, out / 'model.nemo')
            print(json.dumps({'hf_model_upload': ok, 'path': f'{out}/model.nemo'}), flush=True)
    print('P1_DONE', flush=True)


if __name__ == '__main__':
    # On Ada the interpreter does not exit after a Lhotse training run: jobs 69655 (finished) and
    # 69841 (crashed) both sat until Slurm's time limit, which also blocks `pilot.sbatch --chain`.
    # So leave through os._exit once main() returns or raises, after flushing output.
    import sys
    import traceback
    code = 0
    try:
        main()
    except SystemExit as exc:
        if isinstance(exc.code, int):
            code = exc.code
        elif exc.code is not None:
            print(exc.code, file=sys.stderr)
            code = 1
    except BaseException:  # noqa: BLE001 - report, then exit non-zero
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
