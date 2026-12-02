"""P2: score one model on SAPC Dev and the typical-speech test sets at one streaming setting.

The model is NVIDIA's pretrained streaming FastConformer (default) or a .nemo saved by P1,
so base, SAPC-adapted, LibriSpeech-adapted and mixed models are compared on identical
sets with the same normalizer and scorer.

--sets "name=manifest.jsonl,..." (paths relative to --audio-root); missing manifests are
skipped and recorded, so the job still reports every set that exists.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch

from pilots.p0_context_sweep import MODEL, FRAME_MS, as_texts, read_rows
from pilots.scoring import by_group, score

DEFAULT_SETS = ('sapc_dev1000=dev1000.jsonl,libri_test_clean=libri_test_clean.jsonl,'
                'libri_test_other=libri_test_other.jsonl,voxpopuli=esb_voxpopuli_test.jsonl,'
                'ami=esb_ami_cleaned_test.jsonl,earnings22=esb_earnings22_test.jsonl,'
                'common_voice=esb_common_voice_test.jsonl')


def transcribe_bucketed(model, paths, durations, batch_seconds, cache):
    """Transcribe in duration-sorted batches holding at most batch_seconds of audio (one file
    minimum), so a 6 GB GPU handles 180 s recordings. Finished batches are appended to `cache`
    (jsonl of {"i", "text"}) and skipped on rerun."""
    done = {}
    if cache.exists():
        # A power loss can leave a torn last line or a run of NUL bytes (2026-12-01, c11): keep the
        # valid records, drop the rest, and rewrite the cache so new appends start on a clean line.
        bad = 0
        raw = cache.read_text(encoding='utf-8', errors='replace')
        for line in raw.split('\n'):
            line = line.strip('\x00').strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done[int(rec['i'])] = rec['text']
            except (ValueError, KeyError, TypeError):
                bad += 1
        if bad or '\x00' in raw:
            print(json.dumps({'cache_repaired': str(cache), 'kept': len(done), 'dropped_lines': bad}), flush=True)
            tmp = cache.with_name(cache.name + '.tmp')
            with tmp.open('w', encoding='utf-8') as f:
                for i, text in done.items():
                    f.write(json.dumps({'i': i, 'text': text}, ensure_ascii=False) + '\n')
            os.replace(tmp, cache)
    order = sorted((i for i in range(len(paths)) if i not in done), key=lambda i: durations[i])
    batches, cur, total = [], [], 0.0
    for i in order:
        if cur and total + durations[i] > batch_seconds:
            batches.append(cur)
            cur, total = [], 0.0
        cur.append(i)
        total += durations[i]
    if cur:
        batches.append(cur)
    with cache.open('a', encoding='utf-8') as f:
        for b in batches:
            with torch.inference_mode():
                texts = as_texts(model.transcribe([paths[i] for i in b], batch_size=len(b), verbose=False))
            for i, text in zip(b, texts):
                done[i] = text
                f.write(json.dumps({'i': i, 'text': text}, ensure_ascii=False) + '\n')
            f.flush()
            os.fsync(f.fileno())  # so a power loss keeps finished batches instead of NUL-filled blocks
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return [done[i] for i in range(len(paths))]


def apply_blank_penalty(model, penalty):
    """Greedy RNN-T still takes the argmax per step; this only lowers the blank score by `penalty`
    (logits or log-probs, either works for argmax), so the decoder emits a token when it is unsure."""
    joint = model.joint
    blank = joint.num_classes_with_blank - 1
    inner = joint.joint_after_projection

    def penalized(f, g):
        out = inner(f, g)
        out[..., blank] -= penalty
        return out
    joint.joint_after_projection = penalized


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=MODEL, help='HF model id or path to a P1 model.nemo')
    p.add_argument('--tag', default='base')
    p.add_argument('--sets', default=DEFAULT_SETS)
    p.add_argument('--audio-root', default=os.environ.get('EVAL_ROOT', 'data'))
    p.add_argument('--limit', type=int, default=2000, help='max rows per set (0 = all)')
    p.add_argument('--contexts', default='70,0', help='"L,R;L,R" streaming settings to score')
    p.add_argument('--heads', default='ctc,rnnt')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--batch-seconds', type=float, default=0,
                   help='if > 0, batch by total audio seconds instead of --batch-size (small GPUs, long files)')
    p.add_argument('--blank-penalty', type=float, default=0.0,
                   help='subtract this from the RNN-T blank score in greedy decoding (counters deletions)')
    p.add_argument('--out', default=os.path.join('results', 'p2_' + os.environ.get('SLURM_JOB_ID', 'local')))
    args = p.parse_args()

    from nemo.collections.asr.models import ASRModel

    out = Path(args.out)
    (out / 'configs').mkdir(parents=True, exist_ok=True)
    model_path = args.model
    mamba = model_path.startswith('mamba:')
    if mamba:
        model_path = model_path[len('mamba:'):]
    if model_path.startswith('best:'):
        from pilots.p1_adapt import resolve_best
        model_path = resolve_best(model_path[5:])
    if model_path.startswith('hf:'):
        from pilots import hf_store
        local = Path(os.environ.get('DATA_ROOT', 'data')) / 'artifacts' / f'eval_{os.environ.get("SLURM_JOB_ID", "local")}.nemo'
        local.parent.mkdir(parents=True, exist_ok=True)
        if not hf_store.download(model_path[3:], str(local)):
            raise SystemExit(f'{model_path} not found in the HF repo')
        model_path = str(local)
    (out / 'model_used.txt').write_text(model_path + '\n' + args.model + '\n')
    if mamba:
        from pilots.mamba_mixer import load_converted
        model = load_converted(model_path).eval()
    else:
        model = (ASRModel.restore_from(model_path) if model_path.endswith('.nemo')
                 else ASRModel.from_pretrained(model_path)).eval()
    if torch.cuda.is_available():
        model = model.cuda()
    else:
        torch.set_num_threads(int(os.environ.get("EVAL_THREADS", os.cpu_count() or 4)))
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    if args.blank_penalty:
        apply_blank_penalty(model, args.blank_penalty)
    contexts = [tuple(int(x) for x in c.split(',')) for c in args.contexts.split(';')]
    root = Path(args.audio_root)
    results, skipped = [], []
    for item in args.sets.split(','):
        name, manifest = item.split('=')
        path = root / manifest
        if not path.exists():
            skipped.append(name)
            continue
        rows = read_rows(path, args.limit)
        paths = [str(root / r['audio_filepath']) for r in rows]
        for (left, right), head in [(c, h) for c in contexts for h in args.heads.split(',')]:
            model.encoder.set_default_att_context_size([left, right])
            if head == 'rnnt':
                # NeMo falls back to PyTorch CUDA graphs for greedy RNN-T decoding; on the laptop GPU
                # long evaluations hung or hit cudaErrorIllegalAddress there, so evaluation decodes without graphs.
                import copy
                from omegaconf import open_dict
                dcfg = copy.deepcopy(model.cfg.decoding)
                with open_dict(dcfg):
                    dcfg.strategy = 'greedy_batch'
                    dcfg.greedy.use_cuda_graph_decoder = False
                from pilots.decoding import set_decoding
                set_decoding(model, 'rnnt', dcfg)
            else:
                from pilots.decoding import set_decoding
                set_decoding(model, head)
            t0 = time.perf_counter()
            if args.batch_seconds > 0:
                cache = out / 'configs' / f'{args.tag}_{name}_{head}_L{left}_R{right}.hyps.jsonl'
                hyps = transcribe_bucketed(model, paths, [r['duration'] for r in rows], args.batch_seconds, cache)
            else:
                with torch.inference_mode():
                    hyps = as_texts(model.transcribe(paths, batch_size=args.batch_size, verbose=False))
            metrics, per_row = score(rows, hyps)
            # id,raw_hypos CSV, the input format of SAPC/moonshine/analyze.py (error analysis).
            import csv
            with (out / 'configs' / f'{args.tag}_{name}_{head}_L{left}_R{right}.predictions.csv').open('w', newline='', encoding='utf-8') as f:
                w = csv.writer(f)
                w.writerow(['id', 'raw_hypos'])
                w.writerows([r['id'], h] for r, h in zip(rows, hyps))
            rec = {'tag': args.tag, 'set': name, 'head': head, 'rows': len(rows),
                   'hours': round(sum(r['duration'] for r in rows) / 3600, 2), 'left_frames': left,
                   'right_frames': right, 'chunk_ms': (right + 1) * FRAME_MS, **{k: round(v, 2) for k, v in metrics.items()},
                   'seconds': round(time.perf_counter() - t0, 1)}
            if name.startswith('sapc'):
                rec['wer_by_etiology'] = by_group(per_row)
                rec['cer_by_etiology'] = by_group(per_row, errors='char_errors', total='chars')
            results.append(rec)
            print(json.dumps(rec), flush=True)
            with (out / 'configs' / f'{args.tag}_{name}_{head}_L{left}_R{right}.jsonl').open('w', encoding='utf-8') as f:
                for r in per_row:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
            (out / 'summary.json').write_text(json.dumps(
                {'args': vars(args), 'skipped_sets': skipped, 'results': results,
                 'slurm_job_id': os.environ.get('SLURM_JOB_ID')}, indent=1))
    print('P2_DONE', flush=True)


if __name__ == '__main__':
    main()
