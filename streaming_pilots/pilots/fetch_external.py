"""Download typical-speech ASR sets for the dysarthric -> typical transfer study.

LibriSpeech comes from OpenSLR as the original .tar.gz archives (MD5-checked). Small
eval splits are unpacked under data/external/; train-clean-100 stays an archive and
gets a manifest built by streaming its transcripts, so its ~28k files are never
created on the network home directory. Ungated ESB test splits come from the
Hugging Face Hub and are written as 16 kHz FLAC plus a manifest.

Every manifest row has id, audio_filepath (relative to data/), duration, text, and
refs = [normalized text], so pilots score these sets exactly like SAPC Dev.

Usage: python -m pilots.fetch_external --what libri_eval,libri_train100,esb
"""
import argparse
import hashlib
import io
import json
import tarfile
import time
import urllib.request
from pathlib import Path

from sapc_text.text import normalize_hypothesis

OPENSLR = 'https://www.openslr.org/resources/12'
LIBRI_EVAL = ('dev-clean', 'dev-other', 'test-clean', 'test-other')
LIBRI_MD5 = {
    'dev-clean': '42e2234ba48799c1f50f24a7926300a1',
    'dev-other': 'c8d0bcc9cca99d4f8b62fcc847357931',
    'test-clean': '32fa31d27d2e1cad72775fee3f4849a9',
    'test-other': 'fb5a50374b501bb3bac4815ee91d3135',
    'train-clean-100': '2a93770f6d5c6c964bc36631d331a522',
}
# ESB test splits from the Open ASR Leaderboard mirror (ungated parquet). GigaSpeech and
# SPGISpeech are skipped: their original sources require accepting usage terms.
# TED-LIUM is not in this mirror.
ESB_REPO = 'hf-audio/open-asr-leaderboard'
ESB_CONFIGS = ('voxpopuli', 'ami_cleaned', 'earnings22', 'common_voice')


def log(**kw):
    print(json.dumps({'t': time.strftime('%H:%M:%S'), **kw}), flush=True)


def download(url, dest, md5=None, retries=4):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (md5 is None or file_md5(dest) == md5):
        log(event='cached', file=str(dest))
        return dest
    part = dest.with_suffix(dest.suffix + '.part')
    for attempt in range(1, retries + 1):
        try:
            t0 = time.time()
            with urllib.request.urlopen(url, timeout=60) as resp, part.open('wb') as f:
                while chunk := resp.read(1 << 22):
                    f.write(chunk)
            if md5 and file_md5(part) != md5:
                raise ValueError('MD5 mismatch')
            part.replace(dest)
            mb = dest.stat().st_size / 1e6
            log(event='downloaded', file=dest.name, mb=round(mb, 1), mbps=round(mb / max(time.time() - t0, 1e-3), 1))
            return dest
        except Exception as exc:  # noqa: BLE001 - retried, then reported
            log(event='retry', file=dest.name, attempt=attempt, error=f'{type(exc).__name__}: {exc}'[:200])
            time.sleep(10 * attempt)
    raise RuntimeError(f'failed to download {url}')


def file_md5(path):
    h = hashlib.md5()
    with path.open('rb') as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def row(rid, audio, duration, text):
    return {'id': rid, 'audio_filepath': audio, 'duration': round(duration, 3), 'text': text.lower(),
            'refs': [normalize_hypothesis(text)]}


def write_manifest(path, rows):
    with path.open('w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    log(event='manifest', file=str(path), rows=len(rows), hours=round(sum(r['duration'] for r in rows) / 3600, 2))


def libri_eval(data):
    import soundfile as sf

    ext = data / 'external'
    for split in LIBRI_EVAL:
        archive = download(f'{OPENSLR}/{split}.tar.gz', ext / 'archives' / f'{split}.tar.gz', LIBRI_MD5[split])
        root = ext / 'LibriSpeech' / split
        if not root.exists():
            with tarfile.open(archive) as tar:
                tar.extractall(ext, filter='data')
        rows = []
        for trans in sorted(root.rglob('*.trans.txt')):
            for line in trans.read_text().splitlines():
                uid, text = line.split(' ', 1)
                flac = trans.parent / f'{uid}.flac'
                rows.append(row(uid, str(flac.relative_to(data)), sf.info(str(flac)).duration, text))
        write_manifest(data / f'libri_{split.replace("-", "_")}.jsonl', rows)


def libri_train100(data):
    import soundfile as sf

    ext = data / 'external'
    archive = download(f'{OPENSLR}/train-clean-100.tar.gz', ext / 'archives' / 'train-clean-100.tar.gz',
                       LIBRI_MD5['train-clean-100'])
    texts, durations = {}, {}
    with tarfile.open(archive, 'r|gz') as tar:  # one streaming pass, nothing extracted
        for member in tar:
            if member.name.endswith('.trans.txt'):
                for line in tar.extractfile(member).read().decode().splitlines():
                    uid, text = line.split(' ', 1)
                    texts[uid] = text
            elif member.name.endswith('.flac'):
                durations[member.name] = sf.info(io.BytesIO(tar.extractfile(member).read())).duration
    rows = []
    for name, duration in sorted(durations.items()):
        uid = Path(name).stem
        # Paths are where pilot jobs unpack the archive (data root / external / LibriSpeech/...).
        rows.append(row(uid, f'external/{name}', duration, texts[uid]))
    write_manifest(data / 'libri_train_clean_100.jsonl', rows)


HF_LIBRI = 'openslr/librispeech_asr'
# OpenSLR served Ada at 0.0-0.2 MB/s (job 56289); the HF mirror carries the same audio as FLAC.
HF_LIBRI_SPLITS = {'test-other': 'all/test.other', 'train-clean-100': 'all/train.clean.100'}


def libri_hf(data, split, archive):
    """Fetch one LibriSpeech split from the HF mirror without re-encoding.

    archive=False writes FLAC files under external/LibriSpeech/<split>/ (small eval sets);
    archive=True streams them into external/archives/<split>.tar for node-local unpacking.
    """
    import os
    import soundfile as sf
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    prefix = HF_LIBRI_SPLITS[split]
    files = sorted(f for f in HfApi().list_repo_files(HF_LIBRI, repo_type='dataset')
                   if f.startswith(prefix + '/') and f.endswith('.parquet'))
    cache = Path(os.environ.get('TMPDIR') or '/tmp') / f"libri_cache_{os.environ.get('SLURM_JOB_ID', 'local')}"
    ext = data / 'external'
    tar = None
    if archive:
        (ext / 'archives').mkdir(parents=True, exist_ok=True)
        tar_path = ext / 'archives' / f'{split}.tar'
        tar = tarfile.open(str(tar_path) + '.partial', 'w')
    rows = []
    for name in files:
        t0 = time.time()
        local = hf_hub_download(HF_LIBRI, name, repo_type='dataset', cache_dir=str(cache))
        log(event='downloaded', file=name, mb=round(Path(local).stat().st_size / 1e6, 1),
            mbps=round(Path(local).stat().st_size / 1e6 / max(time.time() - t0, 1e-3), 1))
        for rec in pq.read_table(local, columns=['id', 'audio', 'text']).to_pylist():
            audio = rec['audio']['bytes']
            rel = f"LibriSpeech/{split}/{rec['id']}.flac"
            duration = sf.info(io.BytesIO(audio)).duration
            if archive:
                info = tarfile.TarInfo(rel)
                info.size = len(audio)
                tar.addfile(info, io.BytesIO(audio))
            else:
                out = ext / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(audio)
            rows.append(row(rec['id'], f'external/{rel}', duration, rec['text']))
        Path(local).unlink(missing_ok=True)
    if tar is not None:
        tar.close()
        Path(str(tar_path) + '.partial').replace(tar_path)
    write_manifest(data / f"libri_{split.replace('-', '_')}.jsonl", rows)


def esb(data, configs=ESB_CONFIGS, suffix=''):
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download

    import os
    api = HfApi()
    files = api.list_repo_files(ESB_REPO, repo_type='dataset')
    # Parquet goes to node-local temp space; only converted FLAC is kept on the home quota.
    cache = Path(os.environ.get('TMPDIR') or '/tmp') / f"esb_cache_{os.environ.get('SLURM_JOB_ID', 'local')}"
    for config in configs:
        parquet = [f for f in files if f.startswith(f'{config}/') and f.endswith('.parquet') and 'test' in f]
        if not parquet:
            log(event='esb_missing', config=config)
            continue
        out = data / 'external' / 'esb' / (config + suffix)
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for name in parquet:
            try:
                local = hf_hub_download(ESB_REPO, name, repo_type='dataset', cache_dir=str(cache))
            except Exception as exc:  # noqa: BLE001 - gated or unavailable splits are skipped
                log(event='esb_skip', file=name, error=f'{type(exc).__name__}: {exc}'[:200])
                continue
            table = pq.read_table(local)
            for row_index, rec in enumerate(table.to_pylist()):
                text = rec.get('text') or rec.get('transcript') or ''
                if not text.strip() or text.strip().lower() in ('ignore_time_segment_in_scoring',):
                    continue
                audio = rec['audio']
                wav, sr = sf.read(io.BytesIO(audio['bytes']))
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                if sr != 16000:
                    import torch
                    import torchaudio.functional as AF
                    wav = AF.resample(torch.from_numpy(np.ascontiguousarray(wav)).float(), sr, 16000).numpy()
                    sr = 16000
                # Dataset ids are not unique (Common Voice repeats them across speakers reading the
                # same sentence), so name files by shard and row; keep the dataset id as metadata.
                rid = f"{config}_{Path(name).stem}_{row_index:06d}"
                path = out / f'{rid}.flac'
                sf.write(str(path), wav, sr)
                rows.append(row(rid, str(path.relative_to(data)), len(wav) / sr, text))
            Path(local).unlink(missing_ok=True)
        if rows:
            write_manifest(data / f'esb_{config}{suffix}_test.jsonl', rows)


def probe(data):
    """Log which large storage roots this compute node can see and write."""
    import os, subprocess, getpass
    user = getpass.getuser()
    for root in ['/share1', f'/share1/{user}', '/share2', f'/share2/{user}', '/share3', f'/share3/{user}', '/scratch', f'/scratch/{user}', '/ssd_scratch', f'/ssd_scratch/{user}']:
        info = {'path': root, 'exists': os.path.exists(root)}
        if info['exists']:
            info['writable'] = os.access(root, os.W_OK)
            try:
                st = os.statvfs(root); info['free_gb'] = round(st.f_bavail * st.f_frsize / 1e9, 1)
            except OSError as e:
                info['statvfs'] = str(e)
        log(event='probe', **info)
    out = subprocess.run(['bash', '-c', 'mount | grep -E "share|scratch|home2" | cut -c1-160'], capture_output=True, text=True).stdout
    log(event='mounts', text=out[:1500])


def drop_esb(data):
    """Free ~3.8 GB of the 50 GB /home2 quota: remove the ESB typical-speech test sets (eval only,
    re-downloadable with the esb step) and their manifests."""
    import shutil
    d = data / 'external' / 'esb'
    gb = sum(f.stat().st_size for f in d.rglob('*') if f.is_file()) / 1e9 if d.exists() else 0
    shutil.rmtree(d, ignore_errors=True)
    for m in data.glob('esb_*.jsonl'):
        m.unlink()
    log(event='dropped_esb', gb=round(gb, 2))


def relocate(data, target='/share1/vansh.nawander/sapc-data'):
    """Move the big read-only folders (data/shards, data/external) off the 50 GB /home2 quota onto
    /share1 and leave symlinks, so every existing path keeps working. Idempotent."""
    import shutil
    dst_root = Path(target)
    if not dst_root.parent.is_dir():
        raise RuntimeError(f'{dst_root.parent} is not visible on this node')
    dst_root.mkdir(exist_ok=True)
    for name in ('shards', 'external'):
        src = data / name
        if src.is_symlink() or not src.exists():
            log(event='relocate_skip', path=str(src), symlink=src.is_symlink())
            continue
        dst = dst_root / name
        tmp = dst_root / (name + '.copying')
        if tmp.exists():
            shutil.rmtree(tmp)
        t0 = time.time()
        shutil.copytree(src, tmp, symlinks=True)
        src_bytes = sum(f.stat().st_size for f in src.rglob('*') if f.is_file() and not f.is_symlink())
        tmp_bytes = sum(f.stat().st_size for f in tmp.rglob('*') if f.is_file() and not f.is_symlink())
        if src_bytes != tmp_bytes:
            raise RuntimeError(f'size mismatch for {name}: {src_bytes} vs {tmp_bytes}')
        tmp.rename(dst)
        old = data / (name + '.old')
        src.rename(old)
        src.symlink_to(dst)
        shutil.rmtree(old)
        log(event='relocated', name=name, gb=round(src_bytes / 1e9, 1), minutes=round((time.time() - t0) / 60, 1), to=str(dst))


def export_models(data, out=Path('results/export')):
    """Copy finished models out of the private HF repo into results/export/ so they can be pulled
    to the CPU workstation for full-Dev and streaming checks. Which ones: one job id per line in
    data/export_models.txt (default 90503). Only model files move; the token stays on Ada."""
    from pilots import hf_store
    lst = data / 'export_models.txt'
    jobs = [j.strip() for j in lst.read_text().split()] if lst.exists() else ['90503']
    out.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        if not job.isdigit():
            continue
        dest = out / f'p1_{job}.nemo'
        ok = dest.exists() or hf_store.download(f'results/p1_{job}/model.nemo', str(dest))
        log(event='exported', job=job, ok=bool(ok), mb=round(dest.stat().st_size / 1e6, 1) if dest.exists() else 0)


def clear_export(data, out=Path('results/export')):
    """Free the quota again once the exported models are pulled."""
    import shutil
    shutil.rmtree(out, ignore_errors=True)
    log(event='cleared_export')


def offload_models(data):
    """Upload fallback model files (written when the private HF repo was full) to the public model
    repo, verify the size on the Hub, then delete the local copy to free /home2. Model files only.
    Which: data/offload_models.txt, lines "results/p1_<job>/model.nemo [keep]"."""
    from pilots import hf_store
    lst = data / 'offload_models.txt'
    for line in (lst.read_text().splitlines() if lst.exists() else []):
        parts = line.split()
        if not parts or parts[0].startswith('#'):
            continue
        path, keep = Path(parts[0]), 'keep' in parts[1:]
        if not (str(path).startswith('results/') and path.suffix in hf_store.MODEL_SUFFIXES and path.exists()):
            log(event='offload_skip', path=str(path))
            continue
        try:
            ok = hf_store.upload(path, str(path), delete_local=not keep)
        except Exception as exc:  # noqa: BLE001 - keep going with the next file
            ok = False
            log(event='offload_error', path=str(path), error=f'{type(exc).__name__}: {exc}'[:300])
        log(event='offloaded', path=str(path), verified=bool(ok), deleted=bool(ok and not keep))


def mirror_legacy_models(data):
    """Copy every trained model file (results/p1_<job>/model.nemo) from the legacy private HF repo
    to the public model repo, so the desktop can download and full-Dev-evaluate all of them.
    Model files only; staged on node-local scratch (never /home2); each local copy is deleted
    after its upload is verified."""
    import os
    import shutil
    from huggingface_hub import HfApi, hf_hub_download
    from pilots import hf_store
    api = HfApi()
    legacy = hf_store.LEGACY_REPOS[0]
    have = set(api.list_repo_files(hf_store.REPO, repo_type='model'))
    want = sorted(f for f in api.list_repo_files(legacy, repo_type='model')
                  if f.startswith('results/p1_') and f.endswith('/model.nemo') and f not in have)
    user = os.environ.get('USER', 'user')
    root = next((Path(d) / user for d in ('/ssd_scratch', '/scratch', '/tmp') if os.access(d, os.W_OK)))
    stage = root / f"mirror_{os.environ.get('SLURM_JOB_ID', 'local')}"
    stage.mkdir(parents=True, exist_ok=True)
    log(event='mirror_plan', n=len(want), stage=str(stage))
    for f in want:
        try:
            local = Path(hf_hub_download(legacy, f, repo_type='model', local_dir=str(stage)))
            ok = hf_store.upload(local, f)
            local.unlink(missing_ok=True)
            log(event='mirrored', file=f, verified=bool(ok))
        except Exception as exc:  # noqa: BLE001 - continue with the next model
            log(event='mirror_error', file=f, error=f'{type(exc).__name__}: {exc}'[:300])
    shutil.rmtree(stage, ignore_errors=True)


F5_PACKAGES = ['f5-tts==1.1.22', 'accelerate', 'ema_pytorch', 'torchdiffeq', 'x_transformers==1.44.4', 'einx', 'loguru',
               'frozendict', 'pypinyin', 'rjieba', 'vocos', 'encodec']


def install_f5(data):
    """F5-TTS into the existing NeMo venv (no second 5 GB venv: /home2 is near its quota).
    --no-deps so nothing already installed (torch, transformers, numpy, ...) is upgraded; f5-tts's own
    heavy optional deps (gradio, wandb logging, bitsandbytes, torchcodec) are not needed for our loop."""
    import subprocess
    import sys
    for pkg in F5_PACKAGES:
        rc = subprocess.call([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', pkg])
        log(event='pip_install', package=pkg, rc=rc)
    out = subprocess.run([sys.executable, '-m', 'pip', 'check'], capture_output=True, text=True)
    log(event='pip_check', output=(out.stdout + out.stderr)[-1500:])
    probe = subprocess.run([sys.executable, '-c', 'import f5_tts.model.cfm, f5_tts.model.backbones.dit, vocos, nemo.collections.asr; print("F5_IMPORT_OK")'],
                           capture_output=True, text=True)
    log(event='f5_import', output=(probe.stdout + probe.stderr)[-1500:])


def remove_libri_eval(data):
    """Free ~1.6 GB of /home2: the LibriSpeech dev/test sets (benchmarks done; libri_eval re-fetches them)."""
    import shutil
    root = (data / 'external' / 'LibriSpeech').resolve()
    for split in ('dev-clean', 'dev-other', 'test-clean', 'test-other'):
        d = root / split
        if d.is_dir():
            shutil.rmtree(d)
            log(event='removed', path=str(d))


def remove_tts_exports(data):
    """Delete TTS model files listed in data/remove_tts.txt, only under results/p1t_* (after the desktop
    has copied them; the models stay off Hugging Face)."""
    lst = data / 'remove_tts.txt'
    base = Path('results').resolve()
    for name in (lst.read_text().split() if lst.exists() else []):
        f = Path(name).resolve()
        if f.is_file() and f.parent.parent == base and f.parent.name.startswith('p1t_') and f.suffix == '.pt':
            f.unlink()
            log(event='removed', path=str(f))
        else:
            log(event='remove_skip', path=name)


def dequeue(data):
    """Withdraw queue entries without starting them (the broker allows no rm/mv): every name listed in
    data/dequeue.txt is moved from slurm/queue/ to slurm/queue/cancelled/."""
    lst = data / 'dequeue.txt'
    dst = Path('slurm/queue/cancelled')
    dst.mkdir(parents=True, exist_ok=True)
    for name in (lst.read_text().split() if lst.exists() else []):
        src = Path('slurm/queue') / Path(name).name
        if src.suffix == '.args' and src.exists():
            src.replace(dst / src.name)
            log(event='dequeued', entry=src.name)
        else:
            log(event='dequeue_skip', entry=name)


def publish_models(data):
    """Publish models listed in data/publish.txt, one per line: SOURCE_NEMO_IN_TRACKING_REPO CARD_README REPO_ID
    (pilots.hf_publish: only the .nemo and its README.md model card are uploaded, never data)."""
    from pilots.hf_publish import publish
    lst = data / 'publish.txt'
    for line in (lst.read_text().splitlines() if lst.exists() else []):
        if not line.strip() or line.startswith('#'):
            continue
        source, card, repo = line.split()
        publish(source, card, repo)
        log(event='published', source=source, repo=repo)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data')
    p.add_argument('--what', default='libri_eval,libri_train100,esb')
    args = p.parse_args()
    data = Path(args.data)
    steps = {'libri_eval': libri_eval, 'libri_train100': libri_train100, 'esb': esb,
             'esb_common_voice_v2': lambda d: esb(d, ('common_voice',), suffix='_v2'),
             'libri_hf_test_other': lambda d: libri_hf(d, 'test-other', archive=False),
             'libri_hf_train100': lambda d: libri_hf(d, 'train-clean-100', archive=True),
             'relocate': relocate, 'probe': probe, 'drop_esb': drop_esb,
             'export_models': export_models, 'clear_export': clear_export,
             'offload_models': offload_models, 'mirror_legacy_models': mirror_legacy_models,
             'dequeue': dequeue, 'install_f5': install_f5, 'remove_libri_eval': remove_libri_eval,
             'remove_tts_exports': remove_tts_exports, 'publish_models': publish_models}
    for name in args.what.split(','):
        try:
            steps[name](data)
            log(event='step_done', step=name)
        except Exception as exc:  # noqa: BLE001 - keep later steps going
            log(event='step_failed', step=name, error=f'{type(exc).__name__}: {exc}'[:500])
    log(event='FETCH_DONE')


if __name__ == '__main__':
    main()
