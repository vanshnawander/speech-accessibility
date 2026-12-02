"""Model tracking on Hugging Face: trained models and checkpoints ONLY (never data of any kind).

Ada's /home2 quota is 50 GB; one large-model resume checkpoint is ~1.3 GB. Jobs upload artefacts
here and delete their local copy only after the upload is verified (same size on the Hub).

Repos: new uploads go to the PUBLIC model repo (user, 2026-11-21: models may be public, data never);
the older private repo hit its private-storage limit on 2026-11-20 and is only read from.
Only model files may be uploaded (suffix allowlist below): no audio, manifests, shards or text.
Token: HF_HOME/token (on Ada: <workdir>/.hf/token, mode 0600).

    python -m pilots.hf_store upload LOCAL PATH_IN_REPO      # verify, keep local
    python -m pilots.hf_store download PATH_IN_REPO LOCAL
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

REPO = os.environ.get('SAPC_HF_REPO', 'vanshnawander/sapc2-streaming-asr-models')          # public, uploads
LEGACY_REPOS = ('vanshnawander/sapc2-streaming-asr-checkpoints',)                          # private, read-only
MODEL_SUFFIXES = ('.nemo', '.ckpt', '.pt')


def _api():
    from huggingface_hub import HfApi
    return HfApi()


def remote_size(path_in_repo, repo=REPO):
    from huggingface_hub.hf_api import RepoFile
    infos = _api().get_paths_info(repo, [path_in_repo], repo_type='model')
    for info in infos:
        if isinstance(info, RepoFile):
            return info.size
    return None


def upload(local, path_in_repo, repo=REPO, delete_local=False):
    """Upload a MODEL file, verify its size on the Hub, optionally delete the local copy."""
    for name in (str(local), path_in_repo):
        if not name.endswith(MODEL_SUFFIXES):
            raise RuntimeError(f'refusing to upload {name}: only model files {MODEL_SUFFIXES} go to Hugging Face')
    api = _api()
    api.create_repo(repo, repo_type='model', private=False, exist_ok=True)
    size = Path(local).stat().st_size
    api.upload_file(path_or_fileobj=str(local), path_in_repo=path_in_repo, repo_id=repo, repo_type='model',
                    commit_message=f'upload {path_in_repo}')
    ok = remote_size(path_in_repo, repo) == size
    if ok and delete_local:
        Path(local).unlink()
    return ok


def download(path_in_repo, local, repo=None):
    """Download to `local` from the public repo, else the legacy private one. True on success."""
    from huggingface_hub import hf_hub_download
    for r in ([repo] if repo else [REPO, *LEGACY_REPOS]):
        try:
            if remote_size(path_in_repo, r) is None:
                continue
        except Exception:  # noqa: BLE001 - repo missing or not accessible
            continue
        cached = hf_hub_download(r, path_in_repo, repo_type='model', local_dir=str(Path(local).parent))
        if Path(cached).resolve() != Path(local).resolve():
            shutil.move(cached, local)
        return True
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['upload', 'download'])
    p.add_argument('a')
    p.add_argument('b')
    p.add_argument('--delete-local', action='store_true')
    args = p.parse_args()
    if args.cmd == 'upload':
        ok = upload(args.a, args.b, delete_local=args.delete_local)
    else:
        ok = download(args.a, args.b)
    print(f'{args.cmd} {"ok" if ok else "FAILED"}: {args.a} -> {args.b}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
