"""Publish one finished model as its own public Hugging Face model repo: model.nemo + a model card.

Only a model file (.nemo) and a README.md model card are uploaded: never audio, manifests, transcripts
or any other data (user rule: models may be public on HF, data never). The model is copied from the
tracking repo (pilots.hf_store REPO), so this job needs no local checkpoint.

    python -m pilots.hf_publish --source results/p8b_100646/model.nemo \
        --card release/c5/README.md --repo vanshnawander/sapc2-streaming-fastconformer-114m
"""
import argparse
import os
import shutil
from pathlib import Path

from pilots import hf_store


def publish(source, card, repo):
    """Copy `source` (.nemo in the tracking repo) to `repo` as model.nemo, with `card` as README.md."""
    a = argparse.Namespace(source=source, card=card, repo=repo)
    if not a.source.endswith('.nemo'):
        raise SystemExit(f'refusing {a.source}: only a .nemo model is published')
    card = Path(a.card)
    if card.name != 'README.md' or card.stat().st_size > 64 * 1024:
        raise SystemExit(f'refusing {card}: the card must be a README.md under 64 KB')
    base = Path(os.environ.get('TMPDIR') or '/tmp')
    for d in ('/ssd_scratch', '/scratch'):
        if os.access(d, os.W_OK):
            base = Path(d) / os.environ.get('USER', 'user')
            break
    scratch = base / f"publish_{os.environ.get('SLURM_JOB_ID', 'local')}_{os.getpid()}"
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        local = scratch / 'model.nemo'
        if not hf_store.download(a.source, local):
            raise SystemExit(f'could not download {a.source}')
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.repo, repo_type='model', private=False, exist_ok=True)
        api.upload_file(path_or_fileobj=str(local), path_in_repo='model.nemo', repo_id=a.repo,
                        repo_type='model', commit_message=f'model.nemo from {a.source}')
        api.upload_file(path_or_fileobj=str(card), path_in_repo='README.md', repo_id=a.repo,
                        repo_type='model', commit_message='model card')
        ok = hf_store.remote_size('model.nemo', a.repo) == local.stat().st_size
        print({'repo': f'https://huggingface.co/{a.repo}', 'model_size_ok': ok,
               'files': sorted(api.list_repo_files(a.repo))}, flush=True)
        if not ok:
            raise SystemExit('uploaded size does not match')
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True, help='path of the .nemo in the tracking repo')
    p.add_argument('--card', required=True, help='local README.md model card')
    p.add_argument('--repo', required=True, help='target public model repo id')
    a = p.parse_args()
    publish(a.source, a.card, a.repo)


if __name__ == '__main__':
    main()
