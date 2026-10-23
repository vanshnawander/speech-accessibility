"""Publish explicitly selected models and full recoveries to private HF, CPU only."""
import hashlib
import json
import os
from pathlib import Path
import time

import modal

app = modal.App('sapc2-best-checkpoints-20261019')
runs = modal.Volume.from_name('sapc2-training-runs', create_if_missing=False)
if modal.is_local():
    from huggingface_hub import get_token
    token = get_token()
    if not token:
        raise RuntimeError('Hugging Face authentication required')
    secret = modal.Secret.from_dict({'HF_TOKEN': token})
else:
    secret = modal.Secret.from_dict({})
image = (modal.Image.debian_slim(python_version='3.12')
         .uv_pip_install('huggingface-hub==1.28.0')
         .env({'HF_HUB_DISABLE_PROGRESS_BARS': '1', 'HF_HUB_DISABLE_TELEMETRY': '1'}))
PRIVATE_KEYS = frozenset(('predictions', 'partials', 'raw_hypos', 'references',
    'hypotheses', 'hypothesis', 'reference', 'transcripts', 'transcript',
    'transcriptions', 'transcription', 'audio_filepath', 'utterance_id',
    'hyp', 'raw_hyp', 'raw_hypotheses', 'partial', 'text', 'raw_text',
    'reference_text', 'hypothesis_text', 'actual_train_ids'))


def aggregate(value):
    if isinstance(value, dict):
        return {k: aggregate(v) for k, v in value.items() if k not in PRIVATE_KEYS}
    if isinstance(value, list):
        return [aggregate(v) for v in value]
    return value


@app.function(image=image, cpu=2, memory=4096, timeout=14400, retries=0,
              volumes={'/runs': runs}, secrets=[secret], max_containers=1)
def publish(plan):
    from huggingface_hub import HfApi, CommitOperationAdd
    runs.reload()
    api = HfApi(token=os.environ['HF_TOKEN'])
    repo = plan['repo_id']
    if not repo.startswith('vanshnawander/'):
        raise ValueError('Unexpected repository owner')
    api.create_repo(repo, repo_type='model', private=True, exist_ok=True)
    if not api.repo_info(repo).private:
        raise RuntimeError('Refusing public upload')
    audit = Path('/runs/storage_cleanup_20261019/curation')
    audit.mkdir(parents=True, exist_ok=True)
    reports = []
    for group in plan['groups']:
        print(json.dumps({'state': 'preparing', 'group': group['name'],
                          'files': len(group['files'])}), flush=True)
        operations, records = [], []
        for row in group['files']:
            source = Path('/runs') / row['source']
            if (not source.is_relative_to('/runs') or '..' in source.parts
                    or source.suffix not in ('.pt', '.pth', '.nemo', '.safetensors',
                        '.json', '.model', '.bin', '.zip', '.py', '.yaml', '.yml', '.txt')
                    or source.stat().st_size != row['bytes']):
                raise RuntimeError('Source guard rejected ' + str(source))
            if source.suffix == '.json':
                data = (json.dumps(aggregate(json.loads(source.read_text())), indent=2) + '\n').encode()
                size = len(data)
                digest = hashlib.sha256(data).hexdigest()
                git = hashlib.sha1(('blob ' + str(size) + '\0').encode() + data).hexdigest()
                operation = CommitOperationAdd(path_in_repo=row['path'], path_or_fileobj=data)
            else:
                size = source.stat().st_size
                sha, git_sha = hashlib.sha256(), hashlib.sha1(('blob ' + str(size) + '\0').encode())
                with source.open('rb') as stream:
                    for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                        sha.update(block); git_sha.update(block)
                digest, git = sha.hexdigest(), git_sha.hexdigest()
                operation = CommitOperationAdd(path_in_repo=row['path'], path_or_fileobj=str(source))
            if row.get('sha256') and row['sha256'] != digest:
                raise RuntimeError('Expected checkpoint SHA differs: ' + str(source))
            records.append({'source': row['source'], 'path': row['path'],
                            'bytes': size, 'source_bytes': row['bytes'], 'sha256': digest, 'git_sha1': git})
            operations.append(operation)
        for path, text in group.get('texts', {}).items():
            data = text.encode()
            operations.append(CommitOperationAdd(path_in_repo=path, path_or_fileobj=data))
            records.append({'source': None, 'path': path, 'bytes': len(data),
                'sha256': hashlib.sha256(data).hexdigest(),
                'git_sha1': hashlib.sha1(('blob ' + str(len(data)) + '\0').encode() + data).hexdigest()})
        manifest = {'group': group['name'], 'files': records, 'created_unix': time.time()}
        operations.append(CommitOperationAdd(path_in_repo='manifests/' + group['name'] + '.json',
            path_or_fileobj=(json.dumps(manifest, indent=2) + '\n').encode()))
        current = api.repo_info(repo)
        remote = {r.path: r for r in api.list_repo_tree(repo, revision=current.sha,
            recursive=True, expand=False) if hasattr(r, 'size')}
        by_path = {r['path']: r for r in records}
        def matches(stored, row):
            return stored is not None and stored.size == row['bytes'] and (
                stored.lfs.sha256 == row['sha256'] if stored.lfs else stored.blob_id == row['git_sha1'])
        pending = [op for op in operations if op.path_in_repo not in by_path
                   or not matches(remote.get(op.path_in_repo), by_path[op.path_in_repo])]
        print(json.dumps({'state': 'uploading', 'group': group['name'],
                          'bytes': sum(r['bytes'] for r in records), 'pending_files': len(pending)}), flush=True)
        commit = api.create_commit(repo, repo_type='model', operations=pending,
            commit_message='Preserve selected ' + group['name'] + ' checkpoints and evaluation scope',
            num_threads=4).oid
        remote = {r.path: r for r in api.list_repo_tree(repo, revision=commit,
            recursive=True, expand=False) if hasattr(r, 'size')}
        for row in records:
            if not matches(remote.get(row['path']), row):
                raise RuntimeError('HF verification failed: ' + row['path'])
        report = {'state': 'verified', 'repo': repo, 'private': True, 'commit': commit,
                  'group': group['name'], 'files': records, 'verified_unix': time.time(),
                  'bytes': sum(r['bytes'] for r in records)}
        (audit / (group['name'] + '.json')).write_text(json.dumps(report, indent=2) + '\n')
        runs.commit()
        reports.append(report)
        print(json.dumps({k: v for k, v in report.items() if k != 'files'}), flush=True)
    return reports


@app.local_entrypoint()
def main(plan_path: str = 'artifacts/storage_cleanup_20261019/hf_curation_plan.json'):
    reports = publish.remote(json.loads(Path(plan_path).read_text()))
    Path(plan_path).with_name('hf_curation_receipts.json').write_text(json.dumps(reports, indent=2) + '\n')
    print(json.dumps([dict(group=r['group'], commit=r['commit'], bytes=r['bytes']) for r in reports], indent=2))
