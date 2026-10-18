"""Preserve live CTC generations and verify private HF uploads, CPU only.

No audio, labels, example predictions, or feature shards are collected. Saved
files are immutable snapshots; a separate thread uploads them while capture
continues. Already overwritten generations cannot be reconstructed.
"""
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import shutil
import threading
import time

EXPERIMENT = Path('/runs/experiments/compact_ctc_20261016_v1')
BACKUP = Path('/runs/hf_backups/compact_ctc_20261018')
STAGE = BACKUP / 'preserved'
FOLDERS = ('pretrained_medium', 'indra_ctc_1m', 'indra_ctc_1m_feature_kd_v1', 'indra_ctc_1m_fit_v2',
           'pretrained_ctc_2m_v1', 'pretrained_ctc_5m_v1')
PRIVATE_JSON_KEYS = frozenset(('predictions', 'partials', 'raw_hypos', 'references',
    'hypotheses', 'hypothesis', 'reference', 'transcripts', 'transcript',
    'transcriptions', 'transcription', 'audio_filepath', 'utterance_id',
    'hyp', 'raw_hyp', 'raw_hypotheses', 'partial', 'text', 'raw_text',
    'reference_text', 'hypothesis_text', 'actual_train_ids'))
ALLOCATIONS = {
    'original_20261018_v1': {'max_watch_seconds': 6900, 'total_budget_dollars': 30},
    'training_variants_20261018_v2': {'max_watch_seconds': 18000, 'total_budget_dollars': 50,
        'watch_and_finalizer_reserve_dollars': .75},
    'long_training_20261018_v3': {'max_watch_seconds':32400,'total_budget_dollars':None,
        'authorization':'User lifted the GPU budget cap and requested longer checkpoint resumes for all three variants'},
}


def allocation_path(allocation, name):
    if allocation not in ALLOCATIONS:
        raise ValueError('Unknown explicitly authorized HF allocation')
    return BACKUP / name if allocation == 'original_20261018_v1' else BACKUP / 'allocations' / allocation / name


def reserve_deadline(allocation, deadline_utc='', seconds=6900):
    """An allocation is explicit; retries reuse its exact absolute deadline."""
    path = allocation_path(allocation, 'deadline.json')
    if path.exists():
        deadline = json.loads(path.read_text())['deadline_epoch']
        if deadline_utc:
            requested = datetime.fromisoformat(deadline_utc.replace('Z', '+00:00')).timestamp()
            if abs(requested - deadline) > .01:
                raise RuntimeError('Existing allocation deadline cannot be extended or changed')
    else:
        maximum = ALLOCATIONS[allocation]['max_watch_seconds']
        if allocation != 'original_20261018_v1':
            if not deadline_utc:
                raise ValueError('A new allocation requires an explicit absolute UTC deadline')
            parsed = datetime.fromisoformat(deadline_utc.replace('Z', '+00:00'))
            if parsed.tzinfo is None:
                raise ValueError('Allocation deadline must include a UTC offset')
            deadline = parsed.timestamp()
            if not 0 < deadline - time.time() <= maximum:
                raise ValueError('New allocation exceeds its explicitly authorized watch duration')
        else:
            deadline = time.time() + min(seconds, maximum)
        write_json(path, {'allocation': allocation, 'deadline_epoch': deadline,
            'deadline_utc': datetime.fromtimestamp(deadline, timezone.utc).isoformat(),
            'started_utc': now(), **ALLOCATIONS[allocation]})
    if time.time() >= deadline:
        raise RuntimeError('Original absolute deadline for this allocation has elapsed')
    return deadline


def now():
    return datetime.now(timezone.utc).isoformat()


def experiment_names():
    """Explicit model-family discovery also catches authorized fit revisions."""
    names = set(FOLDERS)
    for path in EXPERIMENT.glob('*'):
        if path.is_dir() and not path.is_symlink() and re.fullmatch(
                r'(?:pretrained_ctc_[125]m_v\d+|indra_ctc_1m_(?:fit|feature_kd)_v\d+)', path.name):
            names.add(path.name)
    return sorted(names)


def optional_cpu_reports():
    optional = []
    for name in experiment_names():
        if name.startswith('indra_ctc_1m_fit_') and (EXPERIMENT / name).exists():
            optional.append((name, 'evaluation/report.json'))
        elif name.startswith('indra_ctc_1m_feature_kd_'):
            try:
                progress = json.loads((EXPERIMENT / name / 'training/progress.json').read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                progress = {}
            if progress.get('step', 0) > 0:
                optional.append((name, 'evaluation/report.json'))
    return optional


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.next')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def aggregate_json(value):
    """Reports sometimes embed decoder examples; retain aggregate evidence only."""
    if isinstance(value, dict):
        return {key: aggregate_json(item) for key, item in value.items()
                if key.lower() not in PRIVATE_JSON_KEYS}
    if isinstance(value, list):
        return [aggregate_json(item) for item in value]
    return value


def unique_records(records):
    """Old backup-source revisions shared paths; checkpoint paths never do."""
    by_path = {}
    superseded = []
    for item in records:
        previous = by_path.get(item['path'])
        if previous is not None and previous['source_signature'] != item['source_signature']:
            if not item['path'].startswith('sources/') and item['path'] != 'README.md':
                raise RuntimeError('Immutable checkpoint path collision: ' + item['path'])
            superseded.append(previous)
        by_path[item['path']] = item
    return list(by_path.values()), superseded


def audit_private_backup(commit, reload, repo_id):
    """Read-only HF/source verification; hashes stay on Modal CPU."""
    from huggingface_hub import HfApi
    reload()
    records, superseded = unique_records(json.loads((BACKUP / 'catalog.json').read_text())['files'])
    api = HfApi(token=os.environ['HF_TOKEN'])
    info = api.repo_info(repo_id, repo_type='model')
    if not info.private:
        raise RuntimeError('Backup repository is public')
    remote = {item.path: item for item in api.list_repo_tree(repo_id, repo_type='model',
        revision=info.sha, recursive=True, expand=True) if hasattr(item, 'size')}
    missing, mismatches, verified = [], [], []
    for item in records:
        stored = remote.get(item['path'])
        if stored is None:
            missing.append(item['path']); continue
        if stored.size != item['bytes']:
            mismatches.append({'path': item['path'], 'reason': 'size'}); continue
        source = STAGE / item['path']
        if not source.is_file():
            mismatches.append({'path': item['path'], 'reason': 'preserved_source_missing'}); continue
        checksum = digest(source)
        if stored.lfs:
            matches = stored.lfs.sha256 == checksum
        else:
            git = hashlib.sha1(('blob ' + str(item['bytes']) + '\0').encode())
            with source.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    git.update(block)
            matches = git.hexdigest() == stored.blob_id
        if matches:
            verified.append(item['path'])
        else:
            mismatches.append({'path': item['path'], 'reason': 'content_hash'})
    report = {'state': 'verified' if not missing and not mismatches else 'requires_upload_or_attention',
        'repo_id': repo_id, 'private_verified': True, 'commit': info.sha, 'utc': now(),
        'captured_unique_files': len(records), 'verified_files': len(verified),
        'pending_files': len(missing) + len(mismatches), 'missing': missing, 'mismatches': mismatches,
        'captured_bytes': sum(item['bytes'] for item in records),
        'hf_total_files': len(remote), 'hf_total_bytes': sum(item.size for item in remote.values()),
        'superseded_backup_source_records': len(superseded),
        'method': 'All preserved source bytes hashed on Modal and matched against HF LFS SHA-256 or Git blob SHA-1 at the recorded immutable commit.'}
    write_json(BACKUP / 'audit_report.json', report); commit()
    return report


def candidates(root):
    # Explicit metadata allowlist: recursive JSON collection could leak labels.
    for relative in ('training/config.json', 'training/progress.json',
                     'training/best.json', 'training/eval_path_handoff.json',
                     'training/latest.json', 'training/recovery_latest.json',
                     'training/started.json', 'training/plan.json', 'preflight.json',
                     'training/export.json', 'export.json', 'architecture.json',
                     'cpu_optimized/report.json', 'evaluation/report.json',
                     'cpu_optimized/candidates.json', 'evaluation/candidates.json',
                     'preflight/report.json', 'training/provenance.json',
                     'training/selection.json'):
        path = root / relative
        if path.is_file():
            yield path
    for pattern in ('training/*.pt', 'training/*.nemo', 'training/*.safetensors',
                    '*.pt', '*.nemo', 'checkpoints/*.pt', 'candidates/*.pt',
                    'cpu_optimized/*.zip', 'evaluation/*.zip',
                    'cpu_optimized/submission/*.onnx', 'evaluation/submission/*.onnx',
                    'cpu_optimized/submission/*.json', 'evaluation/submission/*.json',
                    'cpu_optimized/submission/*.py', 'evaluation/submission/*.py',
                    'cpu_optimized/submission/*.npz', 'evaluation/submission/*.npz',
                    'cpu_optimized/submission/*.model', 'evaluation/submission/*.model',
                    'continuations/*.json', 'allocations/*.json', 'training/allocations/*.json',
                    'source_snapshot/*.py', 'source_snapshot/*.json'):
        for path in root.glob(pattern):
            if path.is_file() and not path.name.endswith('.next'):
                yield path
    for backend in ('cpu_optimized/fp32', 'cpu_optimized/int8', 'evaluation/fp32', 'evaluation/int8'):
        for path in (root / backend).glob('*'):
            if path.is_file() and path.suffix in ('.onnx', '.npz', '.model', '.py', '.json'):
                yield path


def pin(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return 'already_preserved'
    try:
        os.link(source, target)
        return 'hardlink'
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EOPNOTSUPP, errno.ENOSYS, errno.EPERM):
            raise
    pending = target.with_name(target.name + '.next')
    # Training uses atomic replacement. Opening the source once retains that
    # generation even if its original name is replaced during this copy.
    with source.open('rb') as incoming, pending.open('wb') as outgoing:
        shutil.copyfileobj(incoming, outgoing, 4 * 1024 * 1024)
    pending.replace(target)
    return 'copy'


def training_summaries():
    summaries = {}
    for name in experiment_names():
        root = EXPERIMENT / name
        if not root.is_dir():
            continue
        try:
            progress = json.loads((root / 'training/progress.json').read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            progress = {}
        try:
            best = json.loads((root / 'training/best.json').read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            best = {}
        summaries[name] = {key: progress.get(key) for key in (
            'step', 'epoch', 'loss', 'gpu_utilization_mean_percent',
            'gpu_utilization_recent_mean_percent', 'examples_per_second',
            'audio_seconds_per_second') if key in progress}
        summaries[name]['best_step'] = best.get('step')
        summaries[name]['best_quick_dev'] = best.get('quick_dev')
    return summaries


def drain_once(commit, reload, repo_id, allocation='original_20261018_v1'):
    """Repair an interrupted uploader without deleting any preserved generation."""
    from huggingface_hub import HfApi, CommitOperationAdd
    api = HfApi(token=os.environ['HF_TOKEN'])
    if api.whoami()['name'] != repo_id.split('/')[0]:
        raise RuntimeError('Authenticated namespace differs')
    if not api.repo_info(repo_id, repo_type='model').private:
        raise RuntimeError('Refusing public repository')
    deadline = min(time.time() + 540,
        json.loads(allocation_path(allocation, 'deadline.json').read_text())['deadline_epoch'])
    known = {}
    last_commit = None
    while time.time() < deadline:
        reload()
        catalog = json.loads((BACKUP / 'catalog.json').read_text())
        entries = catalog['files']
        remote = {item.path: item for item in api.list_repo_tree(
            repo_id, repo_type='model', recursive=True, expand=True) if hasattr(item, 'size')}
        missing = []
        for item in entries:
            path = item['path']
            if path not in known:
                known[path] = dict(item, sha256=digest(STAGE / path))
            expected = known[path]
            stored = remote.get(path)
            if stored is None or stored.size != expected['bytes'] or (
                    stored.lfs and stored.lfs.sha256 != expected['sha256']):
                missing.append(expected)
        if not missing:
            # Verify the complete captured catalog at an immutable HF revision.
            revision = api.repo_info(repo_id, repo_type='model').sha
            verify_remote(api, repo_id, revision, [known[item['path']] for item in entries])
            report = {'state': 'all_preserved_files_verified', 'private_verified': True,
                'repo_id': repo_id, 'commit': revision, 'verified_files': len(entries),
                'pending_files': 0, 'catalog_utc': catalog['report']['utc'], 'utc': now(),
                'note': 'Original capture watcher may have collected additional versions after this proof.'}
            write_json(BACKUP / 'drain_proof.json', report); commit()
            print(json.dumps(report), flush=True)
            return report
        # This helper has no background volume readers. A reload occurs only
        # after the complete upload/verification and all handles have closed.
        for offset in range(0, len(missing), 50):
            batch = missing[offset:offset + 50]
            local = Path('/tmp/ctc_hf_drain') / str(time.time_ns())
            for item in batch:
                target = local / item['path']; target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(STAGE / item['path'], target)
            result = api.create_commit(repo_id=repo_id, repo_type='model',
                operations=[CommitOperationAdd(path_in_repo=item['path'],
                    path_or_fileobj=str(local / item['path'])) for item in batch],
                commit_message='Verify and finish all pinned CTC generations before uploader handoff',
                num_threads=2)
            verify_remote(api, repo_id, result.oid, batch, local)
            shutil.rmtree(local)
            last_commit = result.oid
            print(json.dumps({'state': 'drain_verified', 'files': len(batch), 'commit': last_commit}), flush=True)
    raise RuntimeError('Bounded drain deadline reached; all pinned files remain intact')


def finalize(commit, reload, repo_id, allocation='original_20261018_v1'):
    """One bounded final upload after all three CPU deployment reports exist.

    This is not a watcher and never renews the continuous watcher's deadline.
    It also captures immutable 5M generations produced after that deadline.
    """
    from huggingface_hub import HfApi, CommitOperationAdd
    reload()
    expected = (('pretrained_medium', 'cpu_optimized/report.json'),
                ('indra_ctc_1m', 'evaluation/report.json'),
                ('pretrained_ctc_2m_v1', 'cpu_optimized/report.json'),
                ('pretrained_ctc_5m_v1', 'cpu_optimized/report.json'))
    metrics = {}
    for name, relative in expected:
        root = EXPERIMENT / name
        report = json.loads((root / relative).read_text())
        if not report.get('submission_sha256') or not (root / 'training/export.json').is_file():
            raise RuntimeError('Final CPU deployment artifacts are not ready: ' + name)
        metrics[name] = aggregate_json(report)
    for name, relative in optional_cpu_reports():
        optional = EXPERIMENT / name
        report = json.loads((optional / relative).read_text())
        if not report.get('submission_sha256') or not (optional / 'training/export.json').is_file():
            raise RuntimeError('Optional 1M branch final CPU artifacts are not ready')
        metrics[optional.name] = aggregate_json(report)
    deadline_path = allocation_path(allocation, 'finalization_deadline.json')
    if deadline_path.exists():
        raise RuntimeError('The one-shot final HF upload has already been attempted')
    deadline = time.time() + 1140
    write_json(deadline_path, {'started_utc': now(), 'deadline_epoch': deadline,
        'hard_function_limit_seconds': 1200, 'continuous_watcher_deadline_unchanged': True})
    commit()
    api = HfApi(token=os.environ['HF_TOKEN'])
    if api.whoami()['name'] != repo_id.split('/')[0]:
        raise RuntimeError('Authenticated namespace differs')
    if not api.repo_info(repo_id, repo_type='model').private:
        raise RuntimeError('Refusing public repository')
    catalog_path = BACKUP / 'catalog.json'
    catalog = json.loads(catalog_path.read_text()) if catalog_path.exists() else {'files': []}
    records, superseded = unique_records(catalog['files'])
    if superseded:
        write_json(BACKUP / 'superseded_backup_source_records.json', {
            'records': superseded, 'note': 'Earlier backup-script revisions remain in HF commit history; training checkpoints never shared these paths.'})
    seen = {item['source_signature'] for item in records}
    for name in experiment_names():
        root = EXPERIMENT / name
        if not root.is_dir():
            continue
        for source in candidates(root):
            if time.time() >= deadline - 90:
                raise RuntimeError('Finalization deadline reached while pinning; files remain on Modal')
            stat = source.stat()
            relative = source.relative_to(root)
            source_signature = f'{name}/{relative}:{stat.st_mtime_ns}:{stat.st_size}'
            sanitized = source.suffix == '.json' and 'submission' not in relative.parts
            signature = source_signature + (':aggregate_v1' if sanitized else '')
            if signature in seen:
                continue
            generation = f'v{stat.st_mtime_ns}_{stat.st_size}' + ('_aggregate_v1' if sanitized else '')
            target_relative = Path(name) / relative.parent / relative.stem / generation / relative.name
            target = STAGE / target_relative
            item = {'path': str(target_relative), 'source': str(source),
                    'source_signature': signature, 'captured_utc': now()}
            if sanitized:
                original = source.read_bytes()
                write_json(target, aggregate_json(json.loads(original)))
                item.update({'source_sha256': hashlib.sha256(original).hexdigest(),
                    'transformation': 'Recursive removal of transcript/prediction/reference keys; SHA describes sanitized bytes.'})
            else:
                item['capture_method'] = pin(source, target)
            item['bytes'] = target.stat().st_size
            records.append(item); seen.add(signature)
    write_json(catalog_path, {'files': records, 'report': catalog.get('report'), 'finalized_capture_utc': now()})
    commit()
    # Hash immutable snapshots with a fixed 4 MiB streaming buffer; no Torch,
    # GPU, or local-host weight transfer is needed.
    for item in records:
        if 'sha256' not in item:
            item['sha256'] = digest(STAGE / item['path'])
    manifest = 'final_manifest.json'
    write_json(STAGE / manifest, {'repo_id': repo_id, 'private': True,
        'files': records, 'aggregate_cpu_evaluation': metrics, 'utc': now(),
        'historical_limit': 'Checkpoint generations overwritten before preservation started are unavailable.'})
    manifest_entry = {'path': manifest, 'bytes': (STAGE / manifest).stat().st_size,
                      'sha256': digest(STAGE / manifest)}
    entries = records + [manifest_entry]
    remote = {item.path: item for item in api.list_repo_tree(
        repo_id, repo_type='model', recursive=True, expand=True) if hasattr(item, 'size')}
    missing = []
    for item in entries:
        stored = remote.get(item['path'])
        if stored is None or stored.size != item['bytes'] or (
                stored.lfs and stored.lfs.sha256 != item['sha256']):
            missing.append(item)
    for offset in range(0, len(missing), 40):
        if time.time() >= deadline - 90:
            raise RuntimeError('Finalization deadline reached; all pending immutable files remain on Modal')
        batch = missing[offset:offset + 40]
        local = Path('/tmp/ctc_hf_finalize') / str(time.time_ns())
        for item in batch:
            target = local / item['path']; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(STAGE / item['path'], target)
        result = api.create_commit(repo_id=repo_id, repo_type='model',
            operations=[CommitOperationAdd(path_in_repo=item['path'],
                path_or_fileobj=str(local / item['path'])) for item in batch],
            commit_message='Finalize verified compact streaming CTC checkpoints and CPU packages', num_threads=2)
        verify_remote(api, repo_id, result.oid, batch, local)
        shutil.rmtree(local)
        print(json.dumps({'state': 'finalization_batch_verified', 'files': len(batch), 'commit': result.oid}), flush=True)
    revision = api.repo_info(repo_id, repo_type='model').sha
    verify_remote(api, repo_id, revision, entries)
    report = {'state': 'all_available_checkpoints_and_cpu_packages_verified',
        'repo_id': repo_id, 'url': 'https://huggingface.co/' + repo_id, 'private_verified': True,
        'commit': revision, 'verified_files': len(entries), 'pending_files': 0,
        'verified_bytes': sum(item['bytes'] for item in entries), 'utc': now(),
        'continuous_watcher_deadline_unchanged': True}
    write_json(BACKUP / 'final_report.json', report)
    write_json(catalog_path, {'files': records, 'report': report})
    commit()
    return report


def verify_remote(api, repo_id, revision, entries, local_root=STAGE):
    remote = {item.path: item for item in api.list_repo_tree(
        repo_id, repo_type='model', revision=revision, recursive=True, expand=True)
        if hasattr(item, 'size')}
    for item in entries:
        stored = remote.get(item['path'])
        if stored is None or stored.size != item['bytes']:
            raise RuntimeError('HF file missing or size differs: ' + item['path'])
        if stored.lfs:
            if stored.lfs.sha256 != item['sha256']:
                raise RuntimeError('HF LFS hash differs: ' + item['path'])
        else:
            checksum = hashlib.sha1(('blob ' + str(item['bytes']) + '\0').encode())
            with (local_root / item['path']).open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    checksum.update(block)
            if checksum.hexdigest() != stored.blob_id:
                raise RuntimeError('HF Git blob differs: ' + item['path'])
    if not api.repo_info(repo_id, repo_type='model').private:
        raise RuntimeError('Repository privacy changed')


def watch(commit, reload, repo_id, seconds=6900, poll_seconds=2,
          allocation='original_20261018_v1', deadline_utc=''):
    from huggingface_hub import HfApi, CommitOperationAdd
    started = time.monotonic()
    # This absolute deadline is persisted; platform retries cannot extend cost.
    BACKUP.mkdir(parents=True, exist_ok=True)
    deadline = reserve_deadline(allocation, deadline_utc, seconds)
    commit()
    STAGE.mkdir(parents=True, exist_ok=True)
    pending_queue = queue.Queue()
    results = queue.Queue()
    stop = threading.Event()
    volume_lock = threading.Lock()
    records = []
    seen = set()
    capture_errors = []
    catalog_path = BACKUP / 'catalog.json'
    if catalog_path.exists():
        previous = json.loads(catalog_path.read_text())
        records, superseded = unique_records(previous.get('files', []))
        if superseded:
            write_json(BACKUP / 'superseded_backup_source_records.json', {
                'records': superseded, 'note': 'Earlier backup-script revisions remain in HF commit history; training checkpoints never shared these paths.'})
        seen = {item['source_signature'] for item in records}
    verified_paths = set()
    verified_path = BACKUP / 'verified.json'
    if verified_path.exists():
        verified_paths = set(json.loads(verified_path.read_text()).get('paths', []))
    for item in records:
        if item['path'] not in verified_paths:
            pending_queue.put(item)
    # Source files and the model card are small and contain no training data.
    card = STAGE / 'README.md'
    if not card.exists():
        card.write_text('---\npipeline_tag: automatic-speech-recognition\nlanguage:\n- en\ntags:\n- ctc\n- streaming-asr\n---\n\n'
            '# Compact CPU streaming ASR checkpoints\n\n'
            'Private checkpoint backup for the SAPC2 Conformer-CTC and 1.062M parameter causal CTC experiments. '
            'The Conformer starts from NVIDIA FastConformer; the small model trains from scratch. '
            'Both use the same human labels and gated Cohere teacher transcripts. '\
            'The optional feature-KD branch uses the adapted Conformer as an encoder teacher.\n\n'
            'Immutable versions of weights, optimizer/RNG recovery states, aggregate progress, '
            'configuration, source, and final CPU packages are preserved here. '\
            'Timestamped paths identify exact captured files; progress metadata is committed separately '
            'and does not prove a weight file belongs to a particular step. '\
            'Per-upload manifests contain SHA-256 hashes, checked against HF LFS or Git blobs.\n\n'
            'Generations overwritten before preservation started cannot be recovered. '
            'Audio, transcript manifests, feature shards, and per-record predictions are excluded. '
            'Quick Dev is for selection; final disjoint Dev evaluation and CPU timing are recorded '
            'in each model evaluation report when available.\n')
    static_files = [(card, Path('README.md'))]
    for source in Path('/app/backup_assets').rglob('*'):
        if source.is_file():
            static_files.append((source, Path('sources') / source.relative_to('/app/backup_assets')))
    for source, relative in static_files:
        signature = 'static:' + str(relative) + ':' + digest(source)
        if signature in seen:
            continue
        if str(relative).startswith('sources/'):
            relative = relative.parent / relative.stem / digest(source)[:20] / relative.name
        target = STAGE / relative
        if source != target:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        item = {'path': str(relative), 'source_signature': signature,
                'bytes': target.stat().st_size, 'sha256': digest(target), 'captured_utc': now()}
        records.append(item); seen.add(signature); pending_queue.put(item)

    def uploader():
        api = HfApi(token=os.environ['HF_TOKEN'])
        try:
            if api.whoami()['name'] != repo_id.split('/')[0]:
                raise RuntimeError('Authenticated namespace differs')
            api.create_repo(repo_id, repo_type='model', private=True, exist_ok=True)
            if not api.repo_info(repo_id, repo_type='model').private:
                raise RuntimeError('Refusing public repository')
            results.put({'state': 'private_repository_verified', 'utc': now()})
        except Exception as error:
            results.put({'state': 'upload_failed', 'error_type': type(error).__name__,
                         'http_status': getattr(getattr(error, 'response', None), 'status_code', None)})
            return
        failures = 0
        while time.time() < deadline - 20:
            batch = []
            try:
                batch.append(pending_queue.get(timeout=2))
            except queue.Empty:
                if stop.is_set():
                    return
                continue
            # Small batches keep capture independent and bound upload retries.
            time.sleep(3)
            while len(batch) < 50:
                try:
                    batch.append(pending_queue.get_nowait())
                except queue.Empty:
                    break
            try:
                # Modal forbids reload() while any file on that volume is open.
                # Copy briefly under the shared lock, then all network reads,
                # hashing and verification use ephemeral container disk.
                batch = [dict(item) for item in batch]
                upload_root = Path('/tmp/ctc_hf_upload') / str(time.time_ns())
                upload_root.mkdir(parents=True)
                for item in batch:
                    with volume_lock:
                        target = upload_root / item['path']
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with (STAGE / item['path']).open('rb') as incoming, target.open('wb') as outgoing:
                            shutil.copyfileobj(incoming, outgoing, 4 * 1024 * 1024)
                for item in batch:
                    if 'sha256' not in item:
                        item['sha256'] = digest(upload_root / item['path'])
                manifest = 'manifests/' + str(time.time_ns()) + '.json'
                write_json(upload_root / manifest, {'repo_id': repo_id, 'captured_files': batch,
                    'historical_limit': 'Generations overwritten before this watcher started are unavailable.'})
                with volume_lock:
                    (STAGE / manifest).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(upload_root / manifest, STAGE / manifest)
                manifest_entry = {'path': manifest, 'bytes': (upload_root / manifest).stat().st_size,
                                  'sha256': digest(upload_root / manifest)}
                upload_entries = batch + [manifest_entry]
                result = api.create_commit(repo_id=repo_id, repo_type='model',
                    operations=[CommitOperationAdd(path_in_repo=item['path'],
                        path_or_fileobj=str(upload_root / item['path'])) for item in upload_entries],
                    commit_message=f'Preserve {len(batch)} immutable CTC checkpoint and metadata files',
                    num_threads=2)
                verify_remote(api, repo_id, result.oid, upload_entries, upload_root)
                shutil.rmtree(upload_root)
                failures = 0
                results.put({'state': 'verified', 'commit': result.oid,
                             'files': batch, 'verified_utc': now()})
            except Exception as error:
                failures += 1
                results.put({'state': 'upload_failed', 'error_type': type(error).__name__,
                    'http_status': getattr(getattr(error, 'response', None), 'status_code', None),
                    'failures': failures})
                for item in batch:
                    pending_queue.put(item)
                if failures >= 3:
                    return
                time.sleep(min(10 * failures, max(0, deadline - time.time())))

    thread = threading.Thread(target=uploader, daemon=True)
    thread.start()
    captured = 0
    last_commit = 0
    last_verified = None
    repository_verified = False
    quiescent_since = None
    while time.time() < deadline - 45:
        # Flush every capture cycle before reload. The uploader only reads
        # immutable files and puts results on a queue; no concurrent volume API.
        with volume_lock:
            commit()
            reload()
        for name in experiment_names():
            root = EXPERIMENT / name
            if not root.is_dir():
                continue
            for source in candidates(root):
                try:
                    stat = source.stat()
                    signature = f'{name}/{source.relative_to(root)}:{stat.st_mtime_ns}:{stat.st_size}'
                    if signature in seen:
                        continue
                    relative = source.relative_to(root)
                    target_relative = Path(name) / relative.parent / relative.stem / (
                        f'v{stat.st_mtime_ns}_{stat.st_size}') / relative.name
                    target = STAGE / target_relative
                    source_sha256 = None
                    if source.suffix == '.json' and 'submission' not in relative.parts:
                        original = source.read_bytes()
                        source_sha256 = hashlib.sha256(original).hexdigest()
                        write_json(target, aggregate_json(json.loads(original)))
                        method = 'sanitized_aggregate_json'
                    else:
                        method = pin(source, target)
                    item = {'path': str(target_relative), 'source': str(source),
                            'source_signature': signature, 'source_mtime_ns': stat.st_mtime_ns,
                            'bytes': target.stat().st_size, 'capture_method': method,
                            'captured_utc': now(),
                            'step_note': 'Source timestamp identifies the actual pinned file; progress is separate and may commit before/after weights.'}
                    if source_sha256:
                        item['source_sha256'] = source_sha256
                        item['transformation'] = 'Recursive removal of example transcript/prediction/reference keys; snapshot SHA describes sanitized bytes.'
                    if item['bytes'] != stat.st_size and not source_sha256:
                        # Source changed between stat and open. Retain these
                        # exact bytes under their own unique identity honestly.
                        item['source_stat_changed_during_capture'] = True
                    records.append(item)
                    seen.add(signature)
                    pending_queue.put(item)
                    captured += 1
                except (FileNotFoundError, OSError) as error:
                    capture_errors.append({'source': str(source), 'type': type(error).__name__, 'utc': now()})
        while True:
            try:
                result = results.get_nowait()
            except queue.Empty:
                break
            if result['state'] == 'private_repository_verified':
                repository_verified = True
            elif result['state'] == 'verified':
                for item in result['files']:
                    verified_paths.add(item['path'])
                last_verified = {key: value for key, value in result.items() if key != 'files'}
                write_json(verified_path, {'paths': sorted(verified_paths), **last_verified})
                (BACKUP / 'upload_error.json').unlink(missing_ok=True)
            elif result['state'] == 'upload_failed':
                write_json(BACKUP / 'upload_error.json', result)
            print(json.dumps({key: value for key, value in result.items() if key != 'files'}), flush=True)
        report = {'state': 'watching', 'allocation': allocation, 'repo_id': repo_id, 'url': 'https://huggingface.co/' + repo_id,
                  'private_verified': repository_verified, 'captured_files': len(records),
                  'verified_files': len(verified_paths), 'pending_files': len(records) - len(verified_paths),
                  'captured_bytes': sum(item['bytes'] for item in records),
                  'last_verified': last_verified, 'utc': now(), 'deadline_epoch': deadline,
                  'elapsed_seconds': round(time.monotonic() - started, 1),
                  'capture_errors': capture_errors[-20:],
                  'historical_limit': 'Previously overwritten checkpoint generations cannot be recovered. Two-second polling preserves observed committed versions; gaps must not be represented as complete history.'}
        write_json(catalog_path, {'files': records, 'report': report})
        write_json(BACKUP / 'status.json', report)
        with volume_lock:
            commit()
        if time.monotonic() - last_commit >= 30:
            print(json.dumps(report), flush=True)
            print(json.dumps({'state': 'training_metrics', 'utc': now(),
                              'models': training_summaries()}), flush=True)
            last_commit = time.monotonic()
        final_reports_ready = True
        expected = [('pretrained_medium', 'cpu_optimized/report.json'),
                    ('indra_ctc_1m', 'evaluation/report.json'),
                    ('pretrained_ctc_2m_v1', 'cpu_optimized/report.json'),
                    ('pretrained_ctc_5m_v1', 'cpu_optimized/report.json')]
        expected.extend(optional_cpu_reports())
        for name, relative in expected:
            root = EXPERIMENT / name
            try:
                final = json.loads((root / relative).read_text())
                final_reports_ready = final_reports_ready and bool(final.get('submission_sha256'))
                final_reports_ready = final_reports_ready and (root / 'training/export.json').is_file()
            except (FileNotFoundError, json.JSONDecodeError):
                final_reports_ready = False
        # A fresh allocation starts before its GPU jobs. Wait at least thirty
        # minutes so stale reports from the preceding experiment cannot end it
        # before the explicitly scheduled training has launched.
        minimum_elapsed = 1800 if allocation != 'original_20261018_v1' else 0
        if final_reports_ready and report['pending_files'] == 0 and time.monotonic() - started >= minimum_elapsed:
            if quiescent_since is None:
                quiescent_since = time.monotonic()
            elif time.monotonic() - quiescent_since > 120:
                break
        else:
            quiescent_since = None
        time.sleep(min(poll_seconds, max(0, deadline - 45 - time.time())))
    stop.set()
    thread.join(timeout=max(0, deadline - 5 - time.time()))
    while not results.empty():
        result = results.get_nowait()
        if result['state'] == 'verified':
            verified_paths.update(item['path'] for item in result['files'])
            last_verified = {key: value for key, value in result.items() if key != 'files'}
    report.update({'verified_files': len(verified_paths), 'pending_files': len(records) - len(verified_paths),
                   'last_verified': last_verified, 'utc': now()})
    report['state'] = 'bounded_watcher_finished'
    write_json(BACKUP / 'status.json', report)
    commit()
    return report
