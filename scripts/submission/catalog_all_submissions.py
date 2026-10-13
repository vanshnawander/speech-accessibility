"""Create a verified Markdown index of local Moonshine and Parakeet submission ZIPs."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    """Index complete archives, retain legacy provenance, and separate incomplete downloads."""
    known, expected_paths = {}, {}
    for family in ('moonshine','parakeet'):
        folder = ROOT/f'artifacts/{family}_refinement/submissions'
        for path in folder.glob('*/report.json'):
            report = json.loads(path.read_text())
            for record in report.get('selected',[report]):
                if 'archive_sha256' not in record:
                    continue
                scores = record.get('dev500',record)
                known[record['archive_sha256']] = {
                    'family':family,'step':record['step'],
                    'wer':scores['wer'],'cer':scores['cer'],
                    'expected_sha256':record['archive_sha256']}
                expected_paths[str(path.parent/Path(record['archive']).name)] = record['archive_sha256']
    ready_report = ROOT/'artifacts/submission_ready/track1/parakeet_verification.json'
    if ready_report.is_file():
        for record in json.loads(ready_report.read_text()):
            expected_paths[record['upload_archive']] = record['archive_sha256']
    rows, partials, cache = [], [], {}
    candidates = [path for folder in ('artifacts','submissions')
                  for path in (ROOT/folder).rglob('*.zip')]
    for path in sorted(candidates):
        relative = path.relative_to(ROOT)
        spelling = relative.as_posix().lower()
        relevant = ('moonshine' in spelling or 'parakeet' in spelling or
                    'submission_ready/track' in spelling or
                    path.name == 'lora_l40s_b32_parallel_track1.zip')
        if not relevant or 'runtime_wheels' in path.parts:
            continue
        if '.pending.' in path.name:
            partials.append(str(path))
            continue
        stat = path.stat()
        key = (stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)
        if key not in cache:
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream,'sha256').hexdigest()
            try:
                with zipfile.ZipFile(path) as bundle:
                    names = set(bundle.namelist())
                    crc_passed = bundle.testzip() is None
                    weights = [member.filename for member in bundle.infolist()
                               if member.file_size >= 50*1024*1024 and
                               member.filename.endswith(('.safetensors','.bin','.nemo','.onnx')) and
                               'adapter' not in member.filename.lower()]
                    complete = {'model.py','setup.sh'} <= names and bool(weights)
            except (zipfile.BadZipFile,EOFError,OSError) as error:
                crc_passed, complete, weights = False, False, []
            cache[key] = {'sha256':digest,'crc_passed':crc_passed,
                          'complete_weights_and_code':complete,'weight_members':weights}
        integrity = cache[key]
        metadata = known.get(integrity['sha256'])
        expected = expected_paths.get(str(path))
        export_matches = metadata is not None and (expected is None or expected == integrity['sha256'])
        family = (metadata['family'] if metadata else
                  'moonshine' if 'moonshine' in spelling or 'track2' in spelling else 'parakeet')
        status = ('Export checksum mismatch: do not submit' if expected and expected != integrity['sha256']
                  else 'Verified export hash, CRC, weights/code' if export_matches and integrity['crc_passed'] and integrity['complete_weights_and_code']
                  else 'Legacy: CRC and weights/code checked; runtime provenance unavailable'
                  if integrity['crc_passed'] and integrity['complete_weights_and_code']
                  else 'Incomplete or invalid: do not submit')
        item = {'path':str(path),'relative_path':str(relative),'family':family,'bytes':stat.st_size,
                **integrity,'status':status,'step':metadata['step'] if metadata else None,
                'export_sha256_matches':export_matches,
                'wer':metadata['wer'] if metadata else None,'cer':metadata['cer'] if metadata else None}
        rows.append(item)
        print(json.dumps({'checked_archive':str(relative),'status':status}),flush=True)
    document = ['# Local ASR submission files', '',
                f'Workspace: `{ROOT}`', '',
                'This index lists local ZIPs for Moonshine (Track 2, CPU streaming) and '
                'Parakeet (Track 1, unconstrained ASR). Metrics in the checkpoint tables '
                'are quick Dev500 scores, not official full-Dev or leaderboard scores.', '',
                '## Best prepared submissions', '',
                '| Model | Selection | Step | WER (%) | CER (%) | Local ZIP |',
                '| --- | --- | ---: | ---: | ---: | --- |']
    preferred = [('Parakeet','WER','artifacts/submission_ready/track1/parakeet_best_wer_submission.zip'),
                 ('Parakeet','CER','artifacts/submission_ready/track1/parakeet_best_cer_submission.zip'),
                 ('Moonshine','WER','artifacts/submission_ready/track2/best_wer_submission.zip'),
                 ('Moonshine','CER','artifacts/submission_ready/track2/best_cer_submission.zip')]
    by_path = {row['relative_path']:row for row in rows}
    for family,metric,path in preferred:
        item = by_path.get(path)
        if (item is None or not item['export_sha256_matches'] or
                not item['crc_passed'] or not item['complete_weights_and_code']):
            raise RuntimeError('A required ready submission is missing or invalid: '+path)
        wer = f'{100*item["wer"]:.4f}' if item['wer'] is not None else 'unknown'
        cer = f'{100*item["cer"]:.4f}' if item['cer'] is not None else 'unknown'
        document.append(f'| {family} | {metric} | {item["step"]} | {wer} | {cer} | [{path}]({item["path"]}) |')
    for family in ('moonshine','parakeet'):
        document += ['',f'## All {family.title()} archives','',
                     '| Step | Size (GB) | Verification | Absolute local path |',
                     '| ---: | ---: | --- | --- |']
        for item in rows:
            if item['family'] != family:
                continue
            step = item['step'] if item['step'] is not None else 'legacy'
            document.append(f'| {step} | {item["bytes"]/1e9:.3f} | {item["status"]} | '
                            f'[{item["path"]}]({item["path"]}) |')
    document += ['', '## Incomplete downloads', '',
                 'The following retained partial files are not submissions. Use the complete '
                 'step-named ZIPs listed above.', '']
    document += [f'- `{path}`' for path in partials] or ['None.']
    document += ['', '## Training controls and resume audit', '',
                 'See [the training audit](docs/maintenance/PARAKEET_RESUME_AUDIT_20261013.md) '
                 'for the cosine schedule, optimizer settings, checkpoint recovery, and current resume decision.', '',
                 'Archive checksums and structural verification are recorded in '
                 '`artifacts/submission_inventory_20261013.json`. '
                 'Older archives remain saved. Shared aliases may refer to the same physical file.', '']
    (ROOT/'SUBMISSIONS.md').write_text('\n'.join(document))
    (ROOT/'artifacts/submission_inventory_20261013.json').write_text(
        json.dumps({'archives':rows,'incomplete_downloads':partials},indent=2)+'\n')
    print(json.dumps({'index':str(ROOT/'SUBMISSIONS.md'),'archives':len(rows),
                      'unique_files_checked':len(cache),'partial_files':len(partials)}),flush=True)


if __name__ == '__main__':
    main()
