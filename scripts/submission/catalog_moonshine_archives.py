"""Index complete, checksum-verified Moonshine submission snapshots saved locally."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]


def main():
    """Require all exported ZIPs and write a navigable local archive inventory."""
    directory = ROOT/'artifacts/moonshine_refinement/submissions'
    rows = ['# Saved Moonshine submissions', '',
            'Moonshine training and its checkpoint watcher were stopped on October 12, 2026.',
            'Parakeet training continues. All listed ZIPs include full weights and inference code.', '',
            'WER/CER selection uses quick Dev500 evaluation; these are not full-Dev CPU scores.', '',
            '| Snapshot | Step | WER (%) | CER (%) | ZIP |',
            '| --- | ---: | ---: | ---: | --- |']
    records = []
    for tag in ('20261011', '20261011_evening', '20261012_final'):
        report = json.loads((directory/tag/'report.json').read_text())
        for item in report['selected']:
            archive = directory/tag/Path(item['archive']).name
            if not archive.is_file() or archive.stat().st_size != item['bytes']:
                raise RuntimeError('Incomplete local archive: '+str(archive))
            with archive.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != item['archive_sha256']:
                    raise RuntimeError('Archive checksum mismatch: '+str(archive))
            relative = archive.relative_to(directory).as_posix()
            records.append({'snapshot': tag, 'step': item['step'], 'path': relative,
                            'bytes': item['bytes'], 'sha256': item['archive_sha256']})
            rows.append(f'| {tag} | {item["step"]} | {100*item["wer"]:.4f} | '
                        f'{100*item["cer"]:.4f} | [{archive.name}]({relative}) |')
    rows += ['', '[Best WER submission](../../submission_ready/track2/best_wer_submission.zip)',
             '[Best CER submission](../../submission_ready/track2/best_cer_submission.zip)', '',
             'Per-snapshot reports contain all archive-member checksums and Modal CPU smoke results.',
             'The final snapshot also records exact local competition-image checks in '
             '`20261012_final/competition_verification.json` when those checks finish.', '']
    (directory/'README.md').write_text('\n'.join(rows))
    (directory/'local_inventory.json').write_text(json.dumps(records, indent=2)+'\n')
    print(json.dumps({'verified_archives': len(records),
                      'unique_archive_hashes': len({item['sha256'] for item in records}),
                      'index': str(directory/'README.md')}), flush=True)


if __name__ == '__main__':
    main()
