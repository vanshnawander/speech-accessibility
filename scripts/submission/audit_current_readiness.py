"""Read-only audit of training logs and immutable submission download snapshots."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    """Hash a file without loading model weights into RAM."""
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def log_state(path):
    """Extract last ready/update/evaluation and explicit errors from a local log."""
    result = {'path':str(path.relative_to(ROOT))}
    if not path.is_file():
        return {**result,'missing':True}
    errors = []
    for line in path.read_text(errors='replace').splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if any(s in line for s in ('RuntimeError:','NameError:','CUDA out of memory','Nonfinite','timed out after')):
                errors.append(line)
            continue
        if record.get('event') == 'ready':
            result['restored'] = record
        if 'step_seconds' in record:
            result['latest_update'] = record
        if 'dev' in record:
            result['latest_evaluation'] = record
    result['errors'] = errors[-5:]
    return result


def main():
    """Audit only this task's outputs and query current Modal worker status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='20261012_final')
    args = parser.parse_args()
    if not args.tag or any(ch not in '0123456789abcdefghijklmnopqrstuvwxyz_-' for ch in args.tag):
        raise ValueError('Invalid snapshot tag')
    report = {'training':{},'archives':[],'runtime_cache':{},'track1':{}}
    for model in ('moonshine','parakeet'):
        report['training'][model] = log_state(
            ROOT/f'artifacts/{model}_refinement/training_resumed_20261012.log')
    directory = ROOT/'artifacts/moonshine_refinement/submissions'/args.tag
    snapshot = json.loads((directory/'report.json').read_text())
    evidence_file = directory/'competition_verification.json'
    evidence = json.loads(evidence_file.read_text()) if evidence_file.is_file() else {'candidates':[]}
    verified = {r['step']:r for r in evidence['candidates']}
    for record in snapshot['selected']:
        filename = Path(record['archive']).name
        path = directory/filename
        pending = path.with_suffix('.pending.zip')
        actual = path if path.is_file() else pending
        item = {'step':record['step'],'wer':record['wer'],'cer':record['cer'],
                'path':str(path),'expected_bytes':record['bytes'],
                'download_present':actual.is_file(),'ready':False,'integrity_verified':False,
                'remote_cpu_contract_passed':record['cpu_smoke']['passed']}
        if actual.is_file():
            item['bytes'] = actual.stat().st_size
            item['sha256_matches'] = sha256(actual) == record['archive_sha256']
            if item['sha256_matches']:
                with zipfile.ZipFile(actual) as archive:
                    item['crc_passed'] = archive.testzip() is None
                    item['layout_passed'] = set(archive.namelist()) == set(record['member_sha256'])
                item['integrity_verified'] = path.is_file() and item['crc_passed'] and item['layout_passed']
                runtime = verified.get(record['step'],{})
                item['competition_verified'] = (runtime.get('archive_sha256') == record['archive_sha256']
                    and runtime.get('cpu_ingestion',{}).get('passed',False)
                    and runtime.get('scorer_exit_status') == 0)
                item['ready'] = item['integrity_verified'] and item['competition_verified']
        report['archives'].append(item)
        print(json.dumps({'checked_archive':item}),flush=True)
    wheels = ROOT/'artifacts/moonshine_refinement/runtime_wheels'
    expected = json.loads((wheels/'report.json').read_text())
    report['runtime_cache'] = {p.name:{'bytes':p.stat().st_size,
                                     'sha256_matches':sha256(p) == expected['archive_sha256']}
                               for p in wheels.glob('*.zip')}
    export = ROOT/'trained_models/parakeet_ultra/full_step_0300_bf16'
    report['track1']['export_destination_is_directory'] = export.is_dir()
    if export.is_file():
        expected = json.loads((ROOT/'artifacts/parakeet_full_followup/bf16_export_report.json').read_text())
        report['track1'].update({'misplaced_file_bytes':export.stat().st_size,
                                'matches_expected_weights':sha256(export) == expected['files_sha256']['model.safetensors']})
    try:
        run = subprocess.run(['modal','app','list','--json'],capture_output=True,text=True,timeout=90)
        if run.returncode:
            report['modal_status_error'] = 'Modal app list failed'
        else:
            report['modal_apps'] = [r for r in json.loads(run.stdout)
                                    if r['Description'].startswith(('sapc2-moonshine','sapc2-parakeet-ultra-train-fit'))
                                    and r['State'] != 'stopped']
    except subprocess.TimeoutExpired:
        report['modal_status_error'] = 'Modal app list timed out'
    destination = ROOT/'artifacts/submission_readiness_audit_20261012.json'
    destination.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
