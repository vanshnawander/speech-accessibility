#!/usr/bin/env python3
"""Download verified Cohere submission ZIPs when the detached five-epoch run finishes."""
from datetime import datetime,timezone
import fcntl
import hashlib
import json
from pathlib import Path
import time
import zipfile

import modal
import modal._utils.http_utils as http_utils
from modal_ipv4_cli import ipv4_session
from download_verified_file import download

ROOT=Path(__file__).resolve().parents[2]
REMOTE='experiments/cohere_lora_20261014_v1'
OUT=ROOT/'artifacts/cohere_lora'


def note(state,**values):
    record={'state':state,'updated_utc':datetime.now(timezone.utc).isoformat(),**values}
    pending=OUT/'download_status.next'
    pending.write_text(json.dumps(record,indent=2)+'\n'); pending.replace(OUT/'download_status.json')
    print(json.dumps(record),flush=True)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'local_downloads_paused.json').exists():
        note('paused_by_user',reason='Checkpoint downloads require a later user instruction'); return
    http_utils._http_client_with_tls=ipv4_session
    volume=modal.Volume.from_name('sapc2-training-runs',create_if_missing=False)
    previous=None
    while True:
        if (OUT/'local_downloads_paused.json').exists():
            note('paused_by_user',reason='Checkpoint downloads require a later user instruction'); return
        try:
            workflow=json.loads(b''.join(volume.read_file(REMOTE+'/workflow.json')))
        except Exception as error:
            note('retrying_status_read',error=repr(error)); time.sleep(60); continue
        phase=workflow.get('phase')
        if phase!=previous:
            note('waiting_for_five_epochs_and_verified_exports',remote_phase=phase); previous=phase
        if phase=='complete': break
        if phase in ('training_failed','failed','finalization_failed') and workflow.get('reason')!='controlled step-zero baseline handoff':
            note('remote_run_requires_attention',workflow=workflow); return
        time.sleep(60)
    delivered={}
    for selection in ('best_wer','best_cer'):
        if (OUT/'local_downloads_paused.json').exists():
            note('paused_by_user',reason='Checkpoint downloads require a later user instruction'); return
        report=workflow['submissions'][selection]
        if report['state']!='verified' or report['official_dev']['records']!=47929:
            raise RuntimeError('Require remotely verified ZIP and complete merged full-Dev scores')
        remote=report['archive'].removeprefix('/runs/')
        if not remote.startswith(REMOTE+'/submissions/'+selection+'/'):
            raise RuntimeError('Unexpected submission artifact path')
        folder=OUT/'submissions'/selection; folder.mkdir(parents=True,exist_ok=True)
        target=folder/Path(remote).name
        note('downloading_verified_submission',selection=selection,step='five_epochs_complete')
        # A transient transfer failure retains the partial and retries the same immutable hash.
        while True:
            if (OUT/'local_downloads_paused.json').exists():
                note('paused_by_user',reason='Checkpoint downloads require a later user instruction'); return
            try:
                download('sapc2-training-runs',remote,target,report['archive_sha256'],report['bytes']); break
            except Exception as error:
                note('retrying_submission_download',selection=selection,error=repr(error)); time.sleep(60)
        with zipfile.ZipFile(target) as archive:
            if len(archive.namelist())!=len(report['member_sha256']) or set(archive.namelist())!=set(report['member_sha256']) or archive.testzip():
                raise RuntimeError('Downloaded ZIP layout/CRC differs')
            for name,expected in report['member_sha256'].items():
                with archive.open(name) as stream:
                    if hashlib.file_digest(stream,'sha256').hexdigest()!=expected:
                        raise RuntimeError('Downloaded ZIP member hash differs: '+name)
        report={**report,'local_archive':str(target),'local_layout_crc_and_member_hashes_verified':True}
        (folder/'report.json').write_text(json.dumps(report,indent=2)+'\n'); delivered[selection]=report
    comparison=json.loads(b''.join(volume.read_file(REMOTE+'/comparison.json')))
    (OUT/'comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
    note('complete',submissions=delivered)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.download_watcher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try: main()
        except Exception as error:
            note('failed',error=repr(error)); raise
