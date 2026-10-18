"""Read-only combined progress for the bounded CTC continuations and CPU jobs."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'submission'))
from modal_ipv4_cli import http_utils,ipv4_session
http_utils._http_client_with_tls=ipv4_session
import modal

FILES=('continuations/external_stop_resume_20261018_v1.json','training/progress.json',
       'training/best.json','training/export.json','evaluation/report.json','cpu_optimized/report.json')


def main():
    volume=modal.Volume.from_name('sapc2-training-runs');volume.hydrate()
    jobs=[(m,f) for m in ('pretrained_medium','indra_ctc_1m') for f in FILES]
    def read(job):
        m,f=job
        try:return job,json.loads(b''.join(volume.read_file('experiments/compact_ctc_20261016_v1/'+m+'/'+f)))
        except (FileNotFoundError,modal.exception.NotFoundError):return job,None
    out=Path(__file__).resolve().parents[2]/'artifacts/compact_ctc/continuation_live_status.json'
    deadline=time.monotonic()+4*3600
    with ThreadPoolExecutor(8) as pool:
        while time.monotonic()<deadline:
            values=dict(pool.map(read,jobs));full={};summary={'utc':time.strftime('%H:%M:%S',time.gmtime())}
            for model in ('pretrained_medium','indra_ctc_1m'):
                data={f:values[(model,f)] for f in FILES};full[model]=data
                progress=data['training/progress.json'] or {};best=data['training/best.json'] or {}
                state=data[FILES[0]] or {};dev=best.get('quick_dev');evaluation=data['cpu_optimized/report.json'] or data['evaluation/report.json'] or {}
                advanced=progress.get('step',0)>(state.get('prior_progress') or {}).get('step',0)
                summary[model]={'phase':state.get('phase'),'step':progress.get('step'),'new_updates_verified':advanced,'epoch':progress.get('epoch'),
                    'loss':progress.get('loss'),'recent_gpu':progress.get('gpu_utilization_recent_mean_percent') if advanced else None,
                    'quick_dev':dev,'exported':bool(data['training/export.json']),'cpu_accuracy':evaluation.get('accuracy')}
            out.with_suffix('.next').write_text(json.dumps(full,indent=2)+'\n');out.with_suffix('.next').replace(out)
            print(json.dumps(summary),flush=True)
            time.sleep(30)


if __name__=='__main__':main()
