"""Independent CPU-only hard spending-window guard for user-authorized Cohere work."""
import json
from pathlib import Path
import modal
app=modal.App('sapc2-cohere-ten-dollar-budget-guard')
runs=modal.Volume.from_name('sapc2-training-runs')
ROOT=Path('/runs/experiments/cohere_budget_20261021')
image=modal.Image.debian_slim(python_version='3.12')

@app.function(image=image,cpu=.125,memory=256,timeout=4*3600,volumes={'/runs':runs},max_containers=1)
async def guard():
    import asyncio,time
    from modal.client import _Client
    from modal_proto import api_pb2
    client=await _Client.from_env();ROOT.mkdir(parents=True,exist_ok=True)
    while True:
        await runs.reload.aio()
        control=json.loads((ROOT/'budget_control.json').read_text())
        deadline=float(control['hard_stop_unix'])
        if time.time()>=deadline:
            outcomes=[]
            for app_id in control['cohere_app_ids']:
                if not app_id.startswith('ap-'):raise RuntimeError('Invalid explicitly registered Cohere app')
                try:
                    await client.stub.AppStop(api_pb2.AppStopRequest(app_id=app_id,source=api_pb2.APP_STOP_SOURCE_CLI))
                    outcomes.append({'app_id':app_id,'state':'stopped_at_budget_deadline'})
                except Exception as error:outcomes.append({'app_id':app_id,'error':repr(error)})
            record={'state':'hard_budget_stop_applied','unix':time.time(),'outcomes':outcomes}
            (ROOT/'guard_result.json').write_text(json.dumps(record,indent=2));await runs.commit.aio();return record
        (ROOT/'guard_status.json').write_text(json.dumps({'state':'armed','hard_stop_unix':deadline,'seconds_remaining':deadline-time.time(),'cohere_app_ids':control['cohere_app_ids']}))
        await runs.commit.aio();await asyncio.sleep(30)

@app.local_entrypoint()
def main():
    from datetime import datetime,timezone
    import time
    runs.reload();ROOT.mkdir(parents=True,exist_ok=True)
    # This entrypoint is executed remotely only through arm() below.

@app.function(image=image,cpu=.125,memory=256,timeout=120,volumes={'/runs':runs})
def arm():
    from datetime import datetime,timezone
    runs.reload();ROOT.mkdir(parents=True,exist_ok=True)
    path=ROOT/'budget_control.json'
    if not path.exists():
        control={'budget_usd':10,'budget_start_utc':'2026-10-21T18:07:42+00:00',
            'hard_stop_utc':'2026-10-21T20:15:00+00:00',
            'hard_stop_unix':datetime(2026,10,21,20,15,tzinfo=timezone.utc).timestamp(),
            'cohere_app_ids':['ap-bmDORfu4qR1oG0yAQ1shjI'],
            'allocation_ceiling_usd_per_hour':3.600864,'note':'Conservative wall-clock compute estimate, not a billing API balance. Reserve retained for scoring/transfer and uncertainty.',
            'authorization':'User stopped Tiny and limited remaining Cohere work to $10; stop registered Cohere GPU apps at the deadline.'}
        path.write_text(json.dumps(control,indent=2));runs.commit()
    call=guard.spawn();record={'call_id':call.object_id,'state':'armed','control':json.loads(path.read_text())}
    (ROOT/'guard_launch.json').write_text(json.dumps(record,indent=2));runs.commit();return record

@app.local_entrypoint(name='start')
def start():
    print(json.dumps(arm.remote(),indent=2))
