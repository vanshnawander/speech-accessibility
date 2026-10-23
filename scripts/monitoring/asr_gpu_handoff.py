"""Stop only at a committed recovery boundary for an authorized GPU-resource migration."""
import json,time
from pathlib import Path
import modal
v=modal.Volume.from_name('sapc2-training-runs')
base='experiments/asr_second_order_20261021_v1/'
out=Path('artifacts/asr_second_order_20261021');out.mkdir(parents=True,exist_ok=True)
pending={'cohere','tiny'}
def read(path):
    try:return json.loads(b''.join(v.read_file(base+path)))
    except FileNotFoundError:return None
while pending:
    for family in list(pending):
        latest=read(family+'/latest.json');progress=read(family+'/progress.json')
        launch=read(family+'/launch.json')
        if not latest or not launch:continue
        step=latest['step'];live=(progress or {}).get('step',0)
        call=modal.FunctionCall.from_id(launch['training_call_id'])
        terminal=False
        try:call.get(timeout=0);terminal=True
        except TimeoutError:pass
        except Exception:terminal=True
        ready=terminal or (step>=100 and live-step<=3) or (step==live==0)
        print(json.dumps({'family':family,'committed_step':step,'live_step':live,'safe_to_handoff':ready,'terminal':terminal}),flush=True)
        if ready:
            if not terminal:call.cancel(terminate_containers=True)
            receipt={'family':family,'previous_call_id':launch['training_call_id'],'latest':latest,'observed_live_step':live,
                    'reason':'User requested sequential evaluation on the training GPU; preserve committed model/optimizer/RNG/cursor.'}
            (out/(family+'_handoff.json')).write_text(json.dumps(receipt,indent=2)+'\n')
            pending.remove(family)
    if pending:time.sleep(10)
