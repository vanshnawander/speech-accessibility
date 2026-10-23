"""Preserve a committed Cohere boundary before the authorized $10-budget continuation."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/submission'))
from modal_ipv4_cli import ipv4_session
import modal._utils.http_utils as h
h._http_client_with_tls=ipv4_session
import modal
v=modal.Volume.from_name('sapc2-training-runs');root='experiments/asr_balanced_fast_rl_20261021_v2/cohere/'
def read(name):return json.loads(b''.join(v.read_file(root+name+'.json')))
while True:
 latest=read('latest');progress=read('progress');launch=read('launch')
 print(json.dumps({'checkpoint_step':latest['step'],'live_step':progress['step']}),flush=True)
 if latest['step']>=1900 and progress['step']-latest['step']<=2:
  modal.FunctionCall.from_id(launch['training_call_id']).cancel(terminate_containers=True)
  record={'latest':latest,'checkpoint':root+latest['checkpoint'],'cancelled_call_id':launch['training_call_id'],
   'reason':'User limits remaining spend to $10. Resume these weights and SOAP moments in a bounded Cohere-only RL pilot, then score matching Dev1000 and preserve best checkpoints.'}
  (ROOT/'artifacts/asr_balanced_fast_rl_20261021/budget/handoff.json').write_text(json.dumps(record,indent=2)+'\n');print('Committed budget handoff complete',flush=True);break
 time.sleep(10)
