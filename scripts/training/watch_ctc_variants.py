"""Read local Modal log streams without allocating another remote container."""
import json
from pathlib import Path
import time

REPO=Path(__file__).resolve().parents[2]
ARTIFACTS=REPO/'artifacts/compact_ctc'
LOGS={'1m':'indra_1m_fit_training_20261018.log',
      '2m':'pretrained_2m_training_20261018.log',
      '5m':'pretrained_5m_training_20261018.log'}


def main():
    offsets={name:0 for name in LOGS};models={name:{} for name in LOGS}
    deadline=time.monotonic()+5*3600
    while time.monotonic()<deadline:
        for name,filename in LOGS.items():
            path=ARTIFACTS/filename
            if not path.exists():continue
            with path.open() as stream:
                stream.seek(offsets[name])
                while True:
                    before=stream.tell();line=stream.readline()
                    if not line:break
                    if not line.endswith('\n'):
                        stream.seek(before);break
                    try:event=json.loads(line)
                    except json.JSONDecodeError:continue
                    if not isinstance(event,dict):continue
                    model=models[name]
                    candidate=event.get('evaluation') or event.get('validation') or event
                    if 'step' in candidate and 'loss' in candidate:
                        model['latest_update']=candidate
                    if candidate.get('train128') and candidate.get('dev500'):
                        model['latest_evaluation']=candidate
                        history=model.setdefault('evaluations',[])
                        if not history or history[-1]['step']!=candidate['step']:
                            history.append(candidate)
                    if 'initial_dev500' in event:
                        model['initial']={k:event[k] for k in ('initial_dev500','initial_train128') if k in event}
                    if 'fixed_training_plan' in event:model['plan']=event['fixed_training_plan']
                    if 'checkpoint_saved' in event:model['last_checkpoint']=event['checkpoint_saved']
                    if 'checkpoint' in event:model['last_checkpoint']=event
                    if 'finished' in event:model['finished']=event['finished']
                offsets[name]=stream.tell()
        result={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'models':models}
        path=ARTIFACTS/'variants_live_status.json';temporary=path.with_suffix('.next')
        temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(path)
        brief={'utc':result['utc']}
        for name,model in models.items():
            update=model.get('latest_update',{});evaluation=model.get('latest_evaluation',{})
            brief[name]={k:update.get(k) for k in ('step','loss','gpu_utilization_recent_mean_percent','audio_seconds_per_second','audio_seconds_per_wall_second')}
            brief[name]['train128']=evaluation.get('train128')
            brief[name]['dev500']=evaluation.get('dev500')
        print(json.dumps(brief),flush=True)
        time.sleep(30)


if __name__=='__main__':main()
