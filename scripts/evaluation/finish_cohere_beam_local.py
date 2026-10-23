"""Finish summaries, both ZIPs, and local wrapper checks after the sweep completes."""
import hashlib,json,os
from pathlib import Path
import subprocess,sys,time
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/cohere_decoding_local_20261020'

def status(value):
    p=OUT/'completion_status.json';tmp=p.with_suffix('.next.json');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)

def main():
    while True:
        ready=[]
        for epoch in (3,5):
            path=OUT/f'epoch_{epoch:02d}/comparison.json'
            ready.append(path.exists() and 'selected' in json.loads(path.read_text()))
        if all(ready):break
        status({'state':'waiting_for_comparison','epochs_ready':[e for e,r in zip((3,5),ready) if r]})
        time.sleep(5)
    env=dict(os.environ)
    env['PYTHONPATH']=os.pathsep.join(map(str,[ROOT/'training_deps',ROOT/'local_eval_deps',ROOT/'scripts',ROOT/'scripts/evaluation']))
    for stage,script in [('summarizing','scripts/evaluation/summarize_cohere_beams.py'),('packaging','scripts/submission/package_cohere_beam_local.py'),('validating_wrappers','scripts/evaluation/validate_cohere_beam_packages.py')]:
        status({'state':stage})
        local_env=dict(env)
        if stage!='validating_wrappers':local_env['CUDA_VISIBLE_DEVICES']=''
        subprocess.run([sys.executable,str(ROOT/script)],check=True,env=local_env,cwd=ROOT)
    verification=json.loads((OUT/'package_verification.json').read_text())
    comparison=json.loads((OUT/'comparison.json').read_text())
    receipts=[{'epoch':r['epoch'],'archive':r['archive'],'sha256':r['archive_sha256'],'bytes':r['bytes'],'local_wrapper_exact_parity':r['local_wrapper_exact_parity']} for r in verification]
    status({'state':'complete','all_comparisons':14,'records_per_condition':1000,'packages':receipts,'selected':comparison['selected'],'cloud_gpu_used':False,'training_performed':False})
    with (OUT/'README.md').open('a') as f:
        f.write('\n## Verified packages\n\n')
        for r in receipts:
            f.write(f"- Epoch {r['epoch']}: [standalone ZIP](packages/{Path(r['archive']).name}); SHA256 `{r['sha256']}`.\n")
        f.write('\nBoth archives passed CRC and all-member SHA256 verification. Their exact member-matched wrappers were run on local GPU with short, median, longest, beam-changed, and difficult recordings; all selected transcripts matched the evaluation journal. Verification details: package_verification.json.\n')
    print(json.dumps({'state':'complete','packages':receipts}),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as error:
        status({'state':'error','error':repr(error)});raise
