"""Run bounded category searches with the framework's auditable SearXNG client.

The API's maximum result count is retained. It is not a paper-inclusion cutoff.
Use the research-agents interpreter; only writes below this literature workspace.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import json
import sys

sys.path.insert(0, '/home/vanshnawander/Documents/autonomus-agent')
from orchestrator.searxng import search, append_ledger

ROOT=Path(__file__).resolve().parent
QUERIES=[
 'FastEmit CTC emission delay peak first CTC',
 'Speech Accessibility Project 2025 Zheng dysarthric speech recognition',
 'CohereLabs cohere transcribe 03 2026 model card technical report',
 'Moonshine streaming speech recognition 2026 original 2024',
 'Indra OCR datalab CTC model training',
 'Guiding CTC Posterior Spike Timings knowledge distillation',
 'Peak First CTC low latency Tian 2023',
 'Dysarthric speech database Kim Hasegawa Johnson Perlman Gunderson Huang Watkin Frame 2008',
 'Bayes Risk CTC controllable alignment arxiv',
 'CTC compact ASR 1M 5M dysarthric stable first word latency CPU',
]


def one(q):
    try:return q,search(q,limit=100,timeout=20),None
    except Exception as e:return q,None,f'{type(e).__name__}: {e}'


def main():
    out=ROOT/'outputs/literature'
    raw=out/'search_raw';raw.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,(q,p,err) in enumerate(pool.map(one,QUERIES),1):
            event={'timestamp':datetime.now(timezone.utc).isoformat(),'query':q,'engine':'bundled_local_searxng','requested_result_limit':100,'error':err,'results':len(p['results']) if p else 0,'unresponsive_engines':p.get('unresponsive_engines',[]) if p else []}
            (raw/f'{i:02d}.json').write_text(json.dumps(p if p else event,indent=2))
            with (out/'search_attempts.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
            if p:append_ledger(out/'search_log.jsonl',q,p,'http://127.0.0.1:8080')
            print(json.dumps(event))


if __name__=='__main__':main()
