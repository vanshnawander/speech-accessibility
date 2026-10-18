"""Increase I/O concurrency without changing Tiny's frozen training math."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

READERS=128
FEATURE_WORKERS=4


def executor(max_workers=None,**kwargs):
    # The frozen worker uses 12 for WAV reads and 2 for CPU collation. Its
    # deterministic map ordering and two-update lookahead remain unchanged.
    if max_workers==12: max_workers=READERS
    elif max_workers==2: max_workers=FEATURE_WORKERS
    return ThreadPoolExecutor(max_workers=max_workers,**kwargs)


def install(worker,commit):
    report=worker.ROOT/'input_pipeline.json'
    provenance={'read_workers':READERS,'feature_workers':FEATURE_WORKERS,
                'worker_sha256':worker.digest(__file__),'training_worker_sha256':worker.digest(worker.__file__),
                'changes':'I/O and CPU feature concurrency only; ordered maps and two-update lookahead unchanged',
                'cold_256_audio_read_seconds':{'12_readers':6.953122930994141,'128_readers':1.102170362995821}}
    if report.exists() and json.loads(report.read_text())!=provenance:
        raise RuntimeError('Input pipeline provenance changed')
    worker.write_json(report,provenance); commit()
    worker.ThreadPoolExecutor=executor
    return provenance


def preflight(worker,commit):
    """Compare actual processor tensors under both concurrency configurations."""
    import torch
    _,all_rows=worker.training_rows()
    selected=sorted(all_rows,key=lambda row:float(row['duration']))[::max(1,len(all_rows)//48)][:48]
    processor=worker.processor_for(worker.MODEL)
    with ThreadPoolExecutor(max_workers=12) as pool: before=worker.collate_cpu(processor,selected,pool)
    with executor(max_workers=12) as pool: after=worker.collate_cpu(processor,selected,pool)
    if set(before)!=set(after) or any(not torch.equal(before[k],after[k]) for k in before):
        raise RuntimeError('Concurrency changed input tensors')
    report={'state':'passed','records':len(selected),'all_input_tensors_bitwise_equal':True,
            'read_workers':READERS,'feature_workers':FEATURE_WORKERS,'worker_sha256':worker.digest(__file__)}
    worker.write_json(worker.ROOT/'input_preflight.json',report); commit(); return report
