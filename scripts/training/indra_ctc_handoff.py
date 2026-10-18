"""One explicit CPU-only repair of the failed Dev import/checkpoint overhead."""
import json
from pathlib import Path
import shutil
import time

import torch

from compact_ctc_worker import sha,write_json
import indra_ctc_worker as worker

OLD_WORKER='1ee9f021574dd6d1c86e3b35637f88599752042a0384b55cef07194027f4698b'


def handoff(commit=lambda:None):
    root=worker.ROOT;folder=root/'training';marker=folder/'eval_path_handoff.json'
    if marker.exists():raise RuntimeError('Failed-Dev recovery already prepared; inspect before any retry')
    old=json.loads((folder/'config.json').read_text())
    saved=torch.load(folder/'recovery.pt',map_location='cpu',weights_only=False)
    if old['worker_sha256']!=OLD_WORKER or saved['identity']!=old:
        raise ValueError('Unexpected failed-run source/config identity')
    if saved['step']!=900:raise ValueError('Expected the explicitly inspected step-900 recovery')
    if old['model_sha256']!=sha(Path(worker.__file__).with_name('indra_ctc.py')):
        raise ValueError('Model changed; optimizer recovery is not allowed')
    if old['shared_worker_sha256']!=sha(Path(worker.__file__).with_name('pretrained_ctc_worker.py')):
        raise ValueError('Shared feature/batch/loss helpers changed')
    new={**old,'worker_sha256':sha(worker.__file__),'checkpoint_every':500}
    original=folder/'recovery_before_eval_path_fix.pt'
    if original.exists():raise ValueError('Original recovery archive already exists')
    shutil.copy2(folder/'recovery.pt',original)
    shutil.copy2(folder/'config.json',folder/'config_before_eval_path_fix.json')
    saved['identity']=new
    torch.save(saved,folder/'recovery.pt.next')
    restored=torch.load(folder/'recovery.pt.next',map_location='cpu',weights_only=False)
    def equal(a,b):
        import numpy as np
        if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
        if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
        if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        return a==b
    if not equal(saved,restored):raise ValueError('Recovery round-trip altered tensors/optimizer/RNG/cursor')
    (folder/'recovery.pt.next').replace(folder/'recovery.pt');write_json(folder/'config.json',new)
    report={'reason':'Failed Dev normalizer import path; reduce synchronous recovery I/O from every100 to500 updates',
            'old_identity':old,'new_identity':new,'step':saved['step'],'epoch':saved['epoch'],'cursor':saved['cursor'],
            'original_recovery_sha256':sha(original),'new_recovery_sha256':sha(folder/'recovery.pt'),
            'training_state_bitwise_verified':True,'only_identity_metadata_changed':True,'unix':time.time()}
    write_json(marker,report);commit();return report
