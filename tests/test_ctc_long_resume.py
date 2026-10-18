import copy
import random

import numpy as np
import torch

from scripts.training.indra_ctc_long_resume import extended_lr,translate_recovery
from scripts.training.indra_fit_resume_handoff import _digest


def test_long_handoff_preserves_exact_training_state_and_next_update():
    torch.manual_seed(71);random.seed(72);np.random.seed(73)
    model=torch.nn.Linear(3,2);optimizer=torch.optim.AdamW(model.parameters(),lr=3e-5)
    model(torch.randn(4,3)).square().mean().backward();optimizer.step();optimizer.zero_grad()
    saved={'student':copy.deepcopy(model.state_dict()),'optimizer':copy.deepcopy(optimizer.state_dict()),
           'step':60000,'cursor':60000,'epoch':29,'batch_cursor':174,'best':.679,
           'torch_rng':torch.get_rng_state(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
           'cuda_rng':[],'config_sha256':'old','batch_plan_sha256':'old','scheduler':{'identity':'old'}}
    config={'batch_plan':{'batches_sha256':'new-plan'},'scheduler':{
        'start_step':60000,'end_step':185000,'warmup':200,'peak':1e-4,'floor':3e-5}}
    translated=translate_recovery(saved,config,'new-config')
    excluded={'config_sha256','batch_plan_sha256','scheduler'}
    assert _digest({k:v for k,v in saved.items() if k not in excluded})==_digest(
        {k:v for k,v in translated.items() if k not in excluded})
    def update(state):
        # Loading AdamW slots may retain references to input state tensors;
        # independent checkpoint deserializations must not share those slots.
        state=copy.deepcopy(state)
        net=torch.nn.Linear(3,2);net.load_state_dict(state['student'])
        opt=torch.optim.AdamW(net.parameters());opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng']);random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
        for group in opt.param_groups:group['lr']=extended_lr(60001,config)
        x=torch.randn(4,3)*random.random()+float(np.random.rand())
        net(x).square().mean().backward();opt.step()
        return net.state_dict(),opt.state_dict()
    assert _digest(update(saved))==_digest(update(translated))


def test_extended_schedule_is_continuous_and_reaches_the_floor():
    config={'scheduler':{'start_step':60000,'end_step':185000,'warmup':200,'peak':1e-4,'floor':3e-5}}
    assert extended_lr(60000,config)==3e-5
    assert 3e-5<extended_lr(60001,config)<3.1e-5
    assert extended_lr(60200,config)==1e-4
    assert extended_lr(185000,config)==3e-5
