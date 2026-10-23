import copy
import importlib.util
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts/training'/f'{name}.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
soap=load('asr_soap');ppo=load('asr_ppo')


def test_soap_changes_every_matrix_and_recovers_optimizer():
    torch.manual_seed(42)
    model=torch.nn.Linear(7,11);opt=soap.BlockSOAP(model.parameters(),lr=.02,block_size=4,precondition_frequency=2)
    x=torch.randn(30,7);target=x@torch.randn(7,11)
    def step():
        opt.zero_grad();loss=(model(x)-target).square().mean();loss.backward();opt.step();return loss.item()
    initial=step()
    for _ in range(3):step()
    saved=(copy.deepcopy(model.state_dict()),copy.deepcopy(opt.state_dict()))
    expected=step();weights=copy.deepcopy(model.state_dict())
    model.load_state_dict(saved[0]);opt.load_state_dict(saved[1]);actual=step()
    assert abs(expected-actual)<1e-7
    assert all(torch.equal(model.state_dict()[k],v) for k,v in weights.items())
    assert actual<initial
    state=opt.state[model.weight]
    assert state['gg'].shape==(3,4,4)
    assert torch.allclose(state['q'].transpose(1,2)@state['q'],torch.eye(4).expand(3,-1,-1),atol=1e-5)


def test_gae_terminal_reward_padding_and_ppo_gradient():
    actions=torch.tensor([[4,2,2,2],[5,6,7,2]])
    mask=ppo.response_mask(actions,2)
    assert mask.tolist()==[[True,True,False,False],[True,True,True,True]]
    rewards=torch.tensor([[0.,1.,999.,999.],[0.,0.,0.,-1.]])
    values=torch.zeros_like(rewards)
    adv,returns=ppo.gae(rewards,values,mask,lam=1.)
    assert torch.equal(returns,torch.tensor([[1.,1.,0.,0.],[-1.,-1.,-1.,-1.]]))
    logp=torch.zeros_like(rewards,requires_grad=True);critic=values.clone().requires_grad_()
    loss,stats=ppo.objective(logp,critic,logp.detach(),values,adv,returns,mask)
    loss.backward()
    assert logp.grad[0,0]<0 and logp.grad[1,0]>0
    assert logp.grad[0,2:].abs().sum()==0
    assert critic.grad.abs().sum()>0 and stats['approx_kl']==0


def test_loss_budget_split_preserves_full_token_weighted_gradient():
    import sys
    sys.path.insert(0,str(ROOT/'scripts/training'))
    worker=load('asr_second_order_worker')
    torch.manual_seed(19)
    model=torch.nn.Linear(3,6)
    features=torch.randn(7,5,3)
    labels=torch.randint(0,6,(7,5));labels[0,2:]=-100;labels[3,4:]=-100
    full=torch.nn.functional.cross_entropy(model(features).reshape(-1,6),labels.reshape(-1),ignore_index=-100)
    full.backward();expected=[p.grad.clone() for p in model.parameters()]
    model.zero_grad();tokens=int((labels!=-100).sum());covered=0
    for piece in worker.split_for_loss_budget({'labels':labels,'features':features},10):
        assert piece['labels'].numel()<=10
        count=int((piece['labels']!=-100).sum());covered+=len(piece['labels'])
        loss=torch.nn.functional.cross_entropy(model(piece['features']).reshape(-1,6),piece['labels'].reshape(-1),ignore_index=-100)
        (loss*count/tokens).backward()
    assert covered==len(labels)
    for p,g in zip(model.parameters(),expected):assert torch.allclose(p.grad,g,atol=1e-7,rtol=1e-6)


def test_final_evaluation_resumes_without_repeating_finished_decodes(tmp_path,monkeypatch):
    import json,sys
    sys.path.insert(0,str(ROOT/'scripts/training'))
    worker=load('asr_second_order_worker')
    monkeypatch.setattr(worker,'ROOT',tmp_path)
    folder=tmp_path/'tiny'
    for tag in ('sft_epoch_01','ppo_epoch_01'):(folder/'snapshots'/tag).mkdir(parents=True)
    worker.write(folder/'result.json',{'state':'training_complete_evaluation_pending','phases':[['sft',1],['ppo',1]]})
    attempted=[];interrupt=[True]
    def decode(family,checkpoint,tag,beams,limit,commit,deadline=None):
        attempted.append(tag)
        assert limit==0 and deadline is not None
        if len(attempted)==2 and interrupt[0]:return {'state':'time_slice'}
        return {'records':47929}
    monkeypatch.setattr(worker,'decode',decode)
    score_calls=[]
    def score(tag,limit):score_calls.append((tag,limit));return f'cpu-score-{len(score_calls)}'
    first=worker.finalize_evaluations('tiny',lambda:None,score)
    assert first['state']=='time_slice'
    assert json.loads((folder/'result.json').read_text())['state']=='training_complete_evaluation_pending'
    assert len(score_calls)==1
    interrupt[0]=False
    result=worker.finalize_evaluations('tiny',lambda:None,score)
    assert result['state']=='complete' and len(result['evaluation_jobs'])==7
    assert len(score_calls)==7 and attempted.count('initial_full_beam1_training_first_v4')==1
    assert worker.finalize_evaluations('tiny',lambda:None,score)==result
    assert len(score_calls)==7
