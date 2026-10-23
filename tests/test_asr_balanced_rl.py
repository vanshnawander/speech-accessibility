import importlib.util,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/training'))
import asr_balanced_rl as rl


def test_equal_bucket_draws_full_coverage_and_bounded_repetition():
    rows=[{'id':f'{b}-{j}','duration':s,'tokens':[1,2,3]} for b,s in enumerate((1,2.5,4,6,10,16,28,60)) for j in range(b+1)]
    result,report=rl.balanced_rows(rows,73)
    assert len(result)==64 and len({r['id'] for r in result})==36
    assert [b['draws'] for b in report['buckets']]==[8]*8
    assert [r['id'] for r in result]==[r['id'] for r in rl.balanced_rows(rows,73)[0]]
    pieces=rl.safe_groups(result,[list(range(64))],max_items=3,padded_seconds=200,padded_tokens=40)
    assert [i for p in pieces for i in p]==list(range(64))
    assert all(len(p)<=3 for p in pieces)


def test_chunked_ce_and_selected_logprob_match_dense_gradients():
    torch.manual_seed(17)
    logits=torch.randn(3,7,19,requires_grad=True);labels=torch.randint(0,19,(3,7));labels[0,2:]=-100
    expected=torch.nn.functional.cross_entropy(logits.reshape(-1,19),labels.reshape(-1),ignore_index=-100)
    expected.backward();gradient=logits.grad.clone();logits.grad=None
    actual=rl.vocabulary_ce(logits,labels,chunk=4);actual.backward()
    assert torch.allclose(actual,expected,atol=1e-6) and torch.allclose(logits.grad,gradient,atol=1e-7)
    logits.grad=None;actions=labels.clamp_min(0)
    dense=torch.log_softmax(logits,-1).gather(-1,actions[:,:,None]).squeeze(-1);dense.sum().backward();gradient=logits.grad.clone();logits.grad=None
    selected=rl.selected_logprobs(logits,actions,chunk=4);selected.sum().backward()
    assert torch.allclose(selected,dense,atol=1e-6) and torch.allclose(logits.grad,gradient,atol=1e-6)


def test_short_command_penalties_empty_omissions_insertions_and_disfluencies():
    refs=['open youtube','open youtube']
    exact,_=rl.transcript_reward('open youtube',refs,1.5)
    wrong,_=rl.transcript_reward('close youtube',refs,1.5)
    omit,_=rl.transcript_reward('youtube',refs,1.5)
    empty,_=rl.transcript_reward('',refs,1.5)
    extra,_=rl.transcript_reward('open youtube please',refs,1.5)
    many,_=rl.transcript_reward('open youtube please please please please',refs,1.5)
    assert exact==0 and wrong<exact and omit<wrong and empty<omit and many<extra<exact
    assert rl.transcript_reward('i i want youtube',['i i want youtube','i want youtube'],2)[0]==0
    assert rl.transcript_reward('open youtube',refs,1.5,True)[0]<exact
    # Raw WER stays uncapped, so degenerate long predictions continue to get worse.
    assert rl.transcript_reward('z '*20,refs,1.5)[0]<rl.transcript_reward('z '*10,refs,1.5)[0]


def test_short_rloo_and_single_bad_long_rollout_keep_correct_gradient_sign():
    logp=torch.zeros((3,2),requires_grad=True);mask=torch.ones_like(logp,dtype=torch.bool);reference=logp.detach()
    baseline={}
    adv,_,_=rl.advantages_for(torch.tensor([0.,-1.,-2.]),reference,reference,mask,[[0,1],[2]],baseline,[0,0,7])
    assert adv[0]>0 and adv[1]<0 and adv[2]<0
    loss,_=rl.sequence_objective(logp,logp.detach(),mask,adv);loss.backward()
    assert logp.grad[0].sum()<0 and logp.grad[1].sum()>0 and logp.grad[2].sum()>0
    assert set(baseline)=={'0','7'}
