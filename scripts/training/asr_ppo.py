"""Token-level clipped PPO with a learned critic, masked terminal rewards and GAE."""
import torch


def response_mask(actions,eos):
    # Include the first EOS, exclude every later padded position (PAD may equal EOS).
    return (actions.eq(eos).cumsum(-1)-actions.eq(eos).long()).eq(0)


def gae(rewards,values,mask,gamma=1.,lam=.95):
    if rewards.shape!=values.shape or mask.shape!=values.shape: raise ValueError('GAE shape mismatch')
    advantages=torch.zeros_like(rewards); carry=torch.zeros_like(rewards[:,0])
    for t in reversed(range(rewards.shape[1])):
        alive=mask[:,t].float()
        next_alive=mask[:,t+1].float() if t+1<mask.shape[1] else torch.zeros_like(alive)
        next_value=values[:,t+1] if t+1<values.shape[1] else torch.zeros_like(alive)
        delta=rewards[:,t]+gamma*next_value*next_alive-values[:,t]
        carry=(delta+gamma*lam*carry*next_alive)*alive
        advantages[:,t]=carry
    returns=advantages+values
    selected=advantages[mask]
    advantages=(advantages-selected.mean())/selected.std(unbiased=False).clamp_min(1e-6)
    return advantages.masked_fill(~mask,0),returns.masked_fill(~mask,0)


def objective(logp,values,old_logp,old_values,advantages,returns,mask,clip=.2,value_clip=.2):
    if not mask.any(): raise ValueError('Empty PPO trajectory')
    logratio=logp-old_logp; ratio=logratio.exp()
    policy=-torch.minimum(ratio*advantages,ratio.clamp(1-clip,1+clip)*advantages)[mask].mean()
    clipped=old_values+(values-old_values).clamp(-value_clip,value_clip)
    value=.5*torch.maximum((values-returns).square(),(clipped-returns).square())[mask].mean()
    # Nonnegative sampled old->new KL estimate, used to stop excessive rollout reuse.
    approx_kl=((ratio-1)-logratio)[mask].mean()
    return policy+.5*value,{'policy_loss':policy.detach(),'value_loss':value.detach(),
             'approx_kl':approx_kl.detach(),'clip_fraction':((ratio-1).abs()>.2)[mask].float().mean().detach()}


class ValueTap:
    """Capture only the final decoder states, avoiding all-layer encoder outputs."""
    def __init__(self,model):
        embedding=model.get_output_embeddings()
        self.head=torch.nn.Linear(embedding.in_features,1).to(next(model.parameters()).device)
        torch.nn.init.zeros_(self.head.weight); torch.nn.init.zeros_(self.head.bias)
        self.hidden=None
        self.hook=embedding.register_forward_pre_hook(self.capture)
    def capture(self,module,inputs): self.hidden=inputs[0]
    def values(self,start,width):
        if self.hidden is None: raise RuntimeError('Decoder value hook did not fire')
        hidden=self.hidden;self.hidden=None
        return self.head(hidden[:,start:start+width].float()).squeeze(-1)
