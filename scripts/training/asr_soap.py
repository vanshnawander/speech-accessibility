"""Memory-bounded, one-sided blocked SOAP (Adam in a Shampoo eigenbasis).

Algorithm: https://github.com/nikhilvyas/SOAP (MIT), Vyas et al., 2024.
Unlike the reference's full-axis covariances, matrices are split into 64-row
blocks and preconditioned on that axis. All weights and moments remain FP32.
This keeps real matrix preconditioning on every matrix without quadratic
vocabulary/FFN covariance allocations. Vectors use ordinary diagonal Adam.
"""
import math
import torch


class BlockSOAP(torch.optim.Optimizer):
    def __init__(self, params, lr=5e-6, betas=(.9,.95), eps=1e-8,
                 weight_decay=.01, block_size=64, precondition_frequency=20):
        if lr<=0 or block_size<1 or precondition_frequency<1:
            raise ValueError('Invalid SOAP configuration')
        super().__init__(params,dict(lr=lr,betas=betas,eps=eps,weight_decay=weight_decay,
                      block_size=block_size,precondition_frequency=precondition_frequency))

    @torch.no_grad()
    def step(self, closure=None):
        loss=None
        if closure is not None:
            with torch.enable_grad(): loss=closure()
        for group in self.param_groups:
            b1,b2=group['betas']
            for p in group['params']:
                if p.grad is None: continue
                if p.dtype!=torch.float32: raise ValueError('SOAP requires FP32 master parameters')
                if p.grad.is_sparse: raise ValueError('Sparse gradients unsupported')
                g=p.grad.detach(); state=self.state[p]
                matrix=p.ndim>=2 and p.shape[-1]>1 and p.numel()//p.shape[-1]>1
                if not state:
                    state['step']=0
                    if matrix:
                        cols=p.shape[-1]; rows=p.numel()//cols; block=min(group['block_size'],rows)
                        count=math.ceil(rows/block)
                        state['shape']=(rows,cols,block,count)
                        state['m']=torch.zeros((count,block,cols),device=p.device)
                        state['v']=torch.zeros_like(state['m'])
                        state['gg']=torch.zeros((count,block,block),device=p.device)
                        state['q']=torch.eye(block,device=p.device).expand(count,-1,-1).clone()
                    else:
                        state['m']=torch.zeros_like(p); state['v']=torch.zeros_like(p)
                state['step']+=1; step=state['step']
                if matrix:
                    rows,cols,block,count=state['shape']
                    grad=torch.nn.functional.pad(g.reshape(rows,cols),(0,0,0,count*block-rows)).view(count,block,cols)
                    state['gg'].lerp_(torch.bmm(grad,grad.transpose(1,2))/cols,1-b2)
                    if step==1 or step%group['precondition_frequency']==0:
                        # Batched symmetric eigendecomposition; jitter handles rank-deficient blocks.
                        gg=(state['gg']+state['gg'].transpose(1,2))*.5
                        eye=torch.eye(block,device=p.device)
                        jitter=gg.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-12)*1e-6
                        _,q=torch.linalg.eigh(gg+jitter[:,None,None]*eye)
                        q=q.flip(-1).contiguous()
                        rotation=torch.bmm(q.transpose(1,2),state['q'])
                        state['m'].copy_(torch.bmm(rotation,state['m']))
                        # Diagonal second moments transported to the new orthogonal basis.
                        state['v'].copy_(torch.bmm(rotation.square(),state['v']).clamp_min_(0))
                        state['q'].copy_(q)
                    grad=torch.bmm(state['q'].transpose(1,2),grad)
                else: grad=g
                state['m'].lerp_(grad,1-b1)
                state['v'].mul_(b2).addcmul_(grad,grad,value=1-b2)
                update=(state['m']/(1-b1**step))/(state['v']/(1-b2**step)).sqrt().add_(group['eps'])
                if matrix: update=torch.bmm(state['q'],update).reshape(count*block,cols)[:rows].reshape_as(p)
                p.mul_(1-group['lr']*group['weight_decay']).add_(update,alpha=-group['lr'])
        return loss
