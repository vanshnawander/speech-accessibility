"""~1M parameter causal convolutional CTC; inspired by Indra's published graph.

Per-frame LayerNorm, left-only depthwise convolutions and prefix SE replace
operations that depend on the complete sequence. Training and streaming use
identical prefix statistics; no utterance recomputation or future context.
"""
from dataclasses import asdict,dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    width: int = 128
    expansion: int = 256
    squeeze: int = 64
    kernel: int = 9
    dilations: tuple = (1,2,4,1,2,4,1,2,4,1)
    classes: int = 39
    dropout: float = .1


class Block(nn.Module):
    def __init__(self,c,dilation):
        super().__init__()
        self.history = (c.kernel-1)*dilation
        self.norm = nn.LayerNorm(c.width)
        self.depthwise = nn.Conv1d(c.width,c.width,c.kernel,groups=c.width,dilation=dilation)
        self.expand = nn.Linear(c.width,c.expansion)
        self.squeeze = nn.Linear(c.expansion,c.squeeze)
        self.excite = nn.Linear(c.squeeze,c.expansion)
        self.project = nn.Linear(c.expansion,c.width)
        self.dropout = nn.Dropout(c.dropout)

    def step(self,x,history,total,count):
        values = self.norm(x).transpose(1,2)
        joined = torch.cat((history,values),dim=-1)
        y = self.depthwise(joined).transpose(1,2)
        y = F.hardswish(self.expand(y))
        # FP32 prefix sums avoid BF16 cumulative rounding on long recordings.
        prefix = y.float().cumsum(1)+total[:,None,:]
        counts = count[:,None,:]+torch.arange(1,y.shape[1]+1,device=y.device,dtype=torch.float32)[None,:,None]
        gate = torch.sigmoid(self.excite(F.hardswish(self.squeeze(prefix/counts))))
        output = x+self.dropout(self.project(y*gate.to(y.dtype)))
        return output,joined[:,:,-self.history:],prefix[:,-1,:],counts[:,-1,:]


class IndraCTC(nn.Module):
    def __init__(self,config=None):
        super().__init__()
        self.config = c = config or Config()
        self.input_norm = nn.LayerNorm(80)
        self.stem = nn.Conv1d(80,c.width,5,stride=2)
        self.blocks = nn.ModuleList(Block(c,d) for d in c.dilations)
        self.output_norm = nn.LayerNorm(c.width)
        self.head = nn.Linear(c.width,c.classes)

    def initial_state(self,batch=1,device=None):
        device = device or next(self.parameters()).device
        state = [torch.zeros(batch,80,4,device=device)]
        for block in self.blocks:
            state.extend((torch.zeros(batch,self.config.width,block.history,device=device),
                          torch.zeros(batch,self.config.expansion,device=device),
                          torch.zeros(batch,1,device=device)))
        return state

    def step(self,features,*state):
        """An even number of [B,T,80] frames; fixed-size state, arbitrary T."""
        # Center the fixed log floor before LayerNorm. This is algebraically
        # translation invariant and avoids catastrophic variance cancellation
        # in ONNX LayerNormalization on silent, nearly constant -16.6 inputs.
        values = self.input_norm(features+16.635532333438686).transpose(1,2)
        joined = torch.cat((state[0],values),dim=-1)
        x = F.hardswish(self.stem(joined).transpose(1,2))
        output_state = [joined[:,:,-4:]]
        for index,block in enumerate(self.blocks):
            x,*new_state = block.step(x,*state[1+3*index:4+3*index])
            output_state.extend(new_state)
        logits = self.head(self.output_norm(x))
        return logits,*output_state

    def forward(self,features,lengths,augment=False):
        if augment and self.training:
            features = spec_augment(features,lengths)
        if features.shape[1]%2:
            features = F.pad(features,(0,0,0,1))
        logits,*_ = self.step(features,*self.initial_state(features.shape[0],features.device))
        return logits,(lengths+1)//2

    def metadata(self):
        return {'config':asdict(self.config),'parameters':sum(p.numel() for p in self.parameters()),
                'frame_stride_ms':20,'future_context_frames':0,
                'normalization':'per-frame LayerNorm','SE':'causal prefix sum/count; FP32 accumulators'}


def spec_augment(features,lengths):
    x = features.clone()
    batch,time,freq = x.shape
    t = torch.arange(time,device=x.device)[None,:]
    f = torch.arange(freq,device=x.device)[None,:]
    for _ in range(2):
        width = (torch.rand(batch,1,device=x.device)*(lengths[:,None]*.05).clamp(max=30)).long()
        start = (torch.rand(batch,1,device=x.device)*(lengths[:,None]-width).clamp(min=1)).long()
        mask = ((t>=start)&(t<start+width))[:,:,None]
        x = x.masked_fill(mask,0.)
        width = torch.randint(0,11,(batch,1),device=x.device)
        start = (torch.rand(batch,1,device=x.device)*(freq-width)).long()
        x = x.masked_fill(((f>=start)&(f<start+width))[:,None,:],0.)
    return x
