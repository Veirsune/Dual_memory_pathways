"""Causal shared-memory alternatives; soft gates do not skip dense computation."""
import math,random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from spikingjelly.clock_driven import functional
from .reference_model import SpikingLMUFFTCell

VARIANTS=('dmp','constant','instant','evidence','gru')

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)

def affine_scan(a,b):
    """Parallel inclusive scan for h_t=a_t*h_(t-1)+b_t, zero initial state.

    No division by prefix products: stable even when a_t is zero.
    """
    offset=1
    while offset<b.shape[1]:
        b=torch.cat((b[:,:offset],b[:,offset:]+a[:,offset:]*b[:,:-offset]),dim=1)
        a=torch.cat((a[:,:offset],a[:,offset:]*a[:,:-offset]),dim=1)
        offset*=2
    return b

def delay(x):return torch.cat((torch.zeros_like(x[:,:1]),x[:,:-1]),dim=1)

class SharedMemoryCell(SpikingLMUFFTCell):
    def __init__(self,inputs,hidden,memory,steps,theta,variant='dmp',continuous=False,rho=.8):
        super().__init__(inputs,hidden,memory,steps,theta)
        if variant not in VARIANTS+('fast',):raise ValueError(variant)
        self.variant=variant
        self.register_buffer('feature_scale',torch.tensor(1.))
        self.register_buffer('evidence_decay',torch.tensor(float(rho)))
        if variant in ('instant','evidence'):
            self.gate=nn.Linear(2,1);nn.init.zeros_(self.gate.weight);nn.init.constant_(self.gate.bias,math.log(.2/.8))
        elif variant=='constant':self.gate_bias=nn.Parameter(torch.tensor(math.log(.2/.8)))
        elif variant=='gru':
            self.gru=nn.GRU(1,memory,batch_first=True)
            # PyTorch: h_new=(1-z)*candidate+z*h_old. Match retention to theta.
            z=math.exp(-1/float(theta))
            with torch.no_grad():
                self.gru.bias_ih_l0[memory:2*memory].fill_(math.log(z/(1-z)))
                self.gru.bias_hh_l0[memory:2*memory].zero_()
        if continuous:self.f_x=LeakyReLUState()
        self.capture=False;self.trace={};self.force_gate=None;self.hard_threshold=None;self.memory_readout_only=False

    def candidate(self,u):
        temp=torch.fft.rfft(u.permute(0,2,1),n=2*self.seq_len,dim=-1)*self.fft_H.unsqueeze(0)
        return torch.fft.irfft(temp,n=2*self.seq_len,dim=-1)[:,:,:self.seq_len].permute(0,2,1).contiguous()

    def memory_sequence(self,x):
        if self.variant=='fast':
            zero=x.new_zeros(x.shape[0],x.shape[1],self.memory_size)
            return x.new_zeros(x.shape[0],x.shape[1],1),zero,zero,None,None
        u=self.f_u(self.W_u(x))
        gate=None;features=None
        if self.variant=='gru':memory,_=self.gru(u);candidate=memory
        else:
            candidate=self.candidate(u)
            if self.variant=='dmp':memory=candidate
            elif self.variant=='fast':memory=torch.zeros_like(candidate)
            else:
                if self.variant=='constant':gate=self.gate_bias.sigmoid().expand(x.shape[0],x.shape[1],1)
                else:
                    rate=x.abs().mean(-1,keepdim=True)/self.feature_scale.clamp_min(.05)
                    features=torch.cat((rate,(rate-delay(rate)).abs()),dim=-1)
                    signal=features
                    if self.variant=='evidence':
                        rho=self.evidence_decay
                        signal=affine_scan(torch.ones_like(features)*rho,(1-rho)*features)
                    gate=self.gate(delay(signal)).sigmoid()
                if self.force_gate is not None:gate=torch.ones_like(gate)*float(self.force_gate)
                if self.hard_threshold is not None:gate=(gate>=float(self.hard_threshold)).to(gate.dtype)
                memory=affine_scan(1-gate,gate*delay(candidate))
        return u,candidate,memory,gate,features

    def forward(self,x):
        u,candidate,memory,gate,features=self.memory_sequence(x)
        if self.memory_readout_only:
            if self.capture:
                self.trace={'u':u.detach(),'candidate':candidate.detach(),'memory':memory.detach()}
                if gate is not None:self.trace['gate']=gate.detach()
            return memory
        current=self.W_x(x) if self.variant=='fast' else self.W_x(x)+self.weight(memory)
        spikes=self.f_x(current.permute(1,0,2)).permute(1,0,2).contiguous()
        if self.capture:
            self.trace={'u':u.detach(),'candidate':candidate.detach(),'memory':memory.detach()}
            if gate is not None:self.trace['gate']=gate.detach()
            if features is not None:self.trace['features']=features.detach()
        return spikes,spikes[:,-1].unsqueeze(-1)

class MemoryOnlyClassifier(nn.Module):
    """Diagnostic continuous readout of shared memory; not a full SNN result."""
    def __init__(self,variant='dmp'):
        super().__init__();self.variant=variant
        self.core=SharedMemoryCell(20,48,8,96,48,variant)
        self.core.memory_readout_only=True
        initial_write=1-math.exp(-1/48)
        with torch.no_grad():
            if variant=='constant':self.core.gate_bias.fill_(math.log(initial_write/(1-initial_write)))
            elif variant in ('instant','evidence'):self.core.gate.bias.fill_(math.log(initial_write/(1-initial_write)))
        for name,p in self.core.named_parameters():
            if not name.startswith(('W_u.','gate.','gate_bias','gru.')):p.requires_grad_(False)
        self.readout=nn.Linear(8,4)
        nn.init.trunc_normal_(self.core.W_u.weight,std=.1);nn.init.constant_(self.core.W_u.bias,.1)
        nn.init.trunc_normal_(self.readout.weight,std=.2);nn.init.zeros_(self.readout.bias)
    def cells(self):return [self.core]
    def forward(self,x):
        memory=self.core(x)
        return self.readout(memory[:,-4:].mean(1))

class LeakyReLUState(nn.Module):
    def forward(self,sequence):
        state=torch.zeros_like(sequence[0]);result=[]
        for value in sequence:
            state=state+(value-state)*.5;result.append(F.relu(state))
        return torch.stack(result)

class SpikeClassifier(nn.Module):
    def __init__(self,variant='dmp',inputs=140,hidden=128,memory=10,steps=100,theta=40,classes=20,layers=2,readout='mean'):
        super().__init__();self.variant=variant;self.readout_mode=readout
        self.LMU1=SharedMemoryCell(inputs,hidden,memory,steps,theta,variant)
        self.LMU2=SharedMemoryCell(hidden,hidden,memory,steps,theta,variant) if layers==2 else None
        self.dense=nn.Linear(hidden,classes);self.rnn_drop=nn.Dropout(.2)
        for name,module in self.named_modules():
            if isinstance(module,nn.Linear) and not name.endswith('.gate'):
                nn.init.trunc_normal_(module.weight,std=.01)
                if module.bias is not None:nn.init.zeros_(module.bias)
        for cell in self.cells():nn.init.constant_(cell.W_u.bias,.1)

    def cells(self):return [self.LMU1]+([self.LMU2] if self.LMU2 is not None else [])
    def forward(self,x):
        x,_=self.LMU1(x)
        if self.LMU2 is not None:x,_=self.LMU2(self.rnn_drop(x))
        logits=self.dense(x)
        return logits[:,-4:].mean(1) if self.readout_mode=='last' else logits.mean(1)

class ConvSegmenter(nn.Module):
    """Frequency-equivariant continuous fast state; not the original DMP-SNN."""
    def __init__(self,variant='dmp'):
        super().__init__();self.variant=variant
        self.encoder=nn.Sequential(nn.Conv2d(1,16,(1,3),padding=(0,1)),nn.ReLU(),nn.Conv2d(16,32,(1,3),padding=(0,1)),nn.ReLU())
        self.temporal=SharedMemoryCell(32,32,4,32,13,variant,continuous=True)
        self.readout=nn.Conv2d(32,1,(1,3),padding=(0,1))
        for name,module in self.temporal.named_modules():
            if isinstance(module,nn.Linear) and name!='gate':
                nn.init.trunc_normal_(module.weight,std=.02)
                if module.bias is not None:nn.init.zeros_(module.bias)
        nn.init.constant_(self.temporal.W_u.bias,.1)
        if variant=='fast':
            for module in (self.temporal.W_u,self.temporal.weight):
                for p in module.parameters():p.requires_grad_(False)

    def cells(self):return [self.temporal]
    def forward(self,x):
        features=self.encoder(x[:,None]);b,c,t,f=features.shape
        sequence=features.permute(0,3,2,1).reshape(b*f,t,c)
        temporal,_=self.temporal(sequence)
        output=(sequence+temporal).reshape(b,f,t,c).permute(0,3,2,1)
        return self.readout(output).squeeze(1)

class CausalConv(nn.Module):
    def __init__(self,inputs,outputs,dilation):
        super().__init__();self.dilation=dilation;self.conv=nn.Conv2d(inputs,outputs,3,dilation=(dilation,1))
    def forward(self,x):return self.conv(F.pad(x,(1,1,2*self.dilation,0)))

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(CausalConv(1,16,1),nn.ReLU(),CausalConv(16,32,2),nn.ReLU(),
                                  CausalConv(32,32,4),nn.ReLU(),CausalConv(32,32,8),nn.ReLU(),nn.Conv2d(32,1,1))
    def cells(self):return []
    def forward(self,x):return self.layers(x[:,None]).squeeze(1)

def reset(model):functional.reset_net(model)

def copy_common(model,state):
    own=model.state_dict();copied={k:v for k,v in state.items() if k in own and own[k].shape==v.shape}
    missing,unexpected=model.load_state_dict(copied,strict=False)
    assert not unexpected
    return {'copied':len(copied),'new':missing}

@torch.no_grad()
def calibrate(model,x):
    model.eval();values={};handles=[]
    for i,cell in enumerate(model.cells()):
        def hook(module,args,index=i):values[index]=args[0].abs().mean(-1).flatten()
        handles.append(cell.register_forward_pre_hook(hook))
    model(x);reset(model)
    scales=[]
    for i,cell in enumerate(model.cells()):
        value=max(.05,float(torch.quantile(values[i],.9)));cell.feature_scale.fill_(value);scales.append(value)
    for h in handles:h.remove()
    return scales
