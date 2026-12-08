"""Existing LMU/LIF state equations, with a causal regression output.

SHD-specific permission networks and the empty-frame rule are deliberately absent:
every arm receives the same validity/elapsed inputs; no update is oracle-frozen.
"""
import math
import torch
from torch import nn
from spikingjelly.clock_driven import functional
from mnist_study.models import PixelCell
from commit_memory.base_model import SelectiveLMU, affine_scan, features, delay

ARMS=('dmp30','single30','dual30','single60','gru64','rkn30')
# Keep the archived six-model evaluation's defaults separate from training arms.
GAIN_ARM = 'dual_gain30'
PREVIOUS_GAIN = 'previous_gain30'
TWO_STEP_GAIN = 'two_step_gain30'
GAIN_ARMS = (GAIN_ARM, PREVIOUS_GAIN, TWO_STEP_GAIN)
TRAIN_ARMS = (*ARMS, *GAIN_ARMS)


class MotionCell(PixelCell):
    def __init__(self, inputs, family, dimension):
        super().__init__(inputs, 'commit' if family=='dual' else 'dmp',
                         hidden=128,d=dimension,theta=64,steps=128,drive='scalar')
        self.family=family
        self.read_source = 'stable'
        self.stable_modulates_candidate = False
        if family in ('single','dual'):
            self.gate=nn.Linear(10,dimension)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias,math.log(.95/.05))
        self.intervention=None
        self.last_state=None
        self.last_stable=None
        self.last_gate=None

    def stable_current(self, candidate_read, stable_state):
        stable_read = self.read_m(stable_state)
        if self.stable_modulates_candidate:
            # Keep the candidate bias in the additive current. W_m has no bias.
            return (candidate_read - self.weight.bias) * stable_read
        return stable_read

    @property
    def uses_gate(self):
        return self.family == 'single' or (self.family == 'dual' and self.read_source != 'previous')

    def forward(self,x,availability):
        u=self.drive_input(x)
        g=None
        if self.uses_gate:
            f=features(x,delay(x),self.feature_scale)
            e=delay(affine_scan(torch.full_like(f,.8),.2*f))
            # These last two features contain only current availability and elapsed time.
            g=self.write_gate(self.gate(torch.cat((f,e,availability),-1)))
        if self.family=='single':
            p=SelectiveLMU.apply(u,g,self.A,self.B)
        else:
            p=self.candidate(u)
        candidate_read = self.weight(p)
        current = self.W_x(x) + candidate_read
        m=None
        if self.family == 'dual' and self.read_source != 'stable':
            previous = delay(p)
            if self.read_source == 'previous':
                context = previous
            else:
                context = (1 - g) * delay(previous) + g * previous
            current = current + self.stable_current(candidate_read, context)
        elif self.family=='dual':
            a=1-g;b=g*delay(p)
            if self.intervention is not None:
                kind,t=self.intervention
                a=a.clone();b=b.clone()
                if kind=='clear':
                    a[:,t]=0;b[:,t]=0
                elif kind=='freeze':
                    a[:,t:]=1;b[:,t:]=0
                else:raise ValueError(kind)
            m=affine_scan(a,b)
            current = current + self.stable_current(candidate_read, m)
        self.last_state=p.detach();self.last_stable=None if m is None else m.detach()
        self.last_gate=None if g is None else g.detach()
        return self.f_x(current.transpose(0,1)).transpose(0,1).contiguous()


class MotionSNN(nn.Module):
    def __init__(self,family,dimension=30):
        super().__init__()
        self.cells=nn.ModuleList([MotionCell(6,family,dimension),MotionCell(128,family,dimension)])
        self.head=nn.Linear(128,4)
        # A fixed 4-dimensional causal output filter decodes continuous values.
        # Effective mean lag: rho/(1-rho)=4 frames. It is identical for every SNN.
        self.output_decay=.8
    def forward(self,x):
        functional.reset_net(self)
        availability=x[...,-2:]
        for cell in self.cells:x=cell(x,availability)
        z=self.head(x)
        return affine_scan(torch.full_like(z,self.output_decay),(1-self.output_decay)*z)


class MotionGRU(nn.Module):
    def __init__(self):
        super().__init__();self.rnn=nn.GRU(6,64,batch_first=True);self.head=nn.Linear(64,4)
    def forward(self,x):return self.head(self.rnn(x)[0])


def create(family,seed=42,device='cpu',calibration=None):
    if family not in TRAIN_ARMS:
        raise ValueError(f'Unknown motion model {family!r}')
    torch.manual_seed(seed)
    reference=MotionSNN('dmp',30)
    if calibration is not None:
        # Low-dimensional sensors have much lower initial currents than SHD.
        # One label-free calibration makes all SNN arms start with active neurons.
        with torch.no_grad():
            bx=calibration.detach().cpu();availability=bx[...,-2:]
            for cell in reference.cells:
                current=cell.W_x(bx)+cell.weight(cell.candidate(cell.drive_input(bx)))
                cell.W_x.bias.add_(1.-torch.quantile(current,.8))
                bx=cell(bx,availability)
        functional.reset_net(reference)
    if family=='dmp30':model=reference
    elif family=='gru64':
        torch.manual_seed(seed);model=MotionGRU()
    elif family=='rkn30':
        from .rkn_adapter import RKNAdapter
        torch.manual_seed(seed);model=RKNAdapter()
    else:
        kind='dual' if family in ('dual30', *GAIN_ARMS) else 'single'
        dimension=60 if family=='single60' else 30
        torch.manual_seed(seed+10000)
        model=MotionSNN(kind,dimension)
        model.head.load_state_dict(reference.head.state_dict())
        with torch.no_grad():
            for cell,ref in zip(model.cells,reference.cells):
                cell.W_x.load_state_dict(ref.W_x.state_dict())
                cell.W_u.load_state_dict(ref.W_u.state_dict())
                cell.weight.bias.copy_(ref.weight.bias)
                cell.weight.weight[:,:30].copy_(ref.weight.weight)
                if dimension==60:cell.weight.weight[:,30:].zero_()
                if kind=='dual':
                    cell.read_m.weight.zero_()
                    cell.stable_modulates_candidate = family in GAIN_ARMS
                    if family == PREVIOUS_GAIN:
                        cell.read_source = 'previous'
                        del cell.gate
                    elif family == TWO_STEP_GAIN:
                        cell.read_source = 'two_step'
    model.to(device)
    if isinstance(model,MotionSNN):
        if device=='cpu':
            from vision_tasks.cpu_lif import enable_cpu_scan
            enable_cpu_scan(model)
        else:
            from spikingjelly.clock_driven.neuron import MultiStepLIFNode
            for m in model.modules():
                if isinstance(m,MultiStepLIFNode):m.backend='cupy'
    return model


def resources(model,family):
    info={'parameters':sum(p.numel() for p in model.parameters())}
    if isinstance(model,MotionSNN):
        d=60 if family=='single60' else 30
        info.update(lif_state=256,slow_state=2*d*(2 if family in ('dual30', GAIN_ARM, TWO_STEP_GAIN) else 1),
                    gate_history=0 if family in ('dmp30', PREVIOUS_GAIN) else 10, output_filter=4)
        info['persistent_state']=sum(info[k] for k in ('lif_state','slow_state','gate_history','output_filter'))
    elif family=='gru64':info['persistent_state']=64
    else:info['persistent_state']=75
    return info
