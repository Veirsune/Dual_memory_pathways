"""Clean-SHD models, optional temporal pooling and a zero-initialized memory adapter."""
import math,types
import torch
from torch import nn
from .snn import SpikeClassifier,SharedMemoryCell

POOLS=('mean','mean80','mean60','logsumexp1','logsumexp2','max')
RECIPES={'dmp10':{'variant':'dmp','memory':10,'mixup':False},
         'dmp10_mixup':{'variant':'dmp','memory':10,'mixup':True},
         'dmp30':{'variant':'dmp','memory':30,'mixup':False},
         'residual_evidence10':{'variant':'residual_evidence','memory':10,'mixup':False},
         'dmp10_binary':{'variant':'dmp','memory':10,'mixup':False,'binary':True}}

def pool_logits(logits,mode):
    if mode=='mean':return logits.mean(1)
    if mode=='mean80':return logits[:,:80].mean(1)
    if mode=='mean60':return logits[:,:60].mean(1)
    if mode=='max':return logits.max(1).values
    temperature=1. if mode=='logsumexp1' else 2.
    return temperature*(torch.logsumexp(logits/temperature,dim=1)-math.log(logits.shape[1]))

def residual_forward(self,x):
    u,p,m,gate,features=self.memory_sequence(x)
    blended=p+torch.tanh(self.mix_alpha)*(m-p)
    spikes=self.f_x((self.W_x(x)+self.weight(blended)).permute(1,0,2)).permute(1,0,2).contiguous()
    if self.capture:self.trace={'u':u.detach(),'candidate':p.detach(),'memory':m.detach(),'gate':gate.detach(),'blended':blended.detach()}
    return spikes,spikes[:,-1].unsqueeze(-1)

class AccuracyModel(SpikeClassifier):
    def __init__(self,recipe='dmp10',pool='mean'):
        cfg=RECIPES[recipe];variant=cfg['variant']
        super().__init__('evidence' if variant=='residual_evidence' else 'dmp',memory=cfg['memory'])
        self.recipe=recipe;self.pool=pool
        if cfg.get('binary'):self.register_buffer('input_gain',torch.tensor(1.))
        if variant=='residual_evidence':
            for cell in self.cells():
                cell.mix_alpha=nn.Parameter(torch.tensor(0.));cell.forward=types.MethodType(residual_forward,cell)
    def sequence_logits(self,x):
        if RECIPES[self.recipe].get('binary'):x=(x>0).to(x.dtype)*self.input_gain
        x,_=self.LMU1(x);x,_=self.LMU2(self.rnn_drop(x));return self.dense(x)
    def forward(self,x):return pool_logits(self.sequence_logits(x),self.pool)
