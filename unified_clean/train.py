"""Run one full fit, resume atomically, then evaluate its validation-selected weights."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from spikingjelly.clock_driven.neuron import MultiStepLIFNode

from commit_memory import base_model
from .model import ACTIVE_SEEDS, PROTOCOL, SHD_CONTROLS, SHD_INCREMENT, make_model


def atomic(path, value, binary=False):
    tmp = path.with_suffix(path.suffix+'.tmp')
    if binary:
        torch.save(value,tmp)
    else:
        tmp.write_text(json.dumps(value,indent=2)+'\n')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()


def read_data(task, root, device):
    pixel = task in ('smnist','psmnist')
    path = root/(('mnist' if pixel else task)+'.npz')
    results = {}
    with np.load(path,allow_pickle=False) as data:
        for split,n in zip(('train','valid','test'),PROTOCOL['tasks'][task]['n']):
            x = data[split+'_x']
            y = data[split+'_y']
            if pixel and task=='psmnist':
                x = x[:,data['permutation']]
            if pixel:
                x = x.reshape(n,784,1)
            assert x.shape[0]==len(y)==n
            results[split] = (torch.from_numpy(np.ascontiguousarray(x)).to(device),
                              torch.from_numpy(y.astype(np.int64)).to(device))
    return results, digest(path)


def prepare_x(x,task):
    x = x.float()
    return x/255. if task in ('smnist','psmnist') else x


def averages(model,x):
    z = model(x)
    return z.mean(1) if z.ndim==3 else z


def reset_scores(model,x):
    # Only the two d=20 stable scans have this shape. The raw and local feature
    # scans have 18 and 4 coordinates. Remove the single edge into frame 126.
    scan = base_model.affine_scan
    calls = []
    def clear(a,b):
        if a.shape[-1]==20:
            a=a.clone()
            a[:,125]=0
            calls.append(True)
        return scan(a,b)
    with patch.object(base_model,'affine_scan',clear):
        z=model(x)
    assert len(calls)==2
    return z[:,125:].mean(1)


@torch.no_grad()
def evaluate(model,data,task,batch,extra=False):
    model.eval()
    x,y=data
    preds = {}
    for start in range(0,len(y),batch):
        v=prepare_x(x[start:start+batch],task)
        out=model(v)
        logits={'clean':out.mean(1) if out.ndim==3 else out}
        if extra and task=='ssc':
            # Generate per-example noise independently of batch or accelerator.
            rngs=(np.random.default_rng(980100+i) for i in range(start,start+len(v)))
            noise=np.stack([r.poisson(.125, size=(250,140)).astype('uint8') for r in rngs])
            logits['simultaneous_noise']=averages(model,v+torch.from_numpy(noise).to(v.device))
            if model.family=='gdsm':
                logits['suffix_keep']=out[:,125:].mean(1)
                logits['suffix_clear']=reset_scores(model,v)
        for name,score in logits.items():
            if not torch.isfinite(score).all():
                raise ValueError('non-finite evaluation logits')
            preds.setdefault(name,[]).append(score.argmax(1).cpu())
    preds={k:torch.cat(v).numpy() for k,v in preds.items()}
    labels=y.cpu().numpy()
    return {k:int(np.sum(v==labels)) for k,v in preds.items()},dict(labels=labels,**preds)


def run(task,family,seed,data_root,out_root,device):
    if seed not in ACTIVE_SEEDS:
        raise ValueError(f'Seed {seed} is outside the active campaign')
    cfg=PROTOCOL['tasks'][task]
    dest=out_root/task/str(seed)/family
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():
        return
    model=make_model(task,family,seed).to(device)
    if device=='cuda':
        for m in model.modules():
            if isinstance(m,MultiStepLIFNode):
                m.backend='cupy'
        memory=torch.cuda.get_device_properties(0).total_memory
        micro=cfg['batch'] if memory>=36*2**30 else min(cfg['batch'],64 if task!='gesture' else 8)
    else:
        from vision_tasks.cpu_lif import enable_cpu_scan
        enable_cpu_scan(model)
        micro=min(cfg['batch'],16 if task!='gesture' else 2)
    data,data_hash=read_data(task,data_root,device)
    protocol_hash=digest(Path(__file__).with_name('protocol.json'))
    identity=dict(task=task,family=family,seed=seed,data_sha256=data_hash,protocol_sha256=protocol_hash)
    opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'])
    sched=torch.optim.lr_scheduler.StepLR(opt,80,.5)
    last=dest/'last.pt'
    history=[]
    best_epoch=0
    best_hits=-1
    best_weights=None
    if last.exists():
        cp=torch.load(last,map_location='cpu')
        assert cp['identity']==identity
        model.load_state_dict(cp['model'])
        opt.load_state_dict(cp['optimizer'])
        sched.load_state_dict(cp['scheduler'])
        history=cp['history']
        best_hits,best_epoch,best_weights=cp['best_hits'],cp['best_epoch'],cp['best_weights']
        del cp
    meta=dict(**identity,train=len(data['train'][1]),valid=len(data['valid'][1]),test=len(data['test'][1]),
              parameters=sum(v.numel() for v in model.parameters() if v.requires_grad),microbatch=micro,
              gpu=torch.cuda.get_device_name(0) if device=='cuda' else 'CPU',torch=torch.__version__)
    atomic(dest/'config.json',meta)
    x,y=data['train']
    for epoch in range(len(history)+1,PROTOCOL['epochs']+1):
        tick=time.monotonic()
        model.train()
        epoch_seed=seed+1009*(epoch-1)
        torch.manual_seed(epoch_seed)
        order=torch.as_tensor(np.random.default_rng(epoch_seed).permutation(len(y)),device=device)
        loss_sum=torch.zeros((),device=device)
        hits=torch.zeros((),device=device,dtype=torch.long)
        for begin in range(0,len(y),cfg['batch']):
            ids=order[begin:begin+cfg['batch']]
            opt.zero_grad(set_to_none=True)
            for chunk in ids.split(micro):
                scores=averages(model,prepare_x(x[chunk],task))
                loss=F.cross_entropy(scores,y[chunk],reduction='sum')
                (loss/len(ids)).backward()
                loss_sum+=loss.detach()
                hits+=(scores.detach().argmax(1)==y[chunk]).sum()
            opt.step()
        if not torch.isfinite(loss_sum):
            raise ValueError('non-finite training loss')
        val,_=evaluate(model,data['valid'],task,micro)
        if val['clean']>best_hits:
            best_epoch,best_hits=epoch,val['clean']
            best_weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        sched.step()
        history.append(dict(epoch=epoch,train_correct=int(hits),loss=float(loss_sum)/len(y),
                            valid_correct=val['clean'],seconds=time.monotonic()-tick))
        atomic(last,dict(identity=identity,epoch=epoch,history=history,model=model.state_dict(),
                         optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                         best_epoch=best_epoch,best_hits=best_hits,best_weights=best_weights),True)
        atomic(dest/'progress.json',dict(**identity,epoch=epoch,best_epoch=best_epoch,valid_correct=val['clean']))
        print(task,family,seed,epoch,history[-1],flush=True)
    model.load_state_dict(best_weights)
    test,predictions=evaluate(model,data['test'],task,micro,True)
    atomic(dest/'best.pt',best_weights,True)
    np.savez_compressed(dest/'predictions.tmp.npz',**predictions)
    (dest/'predictions.tmp.npz').replace(dest/'predictions.npz')
    atomic(dest/'history.json',history)
    atomic(dest/'result.json',dict(**meta,epochs=len(history),best_epoch=best_epoch,best_validation_correct=best_hits,
                                   test_correct=test,best_sha256=digest(dest/'best.pt'),
                                   predictions_sha256=digest(dest/'predictions.npz')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=PROTOCOL['tasks'])
    p.add_argument('family',choices=[*PROTOCOL['families'], *SHD_CONTROLS, *SHD_INCREMENT])
    p.add_argument('seed',type=int,choices=ACTIVE_SEEDS)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a=p.parse_args()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','2')))
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    run(a.task,a.family,a.seed,a.data,a.out,a.device)
